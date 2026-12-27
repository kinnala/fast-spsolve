//! Row and column scaling, so that the choice of pivots does not depend on the
//! units of the equations and unknowns.
//!
//! For example, the pressure unknowns of a Stokes problem have entries of the
//! size of the mesh width. Next to velocity entries of size one they look like
//! bad pivots, and on fine meshes so many were delayed that the factors filled
//! in.

use crate::mirror::column_ranges;
use crate::pool;
use crate::scalar::Scalar;

/// Rounds of the iteration. One is enough for most matrices.
const ROUNDS: usize = 3;
/// Limit for the exponents, far from overflow.
const MAX_EXPONENT: i64 = 300;
/// No scaling if the largest entries of all rows, and those of all columns,
/// are within this factor of each other: well below 1 / lu::THRESHOLD, the
/// imbalance at which pivots are delayed.
const BALANCED: f64 = 16.0;

/// Factors r and c such that the largest entry of every row and column of
/// diag(r) A diag(c) is about one (the iteration of Ruiz, 2001), or `None` if
/// the matrix is balanced as it is.
///
/// The factors are powers of two: scaling with them and back is exact.
pub fn scaling<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> Option<(Vec<f64>, Vec<f64>)> {
    let mags: Vec<f64> = vals.iter().map(|v| v.mag()).collect();
    let (mut r, mut c) = (vec![1.0f64; n], vec![1.0f64; n]);
    for round in 0..ROUNDS {
        let (mut rmax, mut cmax) = (vec![0.0f64; n], vec![0.0f64; n]);
        let larger = |a: f64, b: f64| if b > a { b } else { a }; // ignores NaN in b
        for j in 0..n {
            let range = ptr[j]..ptr[j + 1];
            let mut m = 0.0;
            for (&i, &v) in idx[range.clone()].iter().zip(&mags[range]) {
                let v = v * r[i] * c[j];
                rmax[i] = larger(rmax[i], v);
                m = larger(m, v);
            }
            cmax[j] = m;
        }
        if round == 0 && balanced(&rmax) && balanced(&cmax) {
            return None;
        }
        for (s, m) in r.iter_mut().zip(&rmax).chain(c.iter_mut().zip(&cmax)) {
            // rows of zeros, infinities or NaN stay as they are
            if *m > 0.0 && m.is_finite() {
                *s /= m.sqrt();
            }
        }
    }
    r.iter_mut().chain(c.iter_mut()).for_each(|s| *s = power_of_two(*s));
    Some((r, c))
}

/// Whether the positive numbers among `m` are within the factor `BALANCED`.
fn balanced(m: &[f64]) -> bool {
    let (lo, hi) = m.iter().filter(|&&m| m > 0.0).fold((f64::INFINITY, 0.0f64), |(lo, hi), &m| (lo.min(m), hi.max(m)));
    hi <= BALANCED * lo
}

/// The same for a symmetric matrix, with r = c.
pub fn symmetric_scaling<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> Option<Vec<f64>> {
    let mut r = vec![1.0f64; n];
    for round in 0..ROUNDS {
        let maxima = pool::map(column_ranges(n, ptr), |range| {
            let maximum = |j: usize| {
                let col = ptr[j]..ptr[j + 1];
                let values = idx[col.clone()].iter().zip(&vals[col]).map(|(&i, v)| v.mag() * r[i] * r[j]);
                values.fold(0.0, |a, b| if b > a { b } else { a })
            };
            range.map(maximum).collect::<Vec<f64>>()
        })
        .concat();
        if round == 0 && balanced(&maxima) {
            return None;
        }
        for (s, m) in r.iter_mut().zip(&maxima) {
            if *m > 0.0 && m.is_finite() {
                *s /= m.sqrt();
            }
        }
    }
    r.iter_mut().for_each(|s| *s = power_of_two(*s));
    Some(r)
}

/// The power of two below the positive number x, with limited exponent.
fn power_of_two(x: f64) -> f64 {
    let e = ((x.to_bits() >> 52) as i64 - 1023).clamp(-MAX_EXPONENT, MAX_EXPONENT);
    f64::from_bits(((1023 + e) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_two() {
        assert_eq!([1.0, 1.9, 0.6, 1025.0, 0.125].map(power_of_two), [1.0, 1.0, 0.5, 1024.0, 0.125]);
        assert_eq!(power_of_two(1e200), 2f64.powi(300));
        assert_eq!(power_of_two(1e-200), 2f64.powi(-300));
    }

    #[test]
    fn entries_become_about_one() {
        // [ 1     1e-4 ]
        // [ 1e-4  0    ]
        let (ptr, idx, vals) = ([0, 2, 3], [0, 1, 0], [1.0, 1e-4, 1e-4]);
        let (r, c) = scaling(2, &ptr, &idx, &vals).unwrap();
        let coupling = [1e-4 * r[1] * c[0], 1e-4 * r[0] * c[1]];
        assert!(coupling.iter().all(|v| (0.1..=5.0).contains(v)), "{coupling:?}");
        assert!(r[0] * c[0] <= 2.0);
        assert!(r == c && symmetric_scaling(2, &ptr, &idx, &vals) == Some(r));
    }

    #[test]
    fn balanced_matrices_and_zeros() {
        assert_eq!(scaling(2, &[0, 1, 2], &[0, 1], &[4.0, 1.0]), None);
        assert_eq!(scaling(2, &[0, 1, 1], &[0], &[1.0]), None);
        assert_eq!(scaling::<f64>(0, &[0], &[], &[]), None);
    }
}
