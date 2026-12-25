//! The public Rust API on small and medium systems.

use fast_spsolve::{Complex64, Error, Options, Ordering, Scalar, SparseLu, Trans};

struct Csc<T> {
    n: usize,
    ptr: Vec<usize>,
    idx: Vec<usize>,
    vals: Vec<T>,
}

fn csc<T: Scalar>(n: usize, f: impl Fn(usize, usize) -> T) -> Csc<T> {
    let (mut ptr, mut idx, mut vals) = (vec![0], vec![], vec![]);
    for j in 0..n {
        for i in 0..n {
            let v = f(i, j);
            if v != T::ZERO {
                idx.push(i);
                vals.push(v);
            }
        }
        ptr.push(idx.len());
    }
    Csc { n, ptr, idx, vals }
}

impl<T: Scalar> Csc<T> {
    fn lu(&self, opts: Options) -> Result<SparseLu<T>, Error> {
        SparseLu::new(self.n, &self.ptr, &self.idx, &self.vals, opts)
    }
    fn mul(&self, x: &[T], trans: Trans) -> Vec<T> {
        let mut y = vec![T::ZERO; self.n];
        for j in 0..self.n {
            for p in self.ptr[j]..self.ptr[j + 1] {
                let (i, v) = (self.idx[p], self.vals[p]);
                match trans {
                    Trans::No => y[i] += v * x[j],
                    Trans::Transpose => y[j] += v * x[i],
                    Trans::Conjugate => y[j] += v.conj() * x[i],
                }
            }
        }
        y
    }
}

fn check<T: Scalar>(a: &Csc<T>, x: &[T]) {
    for ordering in [Ordering::Auto, Ordering::Amd, Ordering::NestedDissection, Ordering::Metis, Ordering::Natural] {
        for diag_pivot_threshold in [0.01, 1.0] {
            let lu = a.lu(Options { ordering, diag_pivot_threshold, ..Default::default() }).unwrap();
            for trans in [Trans::No, Trans::Transpose, Trans::Conjugate] {
                let y = lu.solve(&a.mul(x, trans), trans).unwrap();
                let e = x.iter().zip(&y).fold(0.0f64, |m, (&x, &y)| m.max((x - y).mag()));
                assert!(e < 1e-9, "{ordering:?} {diag_pivot_threshold} {trans:?}: error {e}");
            }
        }
    }
}

/// convection-diffusion on a k x k grid
fn grid(k: usize) -> Csc<f64> {
    csc(k * k, |i, j| {
        let ((a, b), (c, d)) = ((i / k, i % k), (j / k, j % k));
        match (a.abs_diff(c), b.abs_diff(d)) {
            (0, 0) => 4.0,
            (1, 0) => -1.0,
            (0, 1) if d > b => -1.4,
            (0, 1) => -0.6,
            _ => 0.0,
        }
    })
}

#[test]
fn real() {
    let a = grid(20);
    check(&a, &(0..a.n).map(|i| (i as f64).sin()).collect::<Vec<_>>());
}

#[test]
fn complex() {
    let g = grid(15);
    let vals = g.vals.iter().enumerate().map(|(k, &v)| Complex64::new(v, (k as f64).cos())).collect();
    let a = Csc { n: g.n, ptr: g.ptr, idx: g.idx, vals };
    check(&a, &(0..a.n).map(|i| Complex64::new(1.0, i as f64 / 50.0)).collect::<Vec<_>>());
}

#[test]
fn factors_reproduce_the_matrix() {
    // a zero diagonal and an unsymmetric pattern: pivoting and row matching
    let n = 30;
    let a = csc(n, |i, j| if j == (i + 3) % n { 2.0 } else if j == (i + 1) % n || j == (i * 7 + 2) % n && i != j { 0.5 } else { 0.0 });
    let lu = a.lu(Options::default()).unwrap();
    assert!(lu.row_matched());
    let (pr, pc) = lu.permutations();
    let ((lp, li, lx), (up, ui, ux)) = lu.factors();
    let mut prod = vec![0.0; n * n];
    for j in 0..n {
        for q in up[j]..up[j + 1] {
            assert!(ui[q] <= j);
            for p in lp[ui[q]]..lp[ui[q] + 1] {
                assert!(li[p] >= ui[q]);
                prod[j * n + li[p]] += lx[p] * ux[q];
            }
        }
    }
    for j in 0..n {
        for p in a.ptr[j]..a.ptr[j + 1] {
            prod[pc[j] * n + pr[a.idx[p]]] -= a.vals[p];
        }
    }
    assert!(prod.iter().all(|v| v.abs() < 1e-13));
}

#[test]
fn many_right_hand_sides_and_new_values() {
    let mut a = grid(12);
    let lu = a.lu(Options::default()).unwrap();
    let b: Vec<f64> = (0..3 * a.n).map(|i| i as f64).collect();
    let x = lu.solve_many(&b, 3, Trans::No).unwrap();
    for (b, x) in b.chunks(a.n).zip(x.chunks(a.n)) {
        let y = lu.solve(b, Trans::No).unwrap();
        assert!(x.iter().zip(&y).all(|(x, y)| (x - y).abs() < 1e-9 * y.abs().max(1.0)));
    }
    a.vals.iter_mut().for_each(|v| *v *= 2.0);
    let lu2 = lu.refactorize(&a.ptr, &a.idx, &a.vals).unwrap();
    let y = lu2.solve(&b[..a.n], Trans::No).unwrap();
    assert!(x.iter().zip(&y).all(|(x, y)| (x - 2.0 * y).abs() < 1e-9));
    let other = grid(12);
    assert!(lu.refactorize(&other.ptr[..12], &other.idx, &other.vals).is_err());
}

#[test]
fn errors() {
    let opts = Options::default();
    let singular = csc(2, |_, _| 1.0);
    assert_eq!(singular.lu(opts).err(), Some(Error::Singular));
    let nan = csc(2, |i, j| if i == j { f64::NAN } else { 1.0 });
    assert_eq!(nan.lu(opts).err(), Some(Error::Singular));
    let bad = |ptr: &[usize], idx: &[usize]| {
        matches!(SparseLu::new(2, ptr, idx, &vec![1.0; idx.len()], opts), Err(Error::InvalidInput(_)))
    };
    assert!(bad(&[0, 1], &[0])); // too few pointers
    assert!(bad(&[0, 2, 1], &[0])); // decreasing
    assert!(bad(&[0, 1, 2], &[0, 2])); // out of range
    assert!(bad(&[0, 2, 2], &[1, 0])); // unsorted
    assert!(bad(&[0, 2, 2], &[0, 0])); // duplicate
    let lu = csc(2, |i, j| if i == j { 1.0 } else { 0.0 }).lu(opts).unwrap();
    assert!(lu.solve(&[1.0], Trans::No).is_err());
    let empty = SparseLu::<f64>::new(0, &[0], &[], &[], opts).unwrap();
    assert!(empty.solve(&[], Trans::No).unwrap().is_empty());
}
