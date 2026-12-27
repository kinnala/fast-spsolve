//! Comparing a compressed matrix with its transpose, without forming that.
//!
//! The indices of every column are sorted. If the pattern is symmetric and the
//! columns are visited in increasing order, the entries (j, i) that mirror the
//! entries (i, j) of column j are the next ones in their columns i. So one
//! cursor per column finds them all. Several threads take ranges of columns,
//! with their own cursors.

use crate::pool;
use crate::scalar::Scalar;
use crate::symbolic::NONE;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::OnceLock;

/// Ranges of columns with about the same number of entries, one per thread, or
/// fewer if there is little to do.
pub fn column_ranges(n: usize, ptr: &[usize]) -> Vec<Range<usize>> {
    const MIN: usize = 50_000;
    let k = pool::threads().min(ptr[n] / MIN).max(1);
    let bound = |b: usize| if b == k { n } else { ptr[..n].partition_point(|&p| p < ptr[n] / k * b) };
    (0..k).map(|b| bound(b)..bound(b + 1)).collect()
}

/// Positions of the next mirrored entries, for a range of columns from `first`.
struct Cursors<'a> {
    first: usize,
    ptr: &'a [usize],
    idx: &'a [usize],
    next: Vec<usize>,
}

impl<'a> Cursors<'a> {
    fn new(first: usize, n: usize, ptr: &'a [usize], idx: &'a [usize]) -> Self {
        // the ones for later ranges are looked up when needed
        let next = if first == 0 { ptr[..n].to_vec() } else { vec![NONE; n] };
        Cursors { first, ptr, idx, next }
    }

    /// Move the cursor of column i to the first entry in row j or below, and
    /// return its position, or the end of the column. `skipped` gets the rows
    /// of the entries on the way.
    #[inline]
    fn advance(&mut self, j: usize, i: usize, mut skipped: impl FnMut(usize)) -> usize {
        let (start, end) = (self.ptr[i], self.ptr[i + 1]);
        let mut q = self.next[i];
        if q == NONE {
            q = start + self.idx[start..end].partition_point(|&r| r < self.first);
        }
        while q < end && self.idx[q] < j {
            skipped(self.idx[q]);
            q += 1;
        }
        self.next[i] = q;
        q
    }
}

pub struct Symmetry {
    /// Rows and columns of the entries (i, j) without an entry (j, i), sorted;
    /// `None` if there are many.
    pub unpaired: Option<Vec<(usize, usize)>>,
    /// Few entries are unpaired, and |a_ij - a_ji| <= tol * sqrt(m_i m_j), where
    /// m_i is the largest magnitude in row and column i, and missing entries
    /// count as zeros.
    pub values: bool,
}

/// Whether A is symmetric; `tol: None` if only the pattern is of interest.
///
/// A few unpaired entries are common in finite element matrices, if entries
/// that are zero up to rounding errors are dropped when they are exactly zero.
pub fn symmetry<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T], tol: Option<f64>) -> Symmetry {
    /// Many: more than one of this number of off-diagonal entries.
    const FEW: usize = 20;
    let (few, values) = (AtomicBool::new(true), AtomicBool::new(tol.is_some()));
    let maxima = OnceLock::new(); // computed when first needed
    let close = |i: usize, j: usize, difference: f64| {
        let m: &Vec<f64> = maxima.get_or_init(|| row_and_column_maxima(n, ptr, idx, vals));
        difference <= tol.unwrap_or(0.0) * m[i].sqrt() * m[j].sqrt()
    };
    let parts = pool::map(column_ranges(n, ptr), |range| {
        let mut cursors = Cursors::new(range.start, n, ptr, idx);
        let mut unpaired = vec![];
        let mut compare = tol.is_some();
        for j in range.clone() {
            if !few.load(Relaxed) {
                break;
            }
            let below = ptr[j] + idx[ptr[j]..ptr[j + 1]].partition_point(|&i| i < j);
            for p in below..ptr[j + 1] {
                let i = idx[p];
                if i == j {
                    compare &= !vals[p].mag().is_nan();
                    continue;
                }
                let q = cursors.advance(j, i, |r| unpaired.push((r, i)));
                if q == ptr[i + 1] || idx[q] != j {
                    unpaired.push((i, j));
                    continue;
                }
                cursors.next[i] = q + 1;
                if compare && vals[p] != vals[q] {
                    // the first test is nearly always enough, as |a_ij| is at
                    // most m_i and m_j
                    let difference = (vals[p] - vals[q]).mag();
                    compare = difference <= tol.unwrap_or(0.0) * vals[p].mag() || close(i, j, difference);
                }
            }
            if unpaired.len() > idx.len() / FEW {
                few.store(false, Relaxed);
            }
            if !compare && values.load(Relaxed) {
                values.store(false, Relaxed);
            }
            compare &= values.load(Relaxed);
        }
        if few.load(Relaxed) {
            // entries above the diagonal that no entry below has led to
            for i in range.start + 1..n {
                cursors.advance(range.end.min(i), i, |r| unpaired.push((r, i)));
            }
        }
        unpaired
    });
    let mut unpaired = parts.concat();
    let diagonal = || (0..n).filter(|&j| idx[ptr[j]..ptr[j + 1]].binary_search(&j).is_ok()).count();
    if !few.into_inner() || (!unpaired.is_empty() && unpaired.len() > (idx.len() - diagonal()) / FEW) {
        return Symmetry { unpaired: None, values: false };
    }
    unpaired.sort_unstable();
    let small = |&(i, j): &(usize, usize)| {
        let k = idx[ptr[j]..ptr[j + 1]].binary_search(&i).expect("it is an entry");
        close(i, j, vals[ptr[j] + k].mag())
    };
    let values = values.into_inner() && unpaired.iter().all(small);
    Symmetry { unpaired: Some(unpaired), values }
}

fn row_and_column_maxima<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> Vec<f64> {
    let mut m = vec![0.0f64; n];
    for j in 0..n {
        for p in ptr[j]..ptr[j + 1] {
            let v = vals[p].mag();
            m[j] = m[j].max(v);
            m[idx[p]] = m[idx[p]].max(v);
        }
    }
    m
}

/// The same criterion for patterns that are not symmetric, given also the
/// transpose. Entries missing on one side count as zeros.
#[allow(clippy::too_many_arguments)]
pub fn is_symmetric<T: Scalar>(
    n: usize, ptr: &[usize], idx: &[usize], vals: &[T], tptr: &[usize], tidx: &[usize], tvals: &[T], tol: f64,
) -> bool {
    let mut maxima: Vec<f64> = vec![];
    let mut close = |i: usize, j: usize, a: T, b: T| {
        if a == b {
            return true;
        }
        if maxima.is_empty() {
            maxima = row_and_column_maxima(n, ptr, idx, vals);
        }
        (a - b).mag() <= tol * maxima[i].sqrt() * maxima[j].sqrt()
    };
    for j in 0..n {
        let (mut p, mut q) = (ptr[j], tptr[j]);
        let (pe, qe) = (ptr[j + 1], tptr[j + 1]);
        while p < pe || q < qe {
            let (i, k) = (if p < pe { idx[p] } else { NONE }, if q < qe { tidx[q] } else { NONE });
            let a = if i <= k { vals[p] } else { T::ZERO };
            let b = if k <= i { tvals[q] } else { T::ZERO };
            if !close(i.min(k), j, a, b) {
                return false;
            }
            p += usize::from(i <= k);
            q += usize::from(k <= i);
        }
    }
    true
}

/// The values of the transpose of a matrix with a symmetric pattern.
pub fn transposed_values<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> Vec<T> {
    let mut out = vec![T::ZERO; ptr[n]];
    let mut rest = &mut out[..];
    let tasks: Vec<_> = column_ranges(n, ptr)
        .into_iter()
        .map(|r| (r.clone(), rest.split_off_mut(..ptr[r.end] - ptr[r.start]).expect("ranges cover all entries")))
        .collect();
    pool::map(tasks, |(range, out)| {
        let mut cursors = Cursors::new(range.start, n, ptr, idx);
        let start = ptr[range.start];
        for j in range {
            for p in ptr[j]..ptr[j + 1] {
                let q = cursors.advance(j, idx[p], |_| {});
                debug_assert_eq!(idx[q], j);
                out[p - start] = vals[q];
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lu::flip;

    /// Both functions, which must agree on symmetric patterns.
    fn check(n: usize, ptr: &[usize], idx: &[usize], vals: &[f64], tol: f64) -> bool {
        let (tp, ti, tv) = flip(n, ptr, idx, vals);
        let s = symmetry(n, ptr, idx, vals, Some(tol));
        let general = is_symmetric(n, ptr, idx, vals, &tp, &ti, &tv, tol);
        let entries = || (0..n).flat_map(|j| idx[ptr[j]..ptr[j + 1]].iter().map(move |&i| (i, j)));
        let mut expected: Vec<_> =
            entries().filter(|&(i, j)| idx[ptr[i]..ptr[i + 1]].binary_search(&j).is_err()).collect();
        expected.sort_unstable();
        if let Some(unpaired) = &s.unpaired {
            assert_eq!(*unpaired, expected);
            assert_eq!(s.values, general);
        } else {
            assert!(20 * expected.len() > entries().filter(|(i, j)| i != j).count());
        }
        if expected.is_empty() {
            assert!(s.unpaired.is_some());
            assert_eq!(transposed_values(n, ptr, idx, vals).iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                       tv.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
        general
    }

    #[test]
    fn small_matrices() {
        let full = |a: [f64; 4], tol| check(2, &[0, 2, 4], &[0, 1, 0, 1], &a, tol);
        assert!(full([1.0, 2.0, 2.0, 3.0], 0.0));
        assert!(full([1.0, 2.0, 2.0 + 1e-15, 3.0], 1e-14));
        assert!(!full([1.0, 2.0, 2.0 + 1e-12, 3.0], 1e-14));
        assert!(!full([1.0, f64::NAN, f64::NAN, 3.0], 1e-14));
        assert!(!full([f64::NAN, 1.0, 1.0, 3.0], 1e-14));
        // relative to the rows and columns, not to the matrix
        assert!(!full([1.0, 1e-20, 2e-20, 1e-30], 1e-14) && full([1.0, 1e-20, 2e-20, 1.0], 1e-14));
        // an entry that is missing on one side: [[1, 1e-20], [0, 1]]
        assert!(check(2, &[0, 1, 3], &[0, 0, 1], &[1.0, 1e-20, 1.0], 1e-14));
        assert!(!check(2, &[0, 1, 3], &[0, 0, 1], &[1.0, 1e-20, 1.0], 0.0));
        assert!(check(0, &[0], &[], &[], 0.0));
    }

    fn random_matrices() {
        let mut seed = 5u64;
        let mut random = move |m: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % m
        };
        for case in 0..40 {
            // large enough for several threads in some cases
            let n = if case % 8 == 0 { 30_000 } else { 1 + random(300) };
            let mut cols = vec![vec![]; n];
            for _ in 0..random(8 * n) + if n > 1000 { 6 * n } else { 0 } {
                let (i, j) = (random(n), random(n));
                cols[i].push(j);
                cols[j].push(i);
            }
            if case % 4 == 1 {
                for _ in 0..1 + n / 1000 {
                    cols[random(n)].push(random(n)); // perhaps not symmetric
                }
            }
            let (mut ptr, mut idx) = (vec![0], vec![]);
            for c in &mut cols {
                c.sort_unstable();
                c.dedup();
                idx.extend_from_slice(c);
                ptr.push(idx.len());
            }
            let mut vals: Vec<f64> = vec![];
            for j in 0..n {
                vals.extend(cols[j].iter().map(|&i| 1.0 + (i.min(j) * 7 + i.max(j)) as f64));
            }
            let symmetric = check(n, &ptr, &idx, &vals, 0.0);
            assert!(symmetric || case % 4 == 1);
            if !vals.is_empty() {
                let k = random(vals.len());
                vals[k] *= 1.5;
                check(n, &ptr, &idx, &vals, 1e-14);
            }
        }
    }

    #[test]
    fn compared_with_the_transpose() {
        random_matrices();
        #[cfg(feature = "parallel")]
        rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap().install(random_matrices);
    }
}
