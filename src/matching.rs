//! Row permutation for matrices without a usable diagonal.
//!
//! The analysis works on the pattern of A + A^T and prefers diagonal pivots.
//! That suits matrices with a nearly symmetric pattern, zero diagonal blocks
//! of saddle-point systems included, but if the rows of such a matrix come in
//! an arbitrary order, almost every pivot is delayed and the fronts become
//! dense. For these matrices the rows are first permuted so that every
//! diagonal entry is a nonzero, preferably a large one (a maximum transversal,
//! like the one UMFPACK and KLU start from).

use crate::error::Error;
use crate::scalar::Scalar;

const NONE: usize = usize::MAX;
/// Patterns at least this symmetric are left alone.
const SYMMETRIC: f64 = 0.5;
/// A diagonal entry of at least this fraction of its column's maximum is kept.
const KEEP: f64 = 0.1;

/// Whether the matrix should be permuted: some diagonal entries are missing
/// and fewer than half of the off-diagonal entries have a counterpart.
/// (`ptr`, `idx`) and (`tptr`, `tidx`) are the patterns of A and of A^T.
fn needs_matching(n: usize, ptr: &[usize], idx: &[usize], tptr: &[usize], tidx: &[usize]) -> bool {
    let (mut diag, mut off, mut paired) = (0usize, 0usize, 0usize);
    for j in 0..n {
        let (x, y) = (&idx[ptr[j]..ptr[j + 1]], &tidx[tptr[j]..tptr[j + 1]]);
        let mut q = 0;
        for &i in x {
            if i == j {
                diag += 1;
                continue;
            }
            off += 1;
            while q < y.len() && y[q] < i {
                q += 1;
            }
            paired += usize::from(q < y.len() && y[q] == i);
        }
    }
    diag < n && (paired as f64) < SYMMETRIC * off as f64
}

/// The row order `perm` (new row -> row of A) that puts nonzeros on the
/// diagonal, or `None` if the matrix is better left as it is. A is given
/// column-compressed, `tptr`/`tidx` is its row-compressed pattern.
pub fn row_matching<T: Scalar>(
    n: usize,
    ptr: &[usize],
    idx: &[usize],
    vals: &[T],
    tptr: &[usize],
    tidx: &[usize],
) -> Result<Option<Vec<usize>>, Error> {
    if !needs_matching(n, ptr, idx, tptr, tidx) {
        return Ok(None);
    }
    let mag = |p: usize| vals[p].mag();
    let mut row_of = vec![NONE; n]; // column -> matched row
    let mut col_of = vec![NONE; n]; // row -> matched column
    let mut colmax = vec![0.0f64; n];
    for j in 0..n {
        for p in ptr[j]..ptr[j + 1] {
            colmax[j] = colmax[j].max(mag(p));
        }
        if let Ok(k) = idx[ptr[j]..ptr[j + 1]].binary_search(&j) {
            let v = mag(ptr[j] + k);
            if v > 0.0 && v >= KEEP * colmax[j] {
                row_of[j] = j;
                col_of[j] = j;
            }
        }
    }
    // greedy: the largest free entry of each column if it is large, the
    // largest entries of columns first
    for tol in [1.0, 0.5, KEEP] {
        for j in 0..n {
            if row_of[j] != NONE {
                continue;
            }
            let mut best = (0.0, NONE);
            for p in ptr[j]..ptr[j + 1] {
                if col_of[idx[p]] == NONE && mag(p) > best.0 {
                    best = (mag(p), idx[p]);
                }
            }
            if best.1 != NONE && best.0 >= tol * colmax[j] {
                row_of[j] = best.1;
                col_of[best.1] = j;
            }
        }
    }
    // augmenting paths for the rest (depth-first with lookahead, as in MC21):
    // first through large entries only, in the end through all nonzeros
    for tol in [0.5, KEEP, 0.0] {
        let ok = |j: usize, p: usize| mag(p) > 0.0 && mag(p) >= tol * colmax[j];
        let mut seen = vec![NONE; n];
        let mut look = ptr[..n].to_vec(); // rows before `look` are matched for good
        let mut next = vec![0usize; n];
        let mut via = vec![NONE; n]; // the row through which a column was left
        for j0 in 0..n {
            if row_of[j0] != NONE {
                continue;
            }
            let mut stack = vec![j0];
            seen[j0] = j0;
            next[j0] = ptr[j0];
            while let Some(&j) = stack.last() {
                let mut end = NONE;
                while look[j] < ptr[j + 1] {
                    let p = look[j];
                    look[j] += 1;
                    if ok(j, p) && col_of[idx[p]] == NONE {
                        end = idx[p];
                        break;
                    }
                }
                if end != NONE {
                    // flip the path
                    via[j] = end;
                    for &c in &stack {
                        row_of[c] = via[c];
                        col_of[via[c]] = c;
                    }
                    break;
                }
                let mut deeper = false;
                while next[j] < ptr[j + 1] {
                    let p = next[j];
                    next[j] += 1;
                    let c = col_of[idx[p]];
                    if ok(j, p) && seen[c] != j0 {
                        seen[c] = j0;
                        next[c] = ptr[c];
                        via[j] = idx[p];
                        stack.push(c);
                        deeper = true;
                        break;
                    }
                }
                if !deeper {
                    stack.pop();
                }
            }
        }
    }
    if row_of.contains(&NONE) {
        return Err(Error::Singular); // structurally singular
    }
    Ok(Some(row_of))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lu::flip;

    fn matching(n: usize, dense: &[f64]) -> Result<Option<Vec<usize>>, Error> {
        let (mut p, mut i, mut v) = (vec![0], vec![], vec![]);
        for j in 0..n {
            for r in 0..n {
                if dense[r * n + j] != 0.0 {
                    i.push(r);
                    v.push(dense[r * n + j]);
                }
            }
            p.push(i.len());
        }
        let (tp, ti, _) = flip(n, &p, &i, &v);
        row_matching(n, &p, &i, &v, &tp, &ti)
    }

    #[test]
    fn cyclic_shift() {
        // A[i, i + 1 mod n] != 0 only: the matching is the shift itself
        let n = 5;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            a[i * n + (i + 1) % n] = 1.0;
        }
        assert_eq!(matching(n, &a), Ok(Some(vec![4, 0, 1, 2, 3])));
    }

    #[test]
    fn needs_an_augmenting_path() {
        #[rustfmt::skip]
        let a = [
            0.0, 5.0, 4.0, 0.0,
            0.0, 0.0, 3.0, 0.0,
            2.0, 0.0, 0.0, 9.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let m = matching(4, &a).unwrap().unwrap();
        assert!((0..4).all(|j| a[m[j] * 4 + j] != 0.0), "{m:?}");
    }

    #[test]
    fn structurally_singular() {
        #[rustfmt::skip]
        let a = [
            0.0, 1.0, 1.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 1.0,
        ];
        assert_eq!(matching(3, &a), Err(Error::Singular));
    }

    #[test]
    fn saddle_point_is_left_alone() {
        #[rustfmt::skip]
        let a = [
            2.0, 0.0, 1.0,
            0.0, 2.0, 1.0,
            1.0, 1.0, 0.0,
        ];
        assert_eq!(matching(3, &a), Ok(None));
    }
}
