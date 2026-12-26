//! Multifrontal factorization P A P^T = L D L^T of symmetric matrices (also
//! complex symmetric ones), with half the arithmetic and memory of LU.
//!
//! The pivots are diagonal entries that satisfy the same threshold as in LU.
//! Others are passed on to the parent front, and those that are left in a root
//! are eliminated by LU. This is meant for matrices where nearly all diagonal
//! entries are acceptable: definite ones, but also the usual saddle-point
//! problems. If too many are not, the factorization gives up, and the caller
//! uses LU.

use crate::error::Error;
use crate::kernels::Work;
use crate::lu::{axpy, lu_partial, max_mag, runs, Contribution, Front, MAPS, THRESHOLD};
use crate::scalar::Scalar;
use crate::symbolic::{Symbolic, NONE};
use crate::tree::{self, Fronts};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Pivots per block, and per sub-block of it.
const NB: usize = 64;
const SB: usize = 8;

/// Whether A, given column- and row-compressed, is symmetric up to rounding:
/// |a_ij - a_ji| <= tol * sqrt(m_i m_j), where m_i is the largest magnitude in
/// row and column i. Entries missing on one side count as zeros.
pub fn is_symmetric<T: Scalar>(
    n: usize, ptr: &[usize], idx: &[usize], vals: &[T], tptr: &[usize], tidx: &[usize], tvals: &[T], tol: f64,
) -> bool {
    let mut scale: Vec<f64> = vec![]; // computed when first needed
    let mut close = |i: usize, j: usize, a: T, b: T| {
        if a == b {
            return true;
        }
        if scale.is_empty() {
            scale = vec![0.0; n];
            for j in 0..n {
                for p in ptr[j]..ptr[j + 1] {
                    let v = vals[p].mag();
                    scale[j] = scale[j].max(v);
                    scale[idx[p]] = scale[idx[p]].max(v);
                }
            }
        }
        (a - b).mag() <= tol * scale[i].sqrt() * scale[j].sqrt()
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

/// Swap rows and columns p < q of a symmetric matrix of which only the lower
/// triangle is stored; columns before p hold L.
unsafe fn swap_symmetric<T>(f: *mut T, n: usize, p: usize, q: usize) {
    let at = |i: usize, j: usize| f.add(i + j * n);
    for j in 0..p {
        std::ptr::swap(at(p, j), at(q, j));
    }
    std::ptr::swap(at(p, p), at(q, q));
    for i in p + 1..q {
        std::ptr::swap(at(i, p), at(q, i));
    }
    for i in q + 1..n {
        std::ptr::swap(at(i, p), at(i, q));
    }
}

/// Partial L D L^T of the first `kf` columns of the lower triangle of an
/// nf x nf front. Returns the number of pivots; `ids` is permuted alongside.
///
/// # Safety
/// `f` must address nf * nf entries, and `ids` have at least kf elements.
unsafe fn ldlt_partial<T: Scalar>(f: *mut T, nf: usize, kf: usize, ids: &mut [usize], thresh: f64, w: &mut Work, par: bool) -> usize {
    let at = |i: usize, j: usize| f.add(i + j * nf);
    let mut npiv = 0;
    let mut kend = kf; // the columns from here to kf were rejected
    let mut last = 0; // pivots when all of the rejected ones were tried last
    let mut u: Vec<T> = vec![]; // D L^T of the block
    loop {
        while npiv < kend {
            let b0 = npiv;
            let b1 = (b0 + NB).min(kend);
            let mut e1 = b1; // block columns from here on were rejected
            // the pivots s0..npiv times D, for the update of the columns lo..hi
            let mut dlt = |s0: usize, npiv: usize, lo: usize, hi: usize| {
                let nb = npiv - s0;
                u.clear();
                u.resize(nb * (hi - lo), T::ZERO);
                for t in 0..nb {
                    let d = *at(s0 + t, s0 + t);
                    for j in 0..hi - lo {
                        u[j * nb + t] = *at(lo + j, s0 + t) * d;
                    }
                }
                u.as_ptr()
            };
            // swap the columns from..to with the last ones before `end`
            let mut set_aside = |from: usize, to: usize, end: usize| {
                for i in 0..(to - from).min(end - to) {
                    swap_symmetric(f, nf, from + i, end - 1 - i);
                    ids.swap(from + i, end - 1 - i);
                }
                end - (to - from)
            };
            while npiv < e1 {
                // a few pivots one by one, then the rest of the block
                let s0 = npiv;
                let s1 = (s0 + SB).min(e1);
                let mut e = s1; // sub-block columns from here on were rejected
                while npiv < e {
                    let p = npiv;
                    let d = *at(p, p);
                    let below = nf - p - 1;
                    let mut colmax = 0.0;
                    max_mag::<T, 1>(std::slice::from_raw_parts(at(p, p), below + 1), &mut colmax);
                    if !(d.mag() >= thresh * colmax && d.mag() > 0.0) {
                        e = set_aside(p, p + 1, e);
                        continue;
                    }
                    // SAFETY (slices): different columns
                    let inv = T::ONE / d;
                    let col = std::slice::from_raw_parts_mut(at(p, p), below + 1);
                    col[1..].iter_mut().for_each(|x| *x *= inv);
                    for c in p + 1..s1 {
                        let a = col[c - p] * d;
                        if a != T::ZERO {
                            axpy::<T, 1>(std::slice::from_raw_parts_mut(at(c, c), nf - c), a, &col[c - p..]);
                        }
                    }
                    npiv += 1;
                }
                let nb = npiv - s0;
                if nb > 0 && s1 < b1 {
                    // (this writes above the diagonal, where nothing is stored)
                    let b = dlt(s0, npiv, s1, b1);
                    T::gemm_sub(nf - s1, b1 - s1, nb, at(s1, s0), nf, b, nb, at(s1, s1), nf, w, par);
                }
                e1 = set_aside(npiv, s1, e1);
            }
            // update of the columns after the block, lower triangle only
            let (nb, m) = (npiv - b0, nf - b1);
            if nb > 0 && m > 0 {
                let b = dlt(b0, npiv, b1, nf);
                T::gemm_sub_lower(m, nb, at(b1, b0), nf, b, nb, at(b1, b1), nf, w, par);
            }
            kend = set_aside(npiv, b1, kend);
        }
        // the elimination of the others may have made rejected ones acceptable
        if kend == kf || npiv == last {
            return npiv;
        }
        last = npiv;
        kend = kf;
    }
}

/// The matrix in both orientations; its symmetric part is factorized.
pub(crate) struct Ldlt<'a, T> {
    pub pool: tree::BufPool<T>,
    pub diag_thresh: f64,
    /// factors for rows and columns: the fronts hold the scaled matrix
    pub scaling: Option<&'a [f64]>,
    pub sym: &'a Symbolic,
    pub colptr: &'a [usize],
    pub rowidx: &'a [usize],
    pub vals: &'a [T],
    pub rowptr: &'a [usize],
    pub colidx: &'a [usize],
    pub rvals: &'a [T],
    /// pivots passed on to a parent so far
    pub delayed: AtomicUsize,
}

impl<T: Scalar> Fronts for Ldlt<'_, T> {
    /// only the lower triangle is valid
    type Up = Contribution<T>;
    type Out = (Front<T>, usize);

    fn front(&self, s: usize, kids: Vec<Contribution<T>>, w: &mut Work, par: bool) -> Result<(Self::Out, Option<Contribution<T>>), Error> {
        let sym = self.sym;
        let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
        let mut ids: Vec<usize> = kids.iter().flat_map(|c| &c.rows[..c.ndel]).copied().collect();
        let ndel = ids.len();
        ids.extend(f..l);
        let kf = ids.len();
        ids.extend_from_slice(&sym.sn_rows[s]);
        let nf = ids.len();
        let mut front = self.pool.zeros(nf * nf)?;
        let locs: Vec<Vec<usize>> = MAPS.with(|mp| {
            let map = &mut mp.borrow_mut().0;
            if map.len() < sym.n {
                map.resize(sym.n, NONE);
            }
            for (k, &r) in ids.iter().enumerate() {
                map[r] = k;
            }
            for j in f..l {
                let v = sym.order[j];
                let col = &mut front[map[j] * nf..][..nf];
                // half of a_ij and half of a_ji: exact if they are equal
                let column = self.rowidx[self.colptr[v]..self.colptr[v + 1]].iter().zip(&self.vals[self.colptr[v]..]);
                let row = self.colidx[self.rowptr[v]..self.rowptr[v + 1]].iter().zip(&self.rvals[self.rowptr[v]..]);
                for (&i, &x) in column.chain(row) {
                    let pos = sym.pos[i];
                    if pos >= j {
                        col[map[pos]] += x.scale(self.scaling.map_or(0.5, |r| 0.5 * r[i] * r[v]));
                    }
                }
            }
            kids.iter().map(|c| c.rows.iter().map(|&r| map[r]).collect()).collect()
        });
        // The rows of a child keep their order in this front (its delayed ones
        // come first in both), so lower triangles map to lower triangles.
        debug_assert!(locs.iter().all(|l| l.windows(2).all(|w| w[0] < w[1])));
        let ea: usize = locs.iter().map(|l| l.len() * l.len() / 2).sum();
        let loc_runs: Vec<_> = locs.iter().map(|l| runs(l)).collect();
        // SAFETY: writes only front columns lo..hi; concurrent calls get
        // disjoint ranges
        let extend_add = |lo: usize, hi: usize, fr: *mut T| unsafe {
            for ((c, loc), runs) in kids.iter().zip(&locs).zip(&loc_runs) {
                let mc = loc.len();
                let mut skip = 0; // runs above the diagonal
                for jj in 0..mc {
                    while runs[skip].0 + runs[skip].2 <= jj {
                        skip += 1;
                    }
                    if loc[jj] < lo || loc[jj] >= hi {
                        continue;
                    }
                    let dst = fr.add(loc[jj] * nf);
                    let src = &c.m[c.at + jj * c.ld..][..mc];
                    for &(from, to, len) in &runs[skip..] {
                        let cut = jj.saturating_sub(from);
                        for (i, &v) in src[from + cut..from + len].iter().enumerate() {
                            *dst.add(to + cut + i) += v;
                        }
                    }
                }
            }
        };
        let fp = front.as_mut_ptr();
        if !(par && tree::par_columns(ea, nf, |lo, hi, p| extend_add(lo, hi, p.0), fp)) {
            extend_add(0, nf, fp);
        }
        for c in kids {
            self.pool.give(c.m);
        }

        let thresh = self.diag_thresh.max(THRESHOLD);
        // SAFETY: the front has nf * nf entries
        let np = unsafe { ldlt_partial(front.as_mut_ptr(), nf, kf, &mut ids, thresh, w, par) };
        let root = sym.sn_parent[s] == NONE;
        if np < kf {
            if root {
                return Ok(((self.finish_root(front, nf, np, ids, w, par)?, ndel), None));
            }
            // Give up before the fronts become huge: LU also finds pivots off
            // the diagonal. The total does not depend on the order of the
            // fronts, so neither does the decision.
            let total = self.delayed.fetch_add(kf - np, Ordering::Relaxed) + kf - np;
            if total > sym.n / 2 {
                return Err(Error::Singular);
            }
        }
        let mut lpan = tree::zeros_huge(nf * np)?;
        for q in 0..np {
            lpan[q * nf + q..(q + 1) * nf].copy_from_slice(&front[q * nf + q..(q + 1) * nf]);
        }
        if let Some(rs) = self.scaling {
            // from R A R = L D L^T follows A = (R^-1 L S) (S^-1 D S^-1) (...)^T
            // with S: the factors of the pivots
            let r: Vec<f64> = ids.iter().map(|&i| rs[sym.order[i]]).collect();
            let rinv: Vec<f64> = r.iter().map(|r| 1.0 / r).collect();
            for (q, col) in lpan.chunks_exact_mut(nf).enumerate() {
                col[q] = col[q].scale(rinv[q] * rinv[q]);
                col[q + 1..].iter_mut().zip(&rinv[q + 1..]).for_each(|(l, ri)| *l = l.scale(ri * r[q]));
            }
        }
        let mut up = None;
        if !root && nf > np {
            let m = nf - np;
            let (rows, ndel) = (ids[np..].to_vec(), kf - np);
            if nf * nf <= m * m + m * m / 2 {
                let m = std::mem::take(&mut front);
                up = Some(Contribution { rows, cols: vec![], ndel, m, at: np * nf + np, ld: nf });
            } else {
                let mut cb = self.pool.zeros(m * m)?;
                for jj in 0..m {
                    let src = (np + jj) * nf + np;
                    cb[jj * m + jj..(jj + 1) * m].copy_from_slice(&front[src + jj..src + m]);
                }
                up = Some(Contribution { rows, cols: vec![], ndel, m: cb, at: 0, ld: m });
            }
        }
        self.pool.give(front);
        Ok(((Front { np, nf, rows: ids.clone(), cols: ids, l: lpan, u: vec![], symmetric: true }, ndel), up))
    }
}

impl<T: Scalar> Ldlt<'_, T> {
    /// Eliminate the pivots of a root front after the first `np` with LU. The
    /// result is an ordinary LU front.
    fn finish_root(&self, mut front: Vec<T>, nf: usize, np: usize, ids: Vec<usize>, w: &mut Work, par: bool) -> Result<Front<T>, Error> {
        // the rest of the matrix, both triangles
        let m = nf - np;
        let mut rest = self.pool.zeros(m * m)?;
        for j in 0..m {
            for i in j..m {
                let v = front[(np + j) * nf + np + i];
                rest[j * m + i] = v;
                rest[i * m + j] = v;
            }
        }
        let mut row: Vec<usize> = (0..m).collect();
        let mut col = row.clone();
        // SAFETY: `rest` has m * m entries
        let k = unsafe { lu_partial(rest.as_mut_ptr(), m, m, &mut row, &mut col, true, self.diag_thresh, w, par)? };
        debug_assert!(k == m && col.iter().enumerate().all(|(i, &c)| i == c));
        // U = D L^T for the first pivots, and their L in the new row order
        for q in 0..np {
            let d = front[q * nf + q];
            for c in q + 1..nf {
                front[c * nf + q] = front[q * nf + c] * d;
            }
            let below: Vec<T> = row.iter().map(|&i| front[q * nf + np + i]).collect();
            front[q * nf + np..(q + 1) * nf].copy_from_slice(&below);
        }
        for j in 0..m {
            front[(np + j) * nf + np..][..m].copy_from_slice(&rest[j * m..(j + 1) * m]);
        }
        self.pool.give(rest);
        let rows: Vec<usize> = (0..np).map(|i| ids[i]).chain(row.iter().map(|&i| ids[np + i])).collect();
        if let Some(s) = self.scaling {
            let r: Vec<f64> = rows.iter().map(|&i| s[self.sym.order[i]]).collect();
            for (j, col) in front.chunks_exact_mut(nf).enumerate() {
                let c = 1.0 / s[self.sym.order[ids[j]]];
                for (i, x) in col.iter_mut().enumerate() {
                    *x = x.scale(if i <= j { c / r[i] } else { r[j] / r[i] });
                }
            }
        }
        Ok(Front { np: nf, nf, rows, cols: ids, l: front, u: vec![], symmetric: false })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symmetry() {
        let check = |a: [f64; 4], tol| {
            let (ptr, idx) = ([0, 2, 4], [0, 1, 0, 1]);
            is_symmetric(2, &ptr, &idx, &a, &ptr, &idx, &[a[0], a[2], a[1], a[3]], tol)
        };
        assert!(check([1.0, 2.0, 2.0, 3.0], 0.0));
        assert!(check([1.0, 2.0, 2.0 + 1e-15, 3.0], 1e-14));
        assert!(!check([1.0, 2.0, 2.0 + 1e-12, 3.0], 1e-14));
        assert!(!check([1.0, f64::NAN, f64::NAN, 3.0], 1e-14));
        // relative to the rows and columns, not to the matrix
        assert!(!check([1.0, 1e-20, 2e-20, 1e-30], 1e-14) && check([1.0, 1e-20, 2e-20, 1.0], 1e-14));
        // an entry that is missing on one side: [[1, 1e-20], [0, 1]]
        let (p, i, v, tp, ti) = ([0, 1, 3], [0, 0, 1], [1.0, 1e-20, 1.0], [0, 2, 3], [0, 1, 1]);
        assert!(is_symmetric(2, &p, &i, &v, &tp, &ti, &[1.0, 1e-20, 1.0], 1e-14));
        assert!(!is_symmetric(2, &p, &i, &v, &tp, &ti, &[1.0, 1e-20, 1.0], 0.0));
    }

    #[test]
    fn swaps_keep_the_matrix_symmetric() {
        let n = 6;
        let value = |i: usize, j: usize| (10 * i.min(j) + i.max(j)) as f64;
        for (p, q) in [(0, 1), (1, 4), (2, 5), (0, 5)] {
            let mut f: Vec<f64> = (0..n * n).map(|k| if k % n >= k / n { value(k % n, k / n) } else { -1.0 }).collect();
            let mut order: Vec<usize> = (0..n).collect();
            order.swap(p, q);
            unsafe { swap_symmetric(f.as_mut_ptr(), n, p, q) };
            for j in p..n {
                for i in j..n {
                    assert_eq!(f[j * n + i], value(order[i], order[j]), "{p} {q}: {i} {j}");
                }
            }
        }
    }
}
