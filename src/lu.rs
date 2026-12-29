//! Multifrontal LU factorisation P A Q = L U on the symmetric-structure
//! analysis, with threshold partial pivoting inside each front and delayed
//! pivots (a fully summed column without an acceptable pivot is passed to the
//! parent front, as in MUMPS). Ids below are elimination positions.

use crate::error::Error;
use crate::kernels::{simd, Work};
use crate::ldlt::Ldlt;
use crate::scalar::Scalar;
use crate::symbolic::{Symbolic, NONE};
use crate::tree::{self, Fronts};
use std::cell::RefCell;
use std::sync::Arc;

thread_local! {
    /// row/column position -> local index of the current front (length n),
    /// borrowed only while a front is assembled, never across a call that may
    /// run other rayon jobs. Entries are written before they are read, so stale
    /// values from earlier fronts are harmless.
    pub(crate) static MAPS: RefCell<(Vec<usize>, Vec<usize>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Relative pivot threshold: |pivot| >= THRESHOLD * max |column entry|, or the
/// column is delayed to the parent front.
pub const THRESHOLD: f64 = 0.01;
const NB: usize = 32;

pub(crate) struct Front<T> {
    pub np: usize,
    pub nf: usize,
    pub rows: Vec<usize>,
    pub cols: Vec<usize>,
    /// nf x np: unit-lower L below the diagonal, U11 on and above it
    pub l: Vec<T>,
    /// np x (nf - np), leading dimension np
    pub u: Vec<T>,
    /// U is D L^T and not stored: `l` has D on its diagonal and zeros above,
    /// `u` is empty, `rows` and `cols` are the same
    pub symmetric: bool,
}

pub struct LuFactor<T> {
    pub sym: Arc<Symbolic>,
    pub(crate) fronts: Vec<Front<T>>,
    /// how the solves are split
    pub(crate) plan: crate::solve::Plan,
    pub delayed: usize,
    /// computed as L D L^T (a root front may still be an LU)
    pub symmetric: bool,
}

/// What a front passes on to its parent.
pub(crate) struct Contribution<T> {
    pub rows: Vec<usize>,
    /// empty if the matrix is symmetric
    pub cols: Vec<usize>,
    pub ndel: usize,
    /// column j is `m[at + j * ld..][..rows.len()]`
    pub m: Vec<T>,
    pub at: usize,
    pub ld: usize,
}

simd! {
    /// y -= a x
    pub(crate) fn axpy(y: &mut [T], a: T, x: &[T]) {
        let _ = K;
        for (y, &x) in y.iter_mut().zip(x) {
            *y = y.mul_sub::<FMA>(a, x);
        }
    }
}

simd! {
    /// The largest magnitude; NaN is ignored.
    pub(crate) fn max_mag(x: &[T], out: &mut f64) {
        let _ = (K, FMA);
        let (chunks, rest) = x.as_chunks::<8>();
        let mut m = [0.0f64; 8];
        for c in chunks {
            for (m, x) in m.iter_mut().zip(c) {
                let v = x.mag();
                *m = if v > *m { v } else { *m };
            }
        }
        *out = m.iter().copied().chain(rest.iter().map(|x| x.mag())).fold(0.0, f64::max);
    }
}

simd! {
    /// x <- L^-1 x for a column x, with the unit lower triangle of `l` (order
    /// and leading dimension `x.len()`), four pivots at a time.
    fn lower_column(x: &mut [T], l: &[T]) {
        let _ = K;
        let n = x.len();
        let l = &l[..n * n];
        let mut t = 0;
        while t + 4 <= n {
            let (l0, rest) = l[t * n..(t + 4) * n].split_at(n);
            let (l1, rest) = rest.split_at(n);
            let (l2, l3) = rest.split_at(n);
            let x0 = x[t];
            let x1 = x[t + 1].mul_sub::<FMA>(l0[t + 1], x0);
            let x2 = x[t + 2].mul_sub::<FMA>(l0[t + 2], x0).mul_sub::<FMA>(l1[t + 2], x1);
            let x3 = x[t + 3].mul_sub::<FMA>(l0[t + 3], x0).mul_sub::<FMA>(l1[t + 3], x1).mul_sub::<FMA>(l2[t + 3], x2);
            (x[t + 1], x[t + 2], x[t + 3]) = (x1, x2, x3);
            t += 4;
            let (l0, l1, l2, l3) = (&l0[t..], &l1[t..], &l2[t..], &l3[t..]);
            for (i, x) in x[t..].iter_mut().enumerate() {
                *x = x
                    .mul_sub::<FMA>(l0[i], x0)
                    .mul_sub::<FMA>(l1[i], x1)
                    .mul_sub::<FMA>(l2[i], x2)
                    .mul_sub::<FMA>(l3[i], x3);
            }
        }
        for t in t..n {
            for i in t + 1..n {
                x[i] = x[i].mul_sub::<FMA>(l[t * n + i], x[t]);
            }
        }
    }
}

/// Runs of consecutive target indices: (first source, first target, length).
pub(crate) fn runs(target: &[usize]) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = vec![];
    for (i, &t) in target.iter().enumerate() {
        match out.last_mut() {
            Some(r) if r.1 + r.2 == t => r.2 += 1,
            _ => out.push((i, t, 1)),
        }
    }
    out
}

/// Partial LU of the first `kf` (fully summed) columns of an nf x nf front.
/// Returns the number of pivots; rows/cols are permuted alongside.
pub(crate) unsafe fn lu_partial<T: Scalar>(
    f: *mut T,
    nf: usize,
    kf: usize,
    rows: &mut [usize],
    cols: &mut [usize],
    force: bool,
    diag_thresh: f64,
    w: &mut Work,
    par: bool,
) -> Result<usize, Error> {
    let ld = nf;
    let at = |i: usize, j: usize| f.add(i + j * ld);
    let mut npiv = 0usize;
    let mut kend = kf;
    // copy of the current diagonal block
    let mut tri = [const { std::mem::MaybeUninit::<T>::uninit() }; NB * NB];
    while npiv < kend {
        let b0 = npiv;
        let mut b1 = (b0 + NB).min(kend);
        while npiv < b1 {
            let p = npiv;
            // pivot search among the fully summed rows, threshold over all rows
            let col = at(0, p);
            let mut colmax = 0.0f64;
            max_mag::<T, 1>(std::slice::from_raw_parts(col.add(p), nf - p), &mut colmax);
            let diag = (*col.add(p)).mag();
            let mut r = p;
            if !(diag >= diag_thresh * colmax && diag > 0.0) {
                let mut best = 0.0f64;
                for i in p..kf {
                    let v = (*col.add(i)).mag();
                    if v > best {
                        best = v;
                        r = i;
                    }
                }
            }
            let piv = (*col.add(r)).mag();
            if piv > 0.0 && (piv >= THRESHOLD * colmax || force) {
                if r != p {
                    for j in 0..nf {
                        std::ptr::swap(at(p, j), at(r, j));
                    }
                    rows.swap(p, r);
                }
                let inv = T::ONE / *at(p, p);
                for i in p + 1..nf {
                    *at(i, p) *= inv;
                }
                // rank-1 update of the rest of the panel and of delayed columns
                for c in (p + 1..b1).chain(kend..kf) {
                    let u = *at(p, c);
                    if u != T::ZERO {
                        let m = nf - p - 1;
                        // SAFETY (slices): below the diagonal of two different columns
                        axpy::<T, 1>(std::slice::from_raw_parts_mut(at(p + 1, c), m), u, std::slice::from_raw_parts(at(p + 1, p), m));
                    }
                }
                npiv += 1;
            } else {
                if force {
                    return Err(Error::Singular);
                }
                // delay column p: swap in the last candidate column
                let q = kend - 1;
                if q != p {
                    if q >= b1 {
                        // bring column q up to date with this block's pivots
                        for t in b0..npiv {
                            let u = *at(t, q);
                            if u != T::ZERO {
                                for i in t + 1..nf {
                                    *at(i, q) -= *at(i, t) * u;
                                }
                            }
                        }
                    }
                    for i in 0..nf {
                        std::ptr::swap(at(i, p), at(i, q));
                    }
                    cols.swap(p, q);
                }
                kend -= 1;
                b1 = b1.min(kend);
            }
        }
        // block update with pivots b0..npiv of the columns not in the panel
        let nb = npiv - b0;
        if nb > 0 {
            for t in 0..nb {
                std::ptr::copy_nonoverlapping(at(b0, b0 + t), tri.as_mut_ptr().cast::<T>().add(t * nb), nb);
            }
            // SAFETY: just written
            let tri = std::slice::from_raw_parts(tri.as_ptr().cast::<T>(), nb * nb);
            for (c0, c1) in [(b1, kend), (kf, nf)] {
                if c1 <= c0 {
                    continue;
                }
                for j in c0..c1 {
                    lower_column::<T, 1>(std::slice::from_raw_parts_mut(at(b0, j), nb), tri);
                }
                if npiv < nf {
                    T::gemm_sub(nf - npiv, c1 - c0, nb, at(npiv, b0), ld, at(b0, c0), ld, at(npiv, c0), ld, w, par);
                }
            }
        }
    }
    Ok(npiv)
}

/// The matrix A in both orientations: column-compressed (`colptr`,
/// `rowidx`, `vals`) for the lower parts of the fronts and row-compressed
/// (`rowptr`, `colidx`, `rvals`) for the upper parts.
struct Lu<'a, T> {
    pool: tree::BufPool<T>,
    diag_thresh: f64,
    /// row and column factors: the fronts hold the scaled matrix
    scaling: Option<&'a (Vec<f64>, Vec<f64>)>,
    sym: &'a Symbolic,
    colptr: &'a [usize],
    rowidx: &'a [usize],
    vals: &'a [T],
    rowptr: &'a [usize],
    colidx: &'a [usize],
    rvals: &'a [T],
}

/// The other orientation of a compressed matrix (counting sort; the indices
/// within each output line come out sorted).
pub fn flip<T: Scalar>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> (Vec<usize>, Vec<usize>, Vec<T>) {
    let nnz = ptr[n];
    let mut optr = vec![0usize; n + 1];
    for &i in &idx[..nnz] {
        optr[i + 1] += 1;
    }
    for i in 0..n {
        optr[i + 1] += optr[i];
    }
    let mut fill = optr[..n].to_vec();
    let mut oidx = vec![0usize; nnz];
    let mut ovals = vec![T::ZERO; nnz];
    for j in 0..n {
        for p in ptr[j]..ptr[j + 1] {
            let i = idx[p];
            oidx[fill[i]] = j;
            ovals[fill[i]] = vals[p];
            fill[i] += 1;
        }
    }
    (optr, oidx, ovals)
}

impl<T: Scalar> Fronts for Lu<'_, T> {
    type Up = Contribution<T>;
    /// the front's factors and its number of delayed pivots received
    type Out = (Front<T>, usize);

    fn front(&self, s: usize, kids: Vec<Contribution<T>>, w: &mut Work, par: bool) -> Result<(Self::Out, Option<Contribution<T>>), Error> {
        let sym = self.sym;
        let (f, l) = (sym.sn_start[s], sym.sn_start[s + 1]);
        let below = &sym.sn_rows[s];
        // delayed rows/columns of the children (in decreasing supernode order)
        let mut rows: Vec<usize> = vec![];
        let mut cols: Vec<usize> = vec![];
        for c in &kids {
            rows.extend_from_slice(&c.rows[..c.ndel]);
            cols.extend_from_slice(&c.cols[..c.ndel]);
        }
        let ndel = rows.len();
        rows.extend(f..l);
        cols.extend(f..l);
        let kf = rows.len();
        rows.extend_from_slice(below);
        cols.extend_from_slice(below);
        let nf = rows.len();
        let mut front = self.pool.zeros(nf * nf)?;
        // original entries: the lower part of each own column and the
        // strictly upper part of each own row, in elimination positions;
        // then the children's rows/columns translated to local indices
        let locs: Vec<(Vec<usize>, Vec<usize>)> = MAPS.with(|mp| {
            let mut mp = mp.borrow_mut();
            let (rmap, cmap) = &mut *mp;
            // separately: L D L^T uses only the first one
            for map in [&mut *rmap, &mut *cmap] {
                if map.len() < sym.n {
                    map.resize(sym.n, NONE);
                }
            }
            for (k, &r) in rows.iter().enumerate() {
                rmap[r] = k;
            }
            for (k, &c) in cols.iter().enumerate() {
                cmap[c] = k;
            }
            for j in f..l {
                let v = sym.order[j];
                let cj = cmap[j] * nf;
                let scaled = |x: T, r: usize, c: usize| match self.scaling {
                    Some((rs, cs)) => x.scale(rs[r] * cs[c]),
                    None => x,
                };
                for p in self.colptr[v]..self.colptr[v + 1] {
                    let i = sym.pos[self.rowidx[p]];
                    if i >= j {
                        front[cj + rmap[i]] += scaled(self.vals[p], self.rowidx[p], v);
                    }
                }
                let rj = rmap[j];
                for p in self.rowptr[v]..self.rowptr[v + 1] {
                    let c = sym.pos[self.colidx[p]];
                    if c > j {
                        front[cmap[c] * nf + rj] += scaled(self.rvals[p], v, self.colidx[p]);
                    }
                }
            }
            kids.iter()
                .map(|c| (c.rows.iter().map(|&r| rmap[r]).collect(), c.cols.iter().map(|&q| cmap[q]).collect()))
                .collect()
        });
        let ea: usize = kids.iter().map(|c| c.rows.len() * c.rows.len()).sum();
        let row_runs: Vec<_> = locs.iter().map(|(lr, _)| runs(lr)).collect();
        // SAFETY: writes only front columns lo..hi; concurrent calls get
        // disjoint ranges
        let extend_add = |lo: usize, hi: usize, fr: *mut T| unsafe {
            for ((c, (lr, lc)), runs) in kids.iter().zip(&locs).zip(&row_runs) {
                let mc = lr.len();
                for jj in 0..mc {
                    let dc = lc[jj];
                    if dc < lo || dc >= hi {
                        continue;
                    }
                    let dst = fr.add(dc * nf);
                    let src = &c.m[c.at + jj * c.ld..][..mc];
                    for &(from, to, len) in runs {
                        for (i, &v) in src[from..from + len].iter().enumerate() {
                            *dst.add(to + i) += v;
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
        let force = sym.sn_parent[s] == NONE;
        let np = unsafe { lu_partial(front.as_mut_ptr(), nf, kf, &mut rows, &mut cols, force, self.diag_thresh, w, par)? };
        let mut lpan = tree::zeros_huge(nf * np)?;
        for q in 0..np {
            lpan[q * nf..(q + 1) * nf].copy_from_slice(&front[q * nf..(q + 1) * nf]);
        }
        let mut upan = tree::zeros_huge(np * (nf - np))?;
        for c in np..nf {
            upan[(c - np) * np..(c - np + 1) * np].copy_from_slice(&front[c * nf..c * nf + np]);
        }
        if let Some((rs, cs)) = self.scaling {
            // back to factors of the matrix itself: from R A C = L U follows
            // A = (R^-1 L D) (D^-1 U C^-1), D: the row factors of the pivots
            let r: Vec<f64> = rows.iter().map(|&i| rs[sym.order[i]]).collect();
            let rinv: Vec<f64> = r.iter().map(|r| 1.0 / r).collect();
            for (q, col) in lpan.chunks_exact_mut(nf).enumerate() {
                let c = 1.0 / cs[sym.order[cols[q]]];
                let (u, l) = col.split_at_mut(q + 1);
                u.iter_mut().zip(&rinv).for_each(|(u, ri)| *u = u.scale(ri * c));
                l.iter_mut().zip(&rinv[q + 1..]).for_each(|(l, ri)| *l = l.scale(ri * r[q]));
            }
            if np > 0 {
                for (col, &j) in upan.chunks_exact_mut(np).zip(&cols[np..]) {
                    let c = 1.0 / cs[sym.order[j]];
                    col.iter_mut().zip(&rinv).for_each(|(u, ri)| *u = u.scale(ri * c));
                }
            }
        }
        let mut up = None;
        if sym.sn_parent[s] != NONE && nf > np {
            let m = nf - np;
            let (rows, cols, ndel) = (rows[np..].to_vec(), cols[np..].to_vec(), kf - np);
            if nf * nf <= m * m + m * m / 2 {
                // few pivots: pass on the front itself
                let m = std::mem::take(&mut front);
                up = Some(Contribution { rows, cols, ndel, m, at: np * nf + np, ld: nf });
            } else {
                let mut cb = self.pool.zeros(m * m)?;
                for jj in 0..m {
                    let src = (np + jj) * nf + np;
                    cb[jj * m..(jj + 1) * m].copy_from_slice(&front[src..src + m]);
                }
                up = Some(Contribution { rows, cols, ndel, m: cb, at: 0, ld: m });
            }
        }
        self.pool.give(front);
        Ok(((Front { np, nf, rows, cols, l: lpan, u: upan, symmetric: false }, ndel), up))
    }
}

/// Nonzero entries of a factor: column pointers, row indices, values.
pub type Csc<T> = (Vec<usize>, Vec<usize>, Vec<T>);

impl<T: Scalar> LuFactor<T> {
    /// LU with threshold partial pivoting (rows of A) of the matrix given by
    /// its column-compressed and its row-compressed arrays. The pivots are
    /// chosen for the matrix multiplied by the factors in `scaling` (powers of
    /// two), but the result is a factorization of the matrix as given.
    #[allow(clippy::too_many_arguments)]
    pub fn factor(
        sym: Arc<Symbolic>,
        colptr: &[usize],
        rowidx: &[usize],
        vals: &[T],
        rowptr: &[usize],
        colidx: &[usize],
        rvals: &[T],
        diag_thresh: f64,
        scaling: Option<&(Vec<f64>, Vec<f64>)>,
    ) -> Result<LuFactor<T>, Error> {
        let par = tree::par_alloc();
        let lu = Lu { pool: tree::BufPool::new(par), diag_thresh, scaling, sym: &sym, colptr, rowidx, vals, rowptr, colidx, rvals };
        let outs = tree::run(&sym, &lu)?;
        Ok(Self::collect(sym, outs, false))
    }

    /// L D L^T of a symmetric matrix, scaled likewise by the same factors for
    /// rows and columns. `Error::Singular` can also mean that the diagonal has
    /// too few acceptable pivots.
    pub fn factor_symmetric(
        sym: Arc<Symbolic>, colptr: &[usize], rowidx: &[usize], vals: &[T], diag_thresh: f64, scaling: Option<&[f64]>,
    ) -> Result<LuFactor<T>, Error> {
        let pool = tree::BufPool::new(tree::par_alloc());
        let ldlt = Ldlt { pool, diag_thresh, scaling, sym: &sym, colptr, rowidx, vals, delayed: Default::default() };
        let outs = tree::run(&sym, &ldlt)?;
        Ok(Self::collect(sym, outs, true))
    }

    fn collect(sym: Arc<Symbolic>, outs: Vec<(Front<T>, usize)>, symmetric: bool) -> LuFactor<T> {
        let delayed = outs.iter().map(|o| o.1).sum();
        let fronts: Vec<Front<T>> = outs.into_iter().map(|o| o.0).collect();
        let plan = crate::solve::Plan::new(&sym, &fronts);
        LuFactor { sym, fronts, plan, delayed, symmetric }
    }

    /// Entries of L and U, zeros in the dense blocks included.
    pub fn nnz(&self) -> usize {
        self.fronts.iter().map(|f| f.np * f.nf + f.np * (f.nf - f.np)).sum()
    }

    /// The number of every pivot, front by front.
    ///
    /// Pivots are numbered in the order of elimination. If the given order of
    /// the unknowns was to be kept, and all pivots are on the diagonal and were
    /// not exchanged, that order is an equivalent one (elimination follows a
    /// postorder of the tree), and the unknowns keep their numbers.
    fn pivot_numbers(&self) -> Vec<usize> {
        let order = &self.sym.order;
        let pivots = || self.fronts.iter().flat_map(|f| f.rows[..f.np].iter().zip(&f.cols[..f.np]));
        // pivots may also have been exchanged within a front
        let in_order = |f: &Front<T>| f.rows[..f.np].is_sorted();
        let kept = self.delayed == 0 && pivots().all(|(r, c)| r == c) && self.fronts.iter().all(in_order);
        if self.sym.ordering == "natural" && kept {
            return pivots().map(|(&r, _)| order[r]).collect();
        }
        (0..self.sym.n).collect()
    }

    /// `(row_pos, col_pos)`: row i of A is pivot row `row_pos[i]` and column j
    /// is pivot column `col_pos[j]`.
    pub fn permutations(&self) -> (Vec<usize>, Vec<usize>) {
        let order = &self.sym.order;
        let (mut pr, mut pc) = (vec![NONE; self.sym.n], vec![NONE; self.sym.n]);
        let mut number = self.pivot_numbers().into_iter();
        for fr in &self.fronts {
            for (&r, &c) in fr.rows[..fr.np].iter().zip(&fr.cols[..fr.np]) {
                let k = number.next().expect("n pivots");
                pr[order[r]] = k;
                pc[order[c]] = k;
            }
        }
        (pr, pc)
    }

    /// The nonzeros of L (unit diagonal included) and of U in pivot order,
    /// column-compressed with sorted rows: `L U = A` permuted by
    /// `permutations`.
    pub fn factors(&self) -> (Csc<T>, Csc<T>) {
        let n = self.sym.n;
        let (pr, pc) = self.permutations();
        let order = &self.sym.order;
        // triplets (pivot, other index, value): L by columns, U by rows
        let mut l: (Vec<usize>, Vec<usize>, Vec<T>) = Default::default();
        let mut u: (Vec<usize>, Vec<usize>, Vec<T>) = Default::default();
        let push = |t: &mut (Vec<usize>, Vec<usize>, Vec<T>), k: usize, i: usize, v: T| {
            if v != T::ZERO {
                t.0.push(k);
                t.1.push(i);
                t.2.push(v);
            }
        };
        let mut number = self.pivot_numbers().into_iter();
        for fr in &self.fronts {
            let (np, nf) = (fr.np, fr.nf);
            for q in 0..np {
                let k = number.next().expect("n pivots");
                push(&mut l, k, k, T::ONE);
                for i in q + 1..nf {
                    push(&mut l, k, pr[order[fr.rows[i]]], fr.l[q * nf + i]);
                }
                for c in q..nf {
                    let v = if fr.symmetric {
                        if c == q { fr.l[q * nf + q] } else { fr.l[q * nf + c] * fr.l[q * nf + q] }
                    } else if c < np { fr.l[c * nf + q] } else { fr.u[(c - np) * np + q] };
                    push(&mut u, k, pc[order[fr.cols[c]]], v);
                }
            }
        }
        let (rp, ri, rx) = compress(n, &l.1, &l.0, &l.2);
        let (cp, ci, cx) = compress(n, &u.1, &u.0, &u.2);
        // flipping twice sorts the rows of each column
        let (lp, li, lx) = flip(n, &rp, &ri, &rx);
        let (tp, ti, tx) = flip(n, &cp, &ci, &cx);
        ((lp, li, lx), flip(n, &tp, &ti, &tx))
    }
}

/// Group triplets by `major`, keeping their order otherwise.
fn compress<T: Scalar>(n: usize, major: &[usize], minor: &[usize], vals: &[T]) -> Csc<T> {
    let mut ptr = vec![0usize; n + 1];
    for &k in major {
        ptr[k + 1] += 1;
    }
    for k in 0..n {
        ptr[k + 1] += ptr[k];
    }
    let mut fill = ptr[..n].to_vec();
    let (mut idx, mut out) = (vec![0usize; minor.len()], vec![T::ZERO; vals.len()]);
    for ((&k, &i), &v) in major.iter().zip(minor).zip(vals) {
        idx[fill[k]] = i;
        out[fill[k]] = v;
        fill[k] += 1;
    }
    (ptr, idx, out)
}
