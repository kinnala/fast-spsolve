//! Sparse LU factorization `P A Q = L U` without BLAS or LAPACK.
//!
//! The factorization is multifrontal and supernodal, with threshold partial
//! pivoting inside the fronts and delayed pivots, so it also handles
//! saddle-point matrices with zero diagonal blocks. Symmetric matrices are
//! factorized as `L D L^T` with half the work. It is multithreaded, and
//! its results are the same bit for bit for any number of threads.
//!
//! ```
//! use fast_spsolve::{Options, SparseLu, Trans};
//!
//! // [ 4 1 0 ]
//! // [ 1 5 2 ]   column-compressed
//! // [ 0 2 6 ]
//! let colptr = [0, 2, 5, 7];
//! let rowidx = [0, 1, 0, 1, 2, 1, 2];
//! let values = [4.0, 1.0, 1.0, 5.0, 2.0, 2.0, 6.0];
//! let lu = SparseLu::new(3, &colptr, &rowidx, &values, Options::default())?;
//! let x = lu.solve(&[5.0, 8.0, 8.0], Trans::No)?;
//! assert!(x.iter().all(|x| (x - 1.0).abs() < 1e-15));
//! # Ok::<(), fast_spsolve::Error>(())
//! ```

#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::type_complexity)]
// `!(a < b)` is meant to be true for NaN
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod amd;
mod equilibrate;
mod error;
mod kernels;
mod ldlt;
mod lu;
mod matching;
mod metis;
mod mirror;
mod pool;
#[cfg(feature = "python")]
mod python;
mod scalar;
mod solve;
mod symbolic;
mod tree;

pub use error::Error;
pub use lu::Csc;
pub use num_complex::Complex64;
pub use pool::{num_threads, set_num_threads};
pub use scalar::Scalar;
pub use symbolic::Ordering;

use lu::{flip, LuFactor};
use std::sync::Arc;
use mirror::{symmetry, Symmetry};
use symbolic::{Graph, Symbolic};

/// Matrices with fewer unknowns are factorized on the calling thread.
const POOL_MIN_N: usize = 1000;

/// Refine a solution while its componentwise backward error exceeds this, in at
/// most `MAX_REFINE` steps.
const REFINE_TOL: f64 = 1e-13;
const MAX_REFINE: usize = 5;

/// Solves with fewer multiply-adds than this stay on the calling thread.
const POOL_MIN_SOLVE: usize = 1 << 19;

/// Which system to solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trans {
    /// `A x = b`
    No,
    /// `A^T x = b`
    Transpose,
    /// `A^H x = b`
    Conjugate,
}

/// Settings of a factorization.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub ordering: Ordering,
    /// A diagonal entry is the pivot if its magnitude is at least this
    /// fraction of its column's maximum; otherwise the largest candidate is.
    pub diag_pivot_threshold: f64,
    /// Improve every solution by iterative refinement until the residual is at
    /// rounding level (usually no or one step).
    pub refine: bool,
    /// Choose the pivots as if the rows and columns were scaled to entries of
    /// about one. The factors are those of the matrix as given either way.
    pub equilibrate: bool,
    /// Factorize symmetric matrices as L D L^T, which takes about half the
    /// time and memory. Entries a_ij and a_ji may differ by this much relative
    /// to the largest entries of their rows and columns, as they do after
    /// rounding; one of them is used then. `None`: always use LU.
    pub symmetry_tolerance: Option<f64>,
}

impl Default for Options {
    fn default() -> Options {
        Options { ordering: Ordering::Auto, diag_pivot_threshold: lu::THRESHOLD, refine: true, equilibrate: true, symmetry_tolerance: Some(1e-14) }
    }
}

/// The LU factorization of a square sparse matrix.
pub struct SparseLu<T> {
    n: usize,
    opts: Options,
    /// row i of the factorized matrix B is row `row_perm[i]` of A
    row_perm: Option<Arc<Vec<usize>>>,
    /// B, column-compressed (for refinement, and to compare patterns)
    ptr: Arc<Vec<usize>>,
    idx: Arc<Vec<usize>>,
    vals: Vec<T>,
    lu: LuFactor<T>,
}

/// Check that the arrays are a valid n x n column-compressed matrix with
/// strictly increasing row indices. The unsafe kernels rely on this.
fn validate<T>(n: usize, ptr: &[usize], idx: &[usize], vals: &[T]) -> Result<(), Error> {
    let bad = |s: &str| Err(Error::InvalidInput(s.into()));
    if ptr.len() != n + 1 || ptr[0] != 0 {
        return bad("the column pointers must be n + 1 numbers starting from 0");
    }
    if ptr.windows(2).any(|w| w[0] > w[1]) {
        return bad("the column pointers must not decrease");
    }
    if idx.len() != ptr[n] || vals.len() != ptr[n] {
        return bad("the last column pointer must be the number of indices and of values");
    }
    for j in 0..n {
        let col = &idx[ptr[j]..ptr[j + 1]];
        if col.windows(2).any(|w| w[0] >= w[1]) {
            return bad("the row indices of each column must be sorted and unique");
        }
        if col.last().is_some_and(|&i| i >= n) {
            return bad("row index out of range");
        }
    }
    Ok(())
}

impl Options {
    /// The tolerance of symmetry, if L D L^T is to be considered. A threshold of
    /// 1 asks for the largest entry of the column as pivot, which is LU.
    fn tolerance(&self) -> Option<f64> {
        self.symmetry_tolerance.filter(|_| self.diag_pivot_threshold < 1.0)
    }
}

/// The matrix by columns; the pattern is shared by refactorizations.
struct Columns<T> {
    ptr: Arc<Vec<usize>>,
    idx: Arc<Vec<usize>>,
    vals: Vec<T>,
}

impl<T> From<Csc<T>> for Columns<T> {
    fn from((ptr, idx, vals): Csc<T>) -> Self {
        Columns { ptr: Arc::new(ptr), idx: Arc::new(idx), vals }
    }
}

/// The matrix by rows, which L D L^T does not need.
enum Rows<T> {
    /// not computed yet, but compared with the columns; few entries unpaired
    Compared(Symmetry),
    Own(Csc<T>),
}

impl<T: Scalar> SparseLu<T> {
    /// Factorize the n x n matrix with the given column-compressed arrays; the
    /// row indices of each column must be sorted and unique.
    pub fn new(n: usize, colptr: &[usize], rowidx: &[usize], values: &[T], opts: Options) -> Result<Self, Error> {
        validate(n, colptr, rowidx, values)?;
        if !(0.0..=1.0).contains(&opts.diag_pivot_threshold) {
            return Err(Error::InvalidInput("the pivot threshold must be between 0 and 1".into()));
        }
        pool::run(n >= POOL_MIN_N, || {
            let symmetry = symmetry(n, colptr, rowidx, values, opts.tolerance());
            let copy = || (colptr.to_vec(), rowidx.to_vec(), values.to_vec());
            if let Some(unpaired) = &symmetry.unpaired {
                let graph = Graph::from_symmetric(n, colptr, rowidx, unpaired);
                let sym = Arc::new(Symbolic::analyze(graph, opts.ordering));
                return Self::numeric(n, opts, None, sym, copy().into(), Rows::Compared(symmetry));
            }
            let csr = flip(n, colptr, rowidx, values);
            let perm = if opts.ordering == Ordering::Natural {
                None
            } else {
                matching::row_matching(n, colptr, rowidx, values, &csr.0, &csr.1)?.map(Arc::new)
            };
            let (csc, csr) = match &perm {
                Some(p) => permuted(n, p, &csr),
                None => (copy(), csr),
            };
            let graph = Graph::from_both(n, &csc.0, &csc.1, &csr.0, &csr.1);
            let sym = Arc::new(Symbolic::analyze(graph, opts.ordering));
            Self::numeric(n, opts, perm, sym, csc.into(), Rows::Own(csr))
        })
    }

    /// Factorize a matrix with the same sparsity pattern and other values,
    /// reusing the analysis (ordering and structure of the factors).
    pub fn refactorize(&self, colptr: &[usize], rowidx: &[usize], values: &[T]) -> Result<Self, Error> {
        let n = self.n;
        validate(n, colptr, rowidx, values)?;
        pool::run(n >= POOL_MIN_N, || {
            let different = || Err(Error::InvalidInput("the matrix has a different sparsity pattern".into()));
            let Some(p) = &self.row_perm else {
                if *colptr != **self.ptr || *rowidx != **self.idx {
                    return different();
                }
                let symmetry = symmetry(n, colptr, rowidx, values, self.opts.tolerance());
                let rows = match symmetry.unpaired {
                    Some(_) => Rows::Compared(symmetry),
                    None => Rows::Own(flip(n, colptr, rowidx, values)),
                };
                let a = Columns { ptr: self.ptr.clone(), idx: self.idx.clone(), vals: values.to_vec() };
                return Self::numeric(n, self.opts, None, self.lu.sym.clone(), a, rows);
            };
            let (csc, csr) = permuted(n, p, &flip(n, colptr, rowidx, values));
            if csc.0 != *self.ptr || csc.1 != *self.idx {
                return different();
            }
            let a = Columns { ptr: self.ptr.clone(), idx: self.idx.clone(), vals: csc.2 };
            Self::numeric(n, self.opts, self.row_perm.clone(), self.lu.sym.clone(), a, Rows::Own(csr))
        })
    }

    fn numeric(
        n: usize, opts: Options, row_perm: Option<Arc<Vec<usize>>>, sym: Arc<Symbolic>, a: Columns<T>, rows: Rows<T>,
    ) -> Result<Self, Error> {
        let Columns { ptr, idx, vals } = a;
        let symmetric = match &rows {
            Rows::Compared(symmetry) => symmetry.values,
            Rows::Own((rp, ri, rv)) => {
                opts.tolerance().is_some_and(|tol| mirror::is_symmetric(n, &ptr, &idx, &vals, rp, ri, rv, tol))
            }
        };
        if symmetric {
            let scaling = if opts.equilibrate { equilibrate::symmetric_scaling(n, &ptr, &idx, &vals) } else { None };
            let thresh = opts.diag_pivot_threshold;
            match LuFactor::factor_symmetric(sym.clone(), &ptr, &idx, &vals, thresh, scaling.as_deref()) {
                Err(Error::Singular) => {} // or not suited: try LU
                r => return Ok(SparseLu { n, opts, row_perm, ptr, idx, vals, lu: r? }),
            }
        }
        let scaling = if opts.equilibrate { equilibrate::scaling(n, &ptr, &idx, &vals) } else { None };
        let (mirrored, flipped);
        let (rp, ri, rv) = match &rows {
            Rows::Own((rp, ri, rv)) => (&rp[..], &ri[..], &rv[..]),
            Rows::Compared(Symmetry { unpaired: Some(u), .. }) if u.is_empty() => {
                mirrored = mirror::transposed_values(n, &ptr, &idx, &vals);
                (&ptr[..], &idx[..], &mirrored[..])
            }
            Rows::Compared(_) => {
                flipped = flip(n, &ptr, &idx, &vals);
                (&flipped.0[..], &flipped.1[..], &flipped.2[..])
            }
        };
        let factor = |thresh: f64| {
            LuFactor::factor(sym.clone(), &ptr, &idx, &vals, rp, ri, rv, thresh, scaling.as_ref())
        };
        let lu = match factor(opts.diag_pivot_threshold) {
            // small pivots accepted for the sake of sparsity may have let a
            // later one underflow: take the largest before giving up
            Err(Error::Singular) if opts.diag_pivot_threshold < 1.0 => factor(1.0)?,
            r => r?,
        };
        Ok(SparseLu { n, opts, row_perm, ptr, idx, vals, lu })
    }

    /// The number of rows (and columns) of the matrix.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Solve one system.
    pub fn solve(&self, b: &[T], trans: Trans) -> Result<Vec<T>, Error> {
        if b.len() != self.n {
            return Err(Error::InvalidInput("the right-hand side has the wrong length".into()));
        }
        self.solve_many(b, 1, trans)
    }

    /// Solve `nrhs` systems; `b` and the result are n x nrhs, column by column.
    pub fn solve_many(&self, b: &[T], nrhs: usize, trans: Trans) -> Result<Vec<T>, Error> {
        Ok(self.solve_checked(b, nrhs, trans)?.0)
    }

    /// Like `solve_many`, and returns also the largest componentwise backward
    /// error, max_i |b - A x|_i / (|A| |x| + |b|)_i, of the solutions. It is
    /// large if the matrix is singular up to rounding errors, infinite if a
    /// solution overflows, and zero if refinement is switched off, as nothing is
    /// computed then.
    pub fn solve_checked(&self, b: &[T], nrhs: usize, trans: Trans) -> Result<(Vec<T>, f64), Error> {
        if self.n.checked_mul(nrhs) != Some(b.len()) {
            return Err(Error::InvalidInput("the right-hand sides have the wrong size".into()));
        }
        if b.is_empty() {
            return Ok((vec![], 0.0));
        }
        let n = self.n;
        let nb = solve::MAX_BLOCK;
        let mut x = vec![T::ZERO; b.len()];
        let solve = |(x, b): (&mut [T], &[T])| self.solve_columns(b, x, trans);
        let error = pool::run(self.lu.nnz().saturating_mul(nrhs) > POOL_MIN_SOLVE, || {
            #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
            if pool::threads() > 1 {
                use rayon::prelude::*;
                return x.par_chunks_mut(n * nb).zip(b.par_chunks(n * nb)).map(solve).reduce(|| 0.0, f64::max);
            }
            x.chunks_mut(n * nb).zip(b.chunks(n * nb)).map(solve).fold(0.0, f64::max)
        });
        Ok((x, error))
    }

    /// Solve for all columns of `b` (n x k, column by column) as one block, and
    /// return the largest backward error.
    fn solve_columns(&self, b: &[T], x: &mut [T], trans: Trans) -> f64 {
        let n = self.n;
        let k = b.len() / n;
        let conj = |v: T| if trans == Trans::Conjugate { v.conj() } else { v };
        // B = P A, so A x = b is B x = P b, and A^T x = b is B^T (P x) = b;
        // A^H x = b is A^T conj(x) = conj(b)
        let perm = self.row_perm.as_deref();
        let old = |i: usize| perm.map_or(i, |p| p[i]);
        let mut c = vec![T::ZERO; b.len()];
        for (j, col) in b.chunks_exact(n).enumerate() {
            for i in 0..n {
                c[i * k + j] = if trans == Trans::No { col[old(i)] } else { conj(col[i]) };
            }
        }
        let (y, error) = self.refined(&c, k, trans != Trans::No);
        for (j, col) in x.chunks_exact_mut(n).enumerate() {
            for i in 0..n {
                let v = y[i * k + j];
                if trans == Trans::No {
                    col[i] = v;
                } else {
                    col[old(i)] = conj(v);
                }
            }
        }
        error
    }

    /// The residuals r = b - B x (or b - B^T x) of k interleaved columns and
    /// their componentwise backward errors max_i |r_i| / (|B| |x| + |b|)_i,
    /// which do not depend on how the rows and columns are scaled.
    fn residual(&self, b: &[T], x: &[T], k: usize, transposed: bool) -> (Vec<T>, Vec<f64>) {
        let a = solve::Matrix { ptr: &self.ptr, idx: &self.idx, vals: &self.vals };
        let (r, size) = solve::residual(b, x, k, a, transposed);
        let mut berr = vec![0.0f64; k];
        for (r, s) in r.chunks_exact(k).zip(size.chunks_exact(k)) {
            for ((e, r), &s) in berr.iter_mut().zip(r).zip(s) {
                // where the size is zero, so is the residual
                if s > 0.0 {
                    *e = e.max(r.mag() / s);
                }
            }
        }
        (r, berr)
    }

    /// Solve with B or B^T for k interleaved columns, with iterative refinement
    /// of the columns that need it. Returns also the largest backward error.
    fn refined(&self, b: &[T], k: usize, transposed: bool) -> (Vec<T>, f64) {
        let mut x = self.lu.solve_block(b, k, transposed);
        if !self.opts.refine {
            return (x, 0.0);
        }
        let (mut r, mut berr) = self.residual(b, &x, k, transposed);
        let mut errors = berr.clone(); // of the columns of x
        // the columns that r, berr belong to
        let mut active: Vec<usize> = (0..k).collect();
        for _ in 0..MAX_REFINE {
            let keep: Vec<usize> = (0..active.len()).filter(|&j| berr[j] > REFINE_TOL).collect();
            if keep.is_empty() {
                break;
            }
            r = columns(&r, active.len(), &keep);
            berr = keep.iter().map(|&j| berr[j]).collect();
            active = keep.iter().map(|&j| active[j]).collect();
            let ka = active.len();
            let mut x2 = self.lu.solve_block(&r, ka, transposed);
            for (d, x) in x2.chunks_exact_mut(ka).zip(x.chunks_exact(k)) {
                for (d, &j) in d.iter_mut().zip(&active) {
                    *d += x[j];
                }
            }
            let (r2, mut berr2) = self.residual(&columns(b, k, &active), &x2, ka, transposed);
            for (j, &col) in active.iter().enumerate() {
                // keep only improvements (a nearly singular matrix may diverge)
                let better = berr2[j] < berr[j] && (0..self.n).all(|i| x2[i * ka + j].is_finite());
                if better {
                    for i in 0..self.n {
                        x[i * k + col] = x2[i * ka + j];
                    }
                    errors[col] = berr2[j];
                }
                if !better || berr2[j] > 0.5 * berr[j] {
                    berr2[j] = 0.0; // no use in another step
                }
            }
            (r, berr) = (r2, berr2);
        }
        for (j, e) in errors.iter_mut().enumerate() {
            let finite = |v: &[T]| v[j..].iter().step_by(k).all(|v| v.is_finite());
            if !finite(&x) && finite(b) {
                *e = f64::INFINITY;
            }
        }
        (x, errors.into_iter().fold(0.0, f64::max))
    }

    /// `(row_pos, col_pos)`: entry (i, j) of A is entry
    /// (`row_pos[i]`, `col_pos[j]`) of L U.
    pub fn permutations(&self) -> (Vec<usize>, Vec<usize>) {
        let (pr, pc) = self.lu.permutations();
        match &self.row_perm {
            None => (pr, pc),
            Some(p) => {
                let mut out = vec![0; self.n];
                for (new, &old) in p.iter().enumerate() {
                    out[old] = pr[new];
                }
                (out, pc)
            }
        }
    }

    /// The nonzeros of L (with its unit diagonal) and of U, column-compressed.
    pub fn factors(&self) -> (Csc<T>, Csc<T>) {
        self.lu.factors()
    }

    /// Whether the matrix was factorized as L D L^T. The factors are available
    /// as L and U = D L^T all the same.
    pub fn is_symmetric(&self) -> bool {
        self.lu.symmetric
    }

    /// Entries of L and U (the zeros inside dense blocks included).
    pub fn nnz(&self) -> usize {
        self.lu.nnz()
    }

    /// Pivots that had to be passed on to a parent front for stability.
    pub fn delayed_pivots(&self) -> usize {
        self.lu.delayed
    }

    /// Name of the fill-reducing ordering that was used.
    pub fn ordering(&self) -> &'static str {
        self.lu.sym.ordering
    }

    /// Whether the rows were permuted first to get a nonzero diagonal.
    pub fn row_matched(&self) -> bool {
        self.row_perm.is_some()
    }
}

/// The columns `cols` of a block of k interleaved columns.
fn columns<T: Scalar>(b: &[T], k: usize, cols: &[usize]) -> Vec<T> {
    if cols.len() == k {
        return b.to_vec();
    }
    b.chunks_exact(k).flat_map(|row| cols.iter().map(move |&j| row[j])).collect()
}

/// The rows `p` of the row-compressed matrix `a`: (column-, row-compressed).
fn permuted<T: Scalar>(n: usize, p: &[usize], a: &Csc<T>) -> (Csc<T>, Csc<T>) {
    let (aptr, aidx, avals) = a;
    let mut ptr = Vec::with_capacity(n + 1);
    let mut idx = Vec::with_capacity(aidx.len());
    let mut vals = Vec::with_capacity(aidx.len());
    ptr.push(0);
    for &r in p {
        idx.extend_from_slice(&aidx[aptr[r]..aptr[r + 1]]);
        vals.extend_from_slice(&avals[aptr[r]..aptr[r + 1]]);
        ptr.push(idx.len());
    }
    (flip(n, &ptr, &idx, &vals), (ptr, idx, vals))
}
