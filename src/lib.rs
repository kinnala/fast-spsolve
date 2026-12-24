//! Sparse LU factorization `P A Q = L U` without BLAS or LAPACK.
//!
//! The factorization is multifrontal and supernodal, with threshold partial
//! pivoting inside the fronts and delayed pivots, so it also handles
//! saddle-point matrices with zero diagonal blocks. It is multithreaded, and
//! its results are the same bit for bit for any number of threads.
//!
//! ```
//! use frontlu::{Options, SparseLu, Trans};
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
//! # Ok::<(), frontlu::Error>(())
//! ```

#![allow(clippy::too_many_arguments, clippy::needless_range_loop, clippy::type_complexity)]
// `!(a < b)` is meant to be true for NaN
#![allow(clippy::neg_cmp_op_on_partial_ord)]

mod amd;
mod error;
mod kernels;
mod lu;
mod matching;
mod pool;
#[cfg(feature = "python")]
mod python;
mod scalar;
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
use symbolic::Symbolic;

/// Matrices with fewer unknowns are factorized on the calling thread.
const POOL_MIN_N: usize = 1000;

/// Refine a solution while its componentwise backward error exceeds this, in at
/// most `MAX_REFINE` steps.
const REFINE_TOL: f64 = 1e-13;
const MAX_REFINE: usize = 5;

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
}

impl Default for Options {
    fn default() -> Options {
        Options { ordering: Ordering::Auto, diag_pivot_threshold: lu::THRESHOLD, refine: true }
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

impl<T: Scalar> SparseLu<T> {
    /// Factorize the n x n matrix with the given column-compressed arrays; the
    /// row indices of each column must be sorted and unique.
    pub fn new(n: usize, colptr: &[usize], rowidx: &[usize], values: &[T], opts: Options) -> Result<Self, Error> {
        validate(n, colptr, rowidx, values)?;
        if !(0.0..=1.0).contains(&opts.diag_pivot_threshold) {
            return Err(Error::InvalidInput("the pivot threshold must be between 0 and 1".into()));
        }
        pool::run(n >= POOL_MIN_N, || {
            let csr = flip(n, colptr, rowidx, values);
            let perm = if opts.ordering == Ordering::Natural {
                None
            } else {
                matching::row_matching(n, colptr, rowidx, values, &csr.0, &csr.1)?.map(Arc::new)
            };
            let (csc, csr) = match &perm {
                Some(p) => permuted(n, p, &csr),
                None => ((colptr.to_vec(), rowidx.to_vec(), values.to_vec()), csr),
            };
            let sym = Arc::new(Symbolic::analyze(n, &csc.0, &csc.1, opts.ordering));
            Self::numeric(n, opts, perm, sym, Arc::new(csc.0), Arc::new(csc.1), csc.2, &csr)
        })
    }

    /// Factorize a matrix with the same sparsity pattern and other values,
    /// reusing the analysis (ordering and structure of the factors).
    pub fn refactorize(&self, colptr: &[usize], rowidx: &[usize], values: &[T]) -> Result<Self, Error> {
        let n = self.n;
        validate(n, colptr, rowidx, values)?;
        pool::run(n >= POOL_MIN_N, || {
            let csr = flip(n, colptr, rowidx, values);
            let (csc, csr) = match &self.row_perm {
                Some(p) => permuted(n, p, &csr),
                None => ((colptr.to_vec(), rowidx.to_vec(), values.to_vec()), csr),
            };
            if csc.0 != *self.ptr || csc.1 != *self.idx {
                return Err(Error::InvalidInput("the matrix has a different sparsity pattern".into()));
            }
            let (ptr, idx) = (self.ptr.clone(), self.idx.clone());
            Self::numeric(n, self.opts, self.row_perm.clone(), self.lu.sym.clone(), ptr, idx, csc.2, &csr)
        })
    }

    fn numeric(
        n: usize, opts: Options, row_perm: Option<Arc<Vec<usize>>>, sym: Arc<Symbolic>,
        ptr: Arc<Vec<usize>>, idx: Arc<Vec<usize>>, vals: Vec<T>, csr: &Csc<T>,
    ) -> Result<Self, Error> {
        let factor = |thresh: f64| LuFactor::factor(sym.clone(), &ptr, &idx, &vals, &csr.0, &csr.1, &csr.2, thresh);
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
        Ok(self.solve_one(b, trans))
    }

    /// Solve `nrhs` systems; `b` and the result are n x nrhs, column by column.
    pub fn solve_many(&self, b: &[T], nrhs: usize, trans: Trans) -> Result<Vec<T>, Error> {
        if self.n.checked_mul(nrhs) != Some(b.len()) {
            return Err(Error::InvalidInput("the right-hand sides have the wrong size".into()));
        }
        if b.is_empty() {
            return Ok(vec![]);
        }
        let mut x = vec![T::ZERO; b.len()];
        let work = nrhs > 1 && self.lu.nnz().saturating_mul(nrhs) > 1 << 18;
        pool::run(work, || {
            #[cfg(all(feature = "parallel", not(target_os = "emscripten")))]
            if work && pool::threads() > 1 {
                use rayon::prelude::*;
                x.par_chunks_mut(self.n).zip(b.par_chunks(self.n)).for_each(|(x, b)| {
                    x.copy_from_slice(&self.solve_one(b, trans));
                });
                return;
            }
            for (x, b) in x.chunks_mut(self.n).zip(b.chunks(self.n)) {
                x.copy_from_slice(&self.solve_one(b, trans));
            }
        });
        Ok(x)
    }

    fn solve_one(&self, b: &[T], trans: Trans) -> Vec<T> {
        let conj = |v: Vec<T>| v.into_iter().map(T::conj).collect::<Vec<T>>();
        match (trans, &self.row_perm) {
            // B = P A, so A x = b is B x = P b
            (Trans::No, None) => self.refined(b, false),
            (Trans::No, Some(p)) => self.refined(&p.iter().map(|&i| b[i]).collect::<Vec<T>>(), false),
            // A^T x = b is B^T (P x) = b
            (Trans::Transpose, None) => self.refined(b, true),
            (Trans::Transpose, Some(p)) => {
                let y = self.refined(b, true);
                let mut x = vec![T::ZERO; self.n];
                for (&i, y) in p.iter().zip(y) {
                    x[i] = y;
                }
                x
            }
            (Trans::Conjugate, _) => conj(self.solve_one(&conj(b.to_vec()), Trans::Transpose)),
        }
    }

    /// The residual r = b - B x (or b - B^T x) and the componentwise backward
    /// error max_i |r_i| / (|B| |x| + |b|)_i, which does not depend on how the
    /// rows and columns are scaled.
    fn residual(&self, b: &[T], x: &[T], transposed: bool) -> (Vec<T>, f64) {
        let mut r = b.to_vec();
        let mut size: Vec<f64> = b.iter().map(|b| b.mag()).collect();
        for j in 0..self.n {
            let range = self.ptr[j]..self.ptr[j + 1];
            let col = self.idx[range.clone()].iter().zip(&self.vals[range]);
            if transposed {
                let (mut s, mut a) = (r[j], size[j]);
                for (&i, &v) in col {
                    s -= v * x[i];
                    a += v.mag() * x[i].mag();
                }
                (r[j], size[j]) = (s, a);
            } else {
                let (xj, aj) = (x[j], x[j].mag());
                for (&i, &v) in col {
                    r[i] -= v * xj;
                    size[i] += v.mag() * aj;
                }
            }
        }
        // where the size is zero, so is the residual
        let berr = r.iter().zip(&size).filter(|(_, &s)| s > 0.0).fold(0.0f64, |m, (r, &s)| m.max(r.mag() / s));
        (r, berr)
    }

    /// Solve with B or B^T, with iterative refinement.
    fn refined(&self, b: &[T], transposed: bool) -> Vec<T> {
        let solve = |b: &[T]| if transposed { self.lu.solve_transposed(b) } else { self.lu.solve(b) };
        let mut x = solve(b);
        if !self.opts.refine {
            return x;
        }
        let (mut r, mut berr) = self.residual(b, &x, transposed);
        for _ in 0..MAX_REFINE {
            if !(berr > REFINE_TOL) {
                break;
            }
            let x2: Vec<T> = x.iter().zip(solve(&r)).map(|(&x, d)| x + d).collect();
            let (r2, berr2) = self.residual(b, &x2, transposed);
            // keep only improvements (a nearly singular matrix may diverge)
            if !(berr2 < berr) || x2.iter().any(|v| !v.is_finite()) {
                break;
            }
            let stagnates = berr2 > 0.5 * berr;
            (x, r, berr) = (x2, r2, berr2);
            if stagnates {
                break;
            }
        }
        x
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

    /// Entries stored for L and U (the zeros inside dense blocks included).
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
