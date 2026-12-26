# fast-spsolve

A sparse LU solver for Python and Rust. Its goals:

* **Replace** `spsolve`, `splu` and `factorized` of `scipy.sparse.linalg`:
  same arguments, same results.
* **Be faster** than SciPy: 2 to 14 times on the [2D and 3D problems
  below](#performance).
* **Compile to WebAssembly**: it needs no BLAS, LAPACK or Fortran, and runs in
  the browser with [Pyodide](https://pyodide.org).

```diff
-from scipy.sparse.linalg import spsolve, splu, factorized
+from fast_spsolve import spsolve, splu, factorized
```

The factorization is multifrontal and supernodal, with threshold pivoting and
delayed pivots, so it also handles saddle-point systems with zero diagonal
blocks. Symmetric matrices are detected and factorized as LDLᵀ, with about half
the arithmetic and memory. The solver is multithreaded, and the results are
bitwise identical for any number of threads. It was extracted from
[skfemx](https://github.com/kinnala/skfemx).

## Installation

From a checkout, with a [Rust toolchain](https://rustup.rs) (1.89 or later) and
a C compiler (for METIS):

```
pip install .
```

Python 3.10 or later, NumPy and SciPy are required.

## Python

```python
import numpy as np
from scipy.sparse import csc_array
from fast_spsolve import splu, spsolve

A = csc_array([[4., 1., 0.], [1., 5., 2.], [0., 2., 6.]])
b = np.array([5., 8., 8.])

x = spsolve(A, b)

lu = splu(A)
x = lu.solve(b)              # also (n, k) arrays, and trans='T' or 'H'
lu.L, lu.U, lu.perm_r, lu.perm_c

lu2 = lu.refactorize(2 * A)  # other values, same pattern: reuses the analysis
lu.info                      # LU or LDLᵀ, ordering, delayed pivots, row matching
```

`fast_spsolve.set_num_threads(n)` or the environment variable `RAYON_NUM_THREADS`
limits the number of threads.

### Differences from SciPy

Arguments, types, warnings and exceptions follow SciPy. These things differ:

* `permc_spec` also accepts `'AMD'`, `'ND'` and `'METIS'`. The default, and
  SciPy's `'COLAMD'` and `'MMD_ATA'`, choose the ordering with the least
  predicted work.
* `diag_pivot_thresh` defaults to 0.01, which favours sparse factors over the
  largest pivots. Solutions are corrected by iterative refinement (switched off
  by `options=dict(IterRefine='NOREFINE')`), but the product `L @ U` can be a few
  digits less accurate than SuperLU's. This shows mostly in single precision.
* Pivots are chosen as if the rows and columns were scaled to entries of about
  one (`options=dict(Equil=False)` switches this off). `L` and `U` are still
  factors of the matrix as given.
* Matrices that are symmetric up to rounding errors are factorized as LDLᵀ, also
  complex symmetric ones (not Hermitian ones). `L` and `U` = `D @ L.T` are
  available all the same. `options=dict(SymmetricMode=False)` or
  `diag_pivot_thresh=1` selects LU, and `info["method"]` tells which one was
  used.
* `relax`, `panel_size`, `use_umfpack` and options that tune SuperLU are
  accepted and ignored.
* All arithmetic is in double precision. For `float32` and `complex64`, only
  the results are rounded, so they save no memory.
* `splu` returns a `SparseLU` object, not a `SuperLU` instance.
* `spilu` and `spsolve_triangular` are not included.

## WebAssembly

`scripts/build_wasm.sh` builds a wheel for Pyodide in `dist-wasm/`, and
`scripts/test_wasm.mjs` runs the Python tests in Pyodide under Node.js. This
version is single-threaded.

## Rust

```rust
use fast_spsolve::{Options, SparseLu, Trans};

// column-compressed: [[4, 1, 0], [1, 5, 2], [0, 2, 6]]
let colptr = [0, 2, 5, 7];
let rowidx = [0, 1, 0, 1, 2, 1, 2];
let values = [4.0, 1.0, 1.0, 5.0, 2.0, 2.0, 6.0];
let lu = SparseLu::new(3, &colptr, &rowidx, &values, Options::default())?;
let x = lu.solve(&[5.0, 8.0, 8.0], Trans::No)?;
```

`f64` and `Complex64` are supported. Cargo features: `parallel` (rayon) and
`metis` are on by default, `python` builds the extension module.

## Performance

`python benchmarks/compare.py`: seconds for `splu` and SciPy 1.18's `splu`, on
2 cores of an x86-64 virtual machine, and in Pyodide 314 under Node.js on the
same machine (WebAssembly, one thread).

| Convection-diffusion matrix | n | native | SciPy | wasm | SciPy, wasm |
|---|---|---|---|---|---|
| 2D | 90 000 | **0.21** | 0.60 | **0.44** | 1.07 |
| 3D | 15 625 | **0.10** | 1.49 | **0.37** | 3.97 |
| 2D, complex | 40 000 | **0.12** | 0.26 | **0.26** | 0.89 |
| 2D, rows shuffled | 40 000 | **0.11** | 0.29 | **0.20** | 0.48 |

`benchmarks/solvers.py` compares with rslab and PARDISO on ten problems, eight of
them from finite elements, and prints a Markdown table. All solvers compute an
LU factorization there; `--solvers fast-spsolve fast-auto rslab rslab-auto` adds
the methods that fast-spsolve and rslab choose by themselves.

Several right-hand sides are solved in blocks of up to 16, which is much faster
than one by one: 16 of them take about 3 times as long as one, for the 3D
finite element matrix with 50 000 unknowns that was used in development. Every
solution is checked, and refined if necessary, which can double the time;
`options=dict(IterRefine='NOREFINE')` skips this.

The gain comes from dense blocks in the factors. For matrices whose factors stay
very sparse, such as tridiagonal ones, SuperLU can be faster.

## How it works

1. If diagonal entries are missing and the pattern is far from symmetric, the
   rows are permuted to put large entries on the diagonal (`matching.rs`).
2. The pattern of A + Aᵀ is ordered by approximate minimum degree or nested
   dissection (`amd.rs`, `symbolic.rs`), and the tree of supernodes is built.
3. Factors for scaling the rows and columns are computed (`equilibrate.rs`).
   They only affect the choice of pivots.
4. The fronts are factorized along the tree, in parallel (`tree.rs`, `lu.rs`).
   If the matrix is symmetric, only lower triangles are computed, with pivots
   from the diagonal. Those that are too small are passed on to the parent
   front, and the last ones are eliminated by LU. If there are too many of them,
   the whole matrix is factorized by LU (`ldlt.rs`). The matrix products are
   packed and written for AVX-512, AVX2, NEON or portable code (`kernels.rs`).
5. Solves handle blocks of right-hand sides, with independent subtrees in
   parallel (`solve.rs`), followed by iterative refinement (`lib.rs`).

## Development

```
cargo test --release
pip install maturin pytest && maturin develop --release && pytest
```

`tests.yml` runs the Python tests on Linux, macOS, Windows and in Pyodide, and
the Rust tests on Linux, for every push to `main`. `wheels.yml`
builds wheels when started by hand or for a tag `v*`, and publishes nothing.

## License

fast-spsolve is distributed under the [BSD 3-Clause License](LICENSE).

It contains code from other projects, under their own licenses:

| Project | Used for | License |
|---|---|---|
| [SuiteSparse AMD](https://github.com/DrTimothyAldenDavis/SuiteSparse) (T. A. Davis, P. R. Amestoy, I. S. Duff) | minimum degree ordering; `src/amd.rs` is a port | [BSD-3-Clause](LICENSES/SuiteSparse-AMD-BSD-3-Clause.txt) |
| [faer](https://codeberg.org/sarah-quinones/faer) (sarah quiñones el kazdadi) | its Rust version of AMD, from which `src/amd.rs` was ported | [MIT](LICENSES/faer-MIT.txt) |
| [METIS](https://github.com/KarypisLab/METIS) (Regents of the University of Minnesota) | nested dissection ordering, compiled in | [Apache-2.0](LICENSES/METIS-LICENSE.txt) |
| [GKlib](https://github.com/KarypisLab/GKlib) (Regents of the University of Minnesota) | support library of METIS, compiled in | [Apache-2.0](LICENSES/GKlib-LICENSE.txt) |
| [GNU C Library](https://www.gnu.org/software/libc/) (Free Software Foundation) | sorting routine that GKlib adapted (`gk_mksort.h`), compiled in with METIS | [LGPL-2.1-or-later](LICENSES/LGPL-2.1.txt) |
| Rust crates, among them [rayon](https://github.com/rayon-rs/rayon), [PyO3](https://github.com/PyO3/pyo3), [rust-numpy](https://github.com/PyO3/rust-numpy), [num-complex](https://github.com/rust-num/num-complex) and [metis-sys](https://github.com/LIHPC-Computational-Geometry/metis-rs) | threads, Python bindings, complex numbers, building METIS | MIT, Apache-2.0 or BSD-2-Clause, [listed here](LICENSES/rust-crates.txt) |

The source code of METIS and GKlib is not in this repository, but comes with the
crate metis-sys. To use a modified version, replace that crate and build the
package from source. Without the Cargo feature `metis`, neither of them is
compiled in, and nothing under the LGPL either.

NumPy and SciPy (BSD-3-Clause) are required but not included. The benchmarks can
use rslab, PARDISO (through pypardiso), and CHOLMOD (through scikit-sparse), if
these are installed; no code of theirs is used or distributed here.
