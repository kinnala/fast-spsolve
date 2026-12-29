# fast-spsolve

An experimental sparse LU solver for Python and Rust. Its goals:

* **Replace** `spsolve`, `splu` and `factorized` of `scipy.sparse.linalg`
* **Be faster** than SciPy
* **Compile to WebAssembly**

```diff
-from scipy.sparse.linalg import spsolve, splu, factorized
+from fast_spsolve import spsolve, splu, factorized
```

The factorization is multifrontal and supernodal, with threshold pivoting and
delayed pivots, so it also handles saddle-point systems with zero diagonal
blocks.
Symmetric matrices are detected and factorized as LDLᵀ.
The solver is multithreaded.

## Installation

From a checkout, with a [Rust toolchain](https://rustup.rs) (1.89 or later):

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

We try to follow SciPy. These things differ:

* `permc_spec` accepts `'AMD'` and `'METIS'` (nested dissection).
* `diag_pivot_thresh` defaults to 0.01.
  Solutions are corrected by iterative refinement (switched off
  by `options=dict(IterRefine='NOREFINE')`).
* Pivots are chosen as if the rows and columns were scaled to entries of about
  one (`options=dict(Equil=False)` switches this off) while `L` and `U` are still
  factors of the matrix as given.
* Matrices that are detected symmetric are factorized as LDLᵀ.
  `L` and `U` = `D @ L.T` are
  available all the same. `options=dict(SymmetricMode=False)` or
  `diag_pivot_thresh=1` selects LU, and `info["method"]` tells which one was
  used.
* If the matrix is singular up to rounding errors, so that the solution is
  inaccurate even after refinement, `scipy.linalg.LinAlgWarning` is issued.
* `relax`, `panel_size`, `use_umfpack` are ignored.
* All arithmetic is in double precision. For `float32` and `complex64`, only
  the results are cast, they save no memory.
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

`f64` and `Complex64` are supported. Cargo features: `parallel` (rayon) is
on by default, `python` builds the extension module.

## Performance

Here are the results of
`python benchmarks/solvers.py --solvers fast-auto cholmod scipy`
on M2 Macbook Pro:

| Problem | Unknowns | Nonzeros | fast-auto | cholmod | scipy |
|---|--:|--:|--:|--:|--:|
| Poisson 2D, P1 triangles | 159,201 | 794,409 | **0.088** | 0.117 | 0.533 |
| Poisson 3D, P2 tetrahedra | 35,937 | 917,491 | **0.262** | 0.405 | 13.756 |
| Linear elasticity 3D, Q1 hexahedra | 24,336 | 1,737,274 | **0.185** | 0.278 | 3.013 |
| Poisson 2D, P4 triangles | 128,881 | 3,001,145 | 0.176 | **0.159** | 2.230 |
| Linear elasticity 2D, P3 triangles | 116,160 | 3,916,742 | 0.185 | **0.167** | 2.010 |
| Poisson 3D, Q2 hexahedra | 29,791 | 1,685,159 | **0.219** | 0.466 | 17.155 |
| Linear elasticity 3D, P2 tetrahedra | 24,336 | 1,799,703 | **0.225** | 0.416 | 3.673 |
| Kirchhoff plate 2D, Morley triangles | 89,401 | 1,017,478 | **0.073** | 0.093 | 2.448 |
| Stokes 2D, Taylor-Hood P2-P1 | 57,122 | 1,051,134 | **0.066** | - | 2.156 |
| Navier-Stokes 3D (Oseen, Re = 100), Taylor-Hood P2-P1 | 21,907 | 817,845 | **0.312** | - | 8.238 |
| Convection-diffusion 2D (SUPG), P1, locally refined mesh | 187,677 | 1,306,613 | **0.141** | - | 0.631 |
| Helmholtz 2D, P2 triangles, absorbing boundary (complex) | 90,601 | 1,037,401 | **0.128** | - | 1.777 |
| Circuit: resistor network with controlled sources | 62,500 | 242,938 | **0.049** | - | 0.190 |
| Markov chain on a directed neighbour graph | 60,000 | 300,000 | **0.060** | - | 0.063 |

## How it works

1. The matrix is compared with its transpose in one pass, without forming it
   (`mirror.rs`). This tells whether the pattern is symmetric, and whether the
   values are, up to rounding errors.
2. If diagonal entries are missing and the pattern is far from symmetric, the
   rows are permuted to put large entries on the diagonal (`matching.rs`).
3. The pattern of A + Aᵀ is ordered by approximate minimum degree (`amd.rs`).
   If the factorization would be expensive compared to the time that nested
   dissection takes, that is tried too (`metis/`), and the ordering with less
   predicted work is kept. Then the tree of supernodes is built
   (`symbolic.rs`).
4. Factors for scaling the rows and columns are computed (`equilibrate.rs`).
   They only affect the choice of pivots.
5. The fronts are factorized along the tree, in parallel (`tree.rs`, `lu.rs`).
   If the matrix is symmetric, only lower triangles are computed, with pivots
   from the diagonal. Those that are too small are passed on to the parent
   front, and the last ones are eliminated by LU. If there are too many of them,
   the whole matrix is factorized by LU (`ldlt.rs`). The matrix products are
   packed and written for AVX-512, AVX2, NEON or portable code (`kernels.rs`).
6. Solves handle blocks of right-hand sides, with independent subtrees in
   parallel (`solve.rs`), followed by iterative refinement (`lib.rs`).

## Development

```
cargo test --release
pip install maturin pytest scikit-fem && maturin develop --release && pytest
```

`tests/test_fem.py` is skipped without scikit-fem. `tests/test_random.py` tries
2000 random matrices; set `FAST_SPSOLVE_RANDOM_TESTS` for more, for example after
changes to the factorization.

Workflow `tests.yml` runs the Python tests on Linux, macOS, Windows and in Pyodide, and
the Rust tests on Linux, for every push to `main`. `wheels.yml`
builds wheels when started by hand or for a tag `v*`, and publishes nothing.

## License

fast-spsolve is distributed under the [BSD 3-Clause License](LICENSE), except for
the files in `src/metis/`, which are under the
[Apache License 2.0](LICENSES/Apache-2.0.txt).

It contains code from other projects:

| Project | Used for | License |
|---|---|---|
| [METIS](https://github.com/KarypisLab/METIS) (George Karypis; Regents of the University of Minnesota) | nested dissection ordering; `src/metis/` is a translation of a part of it to Rust, with changes | [Apache-2.0](LICENSES/METIS-LICENSE.txt) |
| [SuiteSparse AMD](https://github.com/DrTimothyAldenDavis/SuiteSparse) (T. A. Davis, P. R. Amestoy, I. S. Duff) | minimum degree ordering; `src/amd.rs` is a port | [BSD-3-Clause](LICENSES/SuiteSparse-AMD-BSD-3-Clause.txt) |
| [faer](https://codeberg.org/sarah-quinones/faer) (sarah quiñones el kazdadi) | its Rust version of AMD, from which `src/amd.rs` was ported | [MIT](LICENSES/faer-MIT.txt) |
| Rust crates, among them [rayon](https://github.com/rayon-rs/rayon), [PyO3](https://github.com/PyO3/pyo3), [rust-numpy](https://github.com/PyO3/rust-numpy) and [num-complex](https://github.com/rust-num/num-complex) | threads, Python bindings, complex numbers | MIT, Apache-2.0 or BSD-2-Clause, [listed here](LICENSES/rust-crates.txt) |

NumPy and SciPy (BSD-3-Clause) are required but not included.
