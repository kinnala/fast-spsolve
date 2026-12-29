"""Small versions of the finite element problems in benchmarks/solvers.py.

They need scikit-fem, and are skipped without it.
"""

import functools
import importlib.util
import pathlib
import warnings

import numpy as np
import pytest
import scipy.sparse as sp

import fast_spsolve

pytest.importorskip("skfem")
SCRIPT = pathlib.Path(__file__).parent.parent / "benchmarks" / "solvers.py"
if not SCRIPT.exists():
    pytest.skip("the benchmarks are not here", allow_module_level=True)
spec = importlib.util.spec_from_file_location("solvers", SCRIPT)
solvers = importlib.util.module_from_spec(spec)
spec.loader.exec_module(solvers)

# scale and method; None: whatever is chosen
PROBLEMS = {
    "poisson_2d": (0.25, "LDLT"),
    "poisson_2d_p4": (0.25, "LDLT"),
    "elasticity_2d_p3": (0.25, "LDLT"),
    "plate_2d": (0.25, "LDLT"),
    "stokes_2d": (0.3, "LDLT"),
    "helmholtz_2d": (0.25, "LDLT"),
    "convection_2d": (0.25, "LU"),
    "poisson_3d": (0.5, "LDLT"),
    "poisson_3d_q2": (0.5, "LDLT"),
    "elasticity_3d": (0.6, "LDLT"),
    "elasticity_3d_p2": (0.6, "LDLT"),
    "navier_stokes_3d": (0.6, "LU"),
}


@functools.lru_cache(maxsize=None)
def matrix(name, scale=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # those of scikit-fem
        A = sp.csc_array(solvers.PROBLEMS[name][1](scale or PROBLEMS[name][0]))
    A.sort_indices()
    return A


def backward_error(A, x, b):
    size = abs(A) @ abs(x) + abs(b)
    return (abs(A @ x - b)[size > 0] / size[size > 0]).max()


@pytest.mark.parametrize("permc_spec", [None, "AMD", "METIS"])
@pytest.mark.parametrize("name", PROBLEMS)
def test_finite_elements(name, permc_spec):
    A = matrix(name)
    n = A.shape[0]
    b = np.random.default_rng(0).standard_normal((n, 3))
    fills = []
    for options in ({}, dict(SymmetricMode=False)):
        lu = fast_spsolve.splu(A, permc_spec=permc_spec, options=options)
        assert lu.info["method"] == ("LU" if options else PROBLEMS[name][1])
        assert backward_error(A, lu.solve(b), b) < 1e-12
        assert backward_error(A.T, lu.solve(b, "T"), b) < 1e-12
        # without refinement: the factors themselves are accurate
        plain = fast_spsolve.splu(A, permc_spec=permc_spec, options=dict(IterRefine="NOREFINE", **options))
        assert backward_error(A, plain.solve(b), b) < 1e-9
        fills.append(lu.nnz)
    # postponed pivots cause little additional fill
    assert max(fills) < 1.1 * min(fills)


@pytest.mark.parametrize("name", ["elasticity_3d", "elasticity_2d_p3", "stokes_2d", "navier_stokes_3d"])
def test_new_values(name):
    """Other values, as in Newton's method or time stepping."""
    A = matrix(name)
    lu = fast_spsolve.splu(A)
    B = A.copy()
    B.data = B.data * np.random.default_rng(1).uniform(0.95, 1.05, B.nnz)
    b = np.ones(A.shape[0])
    for M in (B, A, 1e-5 * A):
        lu = lu.refactorize(M)
        assert backward_error(M, lu.solve(b), b) < 1e-12
    assert lu.info["method"] == PROBLEMS[name][1]


def test_fill():
    """The orderings stay as good as they are, and the right one is chosen."""
    for name, scale, ordering, limit in [
        ("poisson_2d", 0.5, "amd", 85),
        ("elasticity_2d_p3", 0.5, "amd", 135),
        ("poisson_3d", 0.8, "metis", 560),
        ("elasticity_3d", 0.8, "metis", 750),
    ]:
        A = matrix(name, scale).copy()
        A.eliminate_zeros()  # scikit-fem keeps them since version 13
        lu = fast_spsolve.splu(A)
        assert lu.info["ordering"] == ordering
        assert lu.nnz < limit * lu.shape[0]
