"""fast_spsolve against its namesakes in scipy.sparse.linalg: values, types, errors."""

import inspect
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from numpy.testing import assert_allclose, assert_array_equal

import fast_spsolve

DTYPES = [np.float32, np.float64, np.complex64, np.complex128]
N = 60


def matrix(dtype=np.float64, n=N, seed=0):
    rng = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.08, random_state=seed).toarray()
    A += np.diag(rng.uniform(1, 2, n))
    if np.issubdtype(dtype, np.complexfloating):
        A = A * (1 + 0.5j * np.cos(np.arange(n)))
    return sp.csc_array(A.astype(dtype))


def rhs(shape, dtype=np.float64, seed=1):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(shape)
    if np.issubdtype(dtype, np.complexfloating):
        b = b + 1j * rng.standard_normal(shape)
    return b.astype(dtype)


def tol(dtype):
    return 1e4 * np.finfo(dtype).eps


@pytest.fixture(autouse=True)
def superlu():
    """Compare with SuperLU even if scikit-umfpack is installed."""
    sla.use_solver(useUmfpack=False)


@pytest.mark.parametrize("name", ["spsolve", "splu", "factorized"])
def test_signature(name):
    ours = inspect.signature(getattr(fast_spsolve, name))
    theirs = inspect.signature(getattr(sla, name))
    assert list(ours.parameters) == list(theirs.parameters)
    for key, p in ours.parameters.items():
        # older SciPy versions have options={}
        assert p.default == (theirs.parameters[key].default or None)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("fmt", ["csc", "csr"])
@pytest.mark.parametrize("shape", [(N,), (N, 1), (N, 4), (N, 0)])
def test_spsolve(dtype, fmt, shape):
    A, b = matrix(dtype).asformat(fmt), rhs(shape, dtype)
    before = A.copy(), b.copy()
    x = fast_spsolve.spsolve(A, b)
    if shape != (N, 0):
        ref = sla.spsolve(A, b)
        assert x.shape == ref.shape and x.dtype == ref.dtype
        assert_allclose(x, ref, rtol=0, atol=tol(dtype) * abs(ref).max())
    assert x.shape == ((N,) if shape == (N, 1) else shape)
    assert_array_equal(A.toarray(), before[0].toarray())
    assert_array_equal(b, before[1])


@pytest.mark.parametrize("a", DTYPES + [np.int64])
@pytest.mark.parametrize("b", DTYPES + [np.int64])
def test_spsolve_mixed_types(a, b):
    A = sp.csc_array(np.array([[4, 1, 0], [1, 5, 2], [0, 2, 6]], dtype=a))
    b = np.array([5, 8, 8], dtype=b)
    x, ref = fast_spsolve.spsolve(A, b), sla.spsolve(A, b)
    assert x.dtype == ref.dtype
    assert_allclose(x, 1, atol=1e-6)


@pytest.mark.parametrize("cls", [sp.csc_array, sp.csr_array, sp.csc_matrix, sp.csr_matrix])
@pytest.mark.parametrize("k", [1, 3, 150])
def test_spsolve_sparse_rhs(cls, k):
    A = cls(matrix())
    b = sp.csc_array(sp.random(N, k, density=0.1, random_state=2))
    x = fast_spsolve.spsolve(A, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", sp.SparseEfficiencyWarning)
        ref = sla.spsolve(A, b)
    assert type(x) is type(ref) and x.shape == ref.shape and x.dtype == ref.dtype
    if k > 1:
        x, ref = x.toarray(), ref.toarray()
    assert_allclose(x, ref, atol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("trans", ["N", "T", "H"])
@pytest.mark.parametrize("shape", [(N,), (N, 1), (N, 5)])
def test_splu_solve(dtype, trans, shape):
    A, b = matrix(dtype), rhs(shape, dtype)
    x, ref = fast_spsolve.splu(A).solve(b, trans), sla.splu(A).solve(b, trans)
    assert x.shape == ref.shape and x.dtype == ref.dtype
    assert_allclose(x, ref, rtol=0, atol=tol(dtype) * abs(ref).max())


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("spec", [None, "COLAMD", "MMD_AT_PLUS_A", "MMD_ATA", "NATURAL", "AMD", "ND", "METIS"])
@pytest.mark.parametrize("shuffled", [False, True])
def test_factors(dtype, spec, shuffled):
    """Pr A Pc = L U, with the permutation matrices of SciPy's documentation."""
    A = matrix(dtype)
    if shuffled:
        A = sp.csc_array(A.toarray()[np.random.default_rng(0).permutation(N)])
    lu = fast_spsolve.splu(A, permc_spec=spec)
    one, i = np.ones(N), np.arange(N)
    Pr = sp.csc_array((one, (lu.perm_r, i)))
    Pc = sp.csc_array((one, (i, lu.perm_c)))
    assert_allclose((Pr.T @ (lu.L @ lu.U) @ Pc.T).toarray(), A.toarray(), atol=tol(dtype))
    assert lu.L.dtype == lu.U.dtype == A.dtype and lu.L.format == lu.U.format == "csc"
    assert sp.triu(lu.L, 1).nnz == 0 and sp.tril(lu.U, -1).nnz == 0
    assert_array_equal(lu.L.diagonal(), 1)
    assert lu.shape == (N, N) and lu.nnz >= lu.L.nnz + lu.U.nnz - N


def test_natural_ordering_keeps_the_order():
    A = matrix() + 10 * sp.csc_array(sp.eye(N))
    lu = fast_spsolve.splu(sp.csc_array(A), permc_spec="NATURAL")
    assert_array_equal(lu.perm_c, np.arange(N))
    assert_array_equal(lu.perm_r, np.arange(N))


def test_factorized():
    A, b = matrix(), rhs(N)
    assert_allclose(fast_spsolve.factorized(A)(b), sla.factorized(A)(b), atol=1e-12)


def test_splu_arguments():
    A, b = matrix(), rhs(N)
    ref = sla.spsolve(A, b)
    for kw in [
        dict(diag_pivot_thresh=0), dict(diag_pivot_thresh=1.0), dict(relax=1, panel_size=2),
        dict(options=dict(Equil=False, IterRefine="SINGLE", SymmetricMode=True, DiagPivotThresh=0.5)),
        dict(options=dict(IterRefine="NOREFINE")),
    ]:
        assert_allclose(fast_spsolve.splu(A, **kw).solve(b), ref, atol=1e-10)
    with pytest.raises(ValueError, match="column permutation"):
        fast_spsolve.splu(A, permc_spec="FOO")
    with pytest.raises(ValueError, match="threshold"):
        fast_spsolve.splu(A, diag_pivot_thresh=2)
    with pytest.raises(TypeError, match="Foo"):
        fast_spsolve.splu(A, options=dict(Foo=1))


def test_warnings_for_other_formats():
    A, b = matrix(), rhs(N)
    ref = sla.spsolve(A, b)
    for M in (A.tocoo(), A.toarray(), sp.lil_array(A)):
        with pytest.warns(sp.SparseEfficiencyWarning, match="CSC or CSR"):
            assert_allclose(fast_spsolve.spsolve(M, b), ref, atol=1e-12)
    with pytest.warns(sp.SparseEfficiencyWarning, match="splu converted"):
        fast_spsolve.splu(A.tocsr())
    with pytest.warns(sp.SparseEfficiencyWarning, match="when sparse b"):
        fast_spsolve.spsolve(A, sp.csr_array(np.eye(N)))


def test_singular():
    A = sp.csc_array(np.array([[1.0, 1, 0], [1, 1, 0], [0, 0, 1]]))
    with pytest.raises(RuntimeError, match="Factor is exactly singular"):
        fast_spsolve.splu(A)
    for b in (np.ones(3), np.ones((3, 2))):
        with pytest.warns(sla.MatrixRankWarning, match="Matrix is exactly singular"):
            x = fast_spsolve.spsolve(A, b)
        assert x.shape == b.shape and np.isnan(x).all()
    with pytest.raises(RuntimeError):
        fast_spsolve.spsolve(A, sp.csc_array(np.eye(3)))
    # an empty column and unsymmetric pattern: found by the row matching
    with pytest.raises(RuntimeError):
        fast_spsolve.splu(sp.csc_array(np.array([[0.0, 1, 1], [0, 0, 1], [0, 0, 1]])))
    with pytest.raises(RuntimeError):
        fast_spsolve.splu(A * np.nan)


def test_bad_arguments():
    A = matrix()
    lu = fast_spsolve.splu(A)
    with pytest.raises(ValueError, match="square"):
        fast_spsolve.spsolve(A[:, :5], np.ones(N))
    with pytest.raises(ValueError, match="square"):
        fast_spsolve.splu(A[:, :5])
    with pytest.raises(ValueError, match="square"):
        fast_spsolve.factorized(A[:, :5])
    with pytest.raises(ValueError, match="dimension mismatch"):
        fast_spsolve.spsolve(A, np.ones(N + 1))
    with pytest.raises(ValueError, match="incompatible size"):
        lu.solve(np.ones(N + 1))
    with pytest.raises(ValueError, match="too deep"):
        lu.solve(np.ones((N, 1, 1)))
    with pytest.raises(ValueError, match="trans must be"):
        lu.solve(np.ones(N), "X")
    with pytest.raises(TypeError, match="Cannot cast"):
        lu.solve(np.ones(N) * 1j)
    with pytest.raises(TypeError):
        lu.solve(sp.csc_array(np.eye(N)))
    if np.finfo(np.longdouble).eps < np.finfo(float).eps:  # no such type on Windows
        with pytest.raises(TypeError, match="cannot upcast"):
            fast_spsolve.splu(sp.csc_array(np.eye(3), dtype=np.longdouble))


def test_empty():
    A = sp.csc_array(np.empty((0, 0)))
    assert fast_spsolve.spsolve(A, np.ones(0)).shape == (0,)
    lu = fast_spsolve.splu(A)
    assert lu.L.shape == lu.U.shape == (0, 0) and lu.solve(np.ones((0, 3))).shape == (0, 3)


def test_unsorted_and_duplicate_indices():
    # [[1, 4], [2 + 3, 0]] with unsorted rows and a duplicate
    data, indices, indptr = np.array([2.0, 1.0, 3.0, 4.0]), np.array([1, 0, 1, 0]), np.array([0, 3, 4])
    for flag in (None, True):
        A = sp.csc_array((data.copy(), indices.copy(), indptr.copy()), shape=(2, 2))
        if flag:
            A.has_canonical_format = True  # a wrong flag must not matter
        assert_allclose(fast_spsolve.splu(A).solve(np.array([5.0, 5.0])), [1, 1])
        assert_array_equal(A.indices, indices)  # the input is left alone


def test_corrupt_indices_are_rejected():
    A = matrix()
    A.indices[-1] = N + 5
    with pytest.raises(ValueError):
        fast_spsolve.splu(A)


def test_int64_indices_and_memory_layouts():
    A = matrix()
    A.indices, A.indptr = A.indices.astype(np.int64), A.indptr.astype(np.int64)
    B = rhs((2 * N, 6))
    ref = sla.spsolve(matrix(), B[::2, ::3].copy())
    for b in (B[::2, ::3], np.asfortranarray(B[::2, ::3]), np.ascontiguousarray(B[::2, ::3])):
        assert_allclose(fast_spsolve.spsolve(A, b), ref, atol=1e-12)


def test_pydata_sparse():
    sparse = pytest.importorskip("sparse")
    A, b = matrix(), rhs(N)
    P = sparse.COO.from_scipy_sparse(A)
    assert_allclose(fast_spsolve.spsolve(P, b), sla.spsolve(A, b), atol=1e-12)
    x = fast_spsolve.spsolve(P, sparse.COO.from_numpy(np.eye(N)))
    assert isinstance(x, sparse.COO)
    assert_allclose(x.todense() @ A.toarray(), np.eye(N), atol=1e-11)
