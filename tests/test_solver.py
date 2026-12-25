"""The factorization on matrices that are difficult in one way or another."""

import multiprocessing
import sys
import threading

import numpy as np
import pytest
import scipy.sparse as sp

import fast_spsolve


def backward_error(A, x, b):
    """Componentwise: independent of the scaling of rows and columns."""
    size = abs(A) @ abs(x) + abs(b)
    return (abs(A @ x - b)[size > 0] / size[size > 0]).max()


def check(A, tol=1e-11):
    A = sp.csc_array(A)
    lu = fast_spsolve.splu(A)
    b = np.random.default_rng(1).standard_normal(A.shape[0])
    assert backward_error(A, lu.solve(b), b) < tol
    assert backward_error(A.T, lu.solve(b, "T"), b) < tol
    return lu


def grid(k, dim=2):
    T = sp.diags([-1.0, 2.3, -1.2], [-1, 0, 1], shape=(k, k))
    A, eye = T, sp.eye(k)
    for d in range(1, dim):
        A = sp.kron(A, eye) + sp.kron(sp.eye(k**d), T)
    return sp.csr_matrix(A)


@pytest.mark.parametrize("k,dim", [(1, 2), (30, 2), (110, 2), (17, 3)])
def test_grids(k, dim):
    check(grid(k, dim))


@pytest.mark.parametrize("n,density", [(7, 0.5), (60, 0.08), (400, 0.01), (3000, 0.0015)])
def test_random(n, density):
    check(sp.random(n, n, density=density, random_state=n) + 1e-3 * sp.eye(n))


def test_saddle_point():
    """A zero diagonal block with a symmetric pattern: delayed pivots."""
    rng = np.random.default_rng(3)
    K = sp.random(400, 400, density=0.02, random_state=rng)
    B = sp.random(120, 400, density=0.03, random_state=rng) + sp.eye(120, 400)
    A = sp.bmat([[K @ K.T + sp.eye(400), B.T], [B, None]])
    assert not check(A).info["row_matching"]


def test_shuffled_rows():
    """Without the row matching, the factors would fill in completely."""
    A = grid(60)
    fill = fast_spsolve.splu(A.tocsc()).nnz
    lu = check(A[np.random.default_rng(0).permutation(3600)])
    assert lu.info["row_matching"] and lu.nnz < 2 * fill


def test_growth_along_a_chain():
    """Pivots that are merely acceptable would underflow after ~1000 steps."""
    n = 20000
    check(2 * sp.eye(n, k=2) + sp.eye(n, k=-1) + sp.eye(n, k=2 - n) + sp.eye(n, k=n - 1))


def test_badly_scaled():
    rng = np.random.default_rng(4)
    n = 1600
    check(sp.diags(10 ** rng.uniform(-8, 8, n)) @ grid(40) @ sp.diags(10 ** rng.uniform(-8, 8, n)))


def test_many_components():
    """One component per unknown (takes minutes if it is quadratic)."""
    check(2 * sp.eye(200_000))
    check(sp.block_diag([grid(5)] * 300 + [sp.eye(500)]))


def test_dense_row_and_column():
    A = sp.lil_matrix(4 * sp.eye(3000))
    A[0, :] = A[:, 0] = 1
    A[0, 0] = 6000
    assert check(A).nnz < 30_000


def saddle_point(k):
    """A 3D problem with constraints: delayed pivots at all levels of the tree."""
    K, n = grid(k, 3), k**3
    B = sp.eye(n // 5, n, k=3) - sp.eye(n // 5, n, k=40)
    return sp.bmat([[K, B.T], [B, None]])


@pytest.mark.parametrize("k", [1, 2, 3, 4, 7, 8, 9, 16, 17, 35])
@pytest.mark.parametrize("trans", ["N", "T", "H"])
@pytest.mark.parametrize("dtype", [float, complex])
def test_blocks_of_right_hand_sides(k, trans, dtype):
    """All block widths, for factors that are split into subtrees and not."""
    for A in (grid(12), saddle_point(12), grid(60)[np.random.default_rng(0).permutation(3600)]):
        A = sp.csc_array(A).astype(dtype)
        if dtype is complex:
            A.data *= np.exp(1j * np.arange(A.nnz) / A.nnz)
        M = {"N": A, "T": A.T, "H": A.conj().T}[trans]
        B = np.random.default_rng(k).standard_normal((A.shape[0], k)).astype(dtype)
        for refine in ("NOREFINE", "DOUBLE"):
            X = fast_spsolve.splu(A, options=dict(IterRefine=refine)).solve(B, trans)
            assert backward_error(M, X, B) < (1e-8 if refine == "NOREFINE" else 1e-12)


def test_columns_are_refined_independently():
    """One hard, one zero and one easy column."""
    A = sp.csc_array(saddle_point(10))
    n = A.shape[0]
    B = np.zeros((n, 3))
    B[:, 0] = 10 ** np.random.default_rng(0).uniform(-12, 12, n)
    B[:, 2] = A @ np.ones(n)
    X = fast_spsolve.splu(A).solve(B)
    assert (X[:, 1] == 0).all()
    np.testing.assert_allclose(X[:, 2], 1, rtol=1e-9)
    assert backward_error(A, X[:, 0], B[:, 0]) < 1e-12


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("dtype", [float, complex])
def test_refactorize(shuffled, dtype):
    A = grid(30)
    if shuffled:
        A = A[np.random.default_rng(0).permutation(900)]
    A = sp.csc_array(A).astype(dtype)
    b = np.ones(900, dtype)
    lu = fast_spsolve.splu(A)
    x = lu.solve(b)
    A2 = A.copy()
    A2.data *= np.random.default_rng(1).uniform(0.9, 1.1, A.nnz)
    lu2 = lu.refactorize(A2)
    assert backward_error(A2, lu2.solve(b), b) < 1e-11
    np.testing.assert_array_equal(lu.solve(b), x)  # the first one is unchanged
    with pytest.raises(ValueError, match="pattern"):
        lu.refactorize(sp.csc_array(A + sp.csc_array(sp.eye(900, k=7))))
    with pytest.raises(ValueError, match="shape"):
        lu.refactorize(sp.csc_array(np.eye(3)))
    with pytest.raises(TypeError):
        lu.refactorize(A * 1j if dtype is float else A.real)


@pytest.fixture
def threads():
    yield fast_spsolve.set_num_threads
    fast_spsolve.set_num_threads(0)


@pytest.mark.parametrize("dtype", [float, complex])
def test_same_result_for_any_number_of_threads(threads, dtype):
    A = sp.csc_array(grid(20, 3)).astype(dtype)
    b = np.random.default_rng(0).standard_normal((8000, 21)).astype(dtype)
    results = []
    for n in (1, 2, 4):
        threads(n)
        lu = fast_spsolve.splu(A)
        results.append([lu.solve(b), lu.solve(b[:, 0]), lu.solve(b, "T"), lu.solve(b[:, 0], "T")])
    for other in results[1:]:
        for x, y in zip(results[0], other):
            np.testing.assert_array_equal(x, y)


@pytest.mark.skipif(sys.platform == "emscripten", reason="no threads")
def test_from_several_python_threads():
    A, b = sp.csc_array(grid(60)), np.ones(3600)
    ref, out = fast_spsolve.spsolve(A, b), {}
    workers = [threading.Thread(target=lambda i=i: out.update({i: fast_spsolve.spsolve(A, b)})) for i in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert len(out) == 8 and all((x == ref).all() for x in out.values())


def _solve_in_child(k):
    return fast_spsolve.spsolve(sp.csc_array(grid(k)), np.ones(k * k))[0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_after_fork():
    """The threads of the parent do not exist in a forked child."""
    ref = _solve_in_child(120)
    with multiprocessing.get_context("fork").Pool(2) as pool:
        assert pool.map_async(_solve_in_child, [120] * 4).get(timeout=120) == [ref] * 4


def test_automatic_ordering():
    """AMD where it is good enough; nested dissection or METIS in 3D."""
    assert fast_spsolve.splu(sp.csc_array(grid(110))).info["ordering"] == "amd"
    assert fast_spsolve.splu(sp.csc_array(grid(24, 3))).info["ordering"] != "amd"


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("shuffled", [False, True])
def test_equilibration(dtype, shuffled):
    """Small constraint entries, as for the pressure on a fine mesh."""
    A = saddle_point(12).tocsr()
    n = A.shape[0]
    d = np.where(np.arange(n) < 12**3, 1.0, 1e-4)
    A = sp.csr_matrix(sp.diags(d) @ A @ sp.diags(d)).astype(dtype)
    if shuffled:
        A = A[np.random.default_rng(0).permutation(n)]
    A = sp.csc_array(A)
    lu, off = fast_spsolve.splu(A), fast_spsolve.splu(A, options=dict(Equil=False))
    assert lu.info["delayed_pivots"] < off.info["delayed_pivots"] or shuffled
    for f in (lu, off):
        # factors of A itself, not of the scaled matrix
        Pr = sp.csc_array((np.ones(n), (f.perm_r, np.arange(n))))
        Pc = sp.csc_array((np.ones(n), (np.arange(n), f.perm_c)))
        error = abs(Pr @ A @ Pc - f.L @ f.U).max()
        assert error < (1e-8 if shuffled else 1e-10)
        np.testing.assert_array_equal(f.L.diagonal(), 1)
        for trans, M in (("N", A), ("T", A.T)):
            b = M @ np.ones(n)
            assert backward_error(M, f.solve(b.astype(dtype), trans), b) < 1e-11


def test_scaling_by_powers_of_two_changes_nothing():
    """The pivots do not depend on the units, so the solutions agree exactly."""
    A = sp.csc_array(saddle_point(10))
    n = A.shape[0]
    b = np.random.default_rng(0).standard_normal(n)
    x = fast_spsolve.splu(A * 2.0**40).solve(b * 2.0**40)
    np.testing.assert_array_equal(x, fast_spsolve.splu(A).solve(b))
