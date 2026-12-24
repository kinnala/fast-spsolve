"""The factorization on matrices that are difficult in one way or another."""

import multiprocessing
import sys
import threading

import numpy as np
import pytest
import scipy.sparse as sp

import frontlu


def backward_error(A, x, b):
    """Componentwise: independent of the scaling of rows and columns."""
    size = abs(A) @ abs(x) + abs(b)
    return (abs(A @ x - b)[size > 0] / size[size > 0]).max()


def check(A, tol=1e-11):
    A = sp.csc_array(A)
    lu = frontlu.splu(A)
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
    fill = frontlu.splu(A.tocsc()).nnz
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


def test_many_right_hand_sides():
    A = sp.csc_array(grid(40))
    lu, B = frontlu.splu(A), np.random.default_rng(0).random((1600, 70))
    X = lu.solve(B)
    for j in range(70):
        np.testing.assert_array_equal(X[:, j], lu.solve(B[:, j]))


@pytest.mark.parametrize("shuffled", [False, True])
@pytest.mark.parametrize("dtype", [float, complex])
def test_refactorize(shuffled, dtype):
    A = grid(30)
    if shuffled:
        A = A[np.random.default_rng(0).permutation(900)]
    A = sp.csc_array(A).astype(dtype)
    b = np.ones(900, dtype)
    lu = frontlu.splu(A)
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
    yield frontlu.set_num_threads
    frontlu.set_num_threads(0)


@pytest.mark.parametrize("dtype", [float, complex])
def test_same_result_for_any_number_of_threads(threads, dtype):
    A = sp.csc_array(grid(20, 3)).astype(dtype)
    b = np.random.default_rng(0).standard_normal((8000, 3)).astype(dtype)
    results = []
    for n in (1, 2, 4):
        threads(n)
        results.append(frontlu.splu(A).solve(b))
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_from_several_python_threads():
    A, b = sp.csc_array(grid(60)), np.ones(3600)
    ref, out = frontlu.spsolve(A, b), {}
    workers = [threading.Thread(target=lambda i=i: out.update({i: frontlu.spsolve(A, b)})) for i in range(8)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert len(out) == 8 and all((x == ref).all() for x in out.values())


def _solve_in_child(k):
    return frontlu.spsolve(sp.csc_array(grid(k)), np.ones(k * k))[0]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_after_fork():
    """The threads of the parent do not exist in a forked child."""
    ref = _solve_in_child(120)
    with multiprocessing.get_context("fork").Pool(2) as pool:
        assert pool.map_async(_solve_in_child, [120] * 4).get(timeout=120) == [ref] * 4
