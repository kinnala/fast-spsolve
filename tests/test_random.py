"""Random matrices of many kinds, sizes, scalings and settings.

Every matrix has a number, which is shown if it fails:

    python -c "from test_random import *; run(1234)"     (in this directory)

The environment variable FAST_SPSOLVE_RANDOM_TESTS sets how many matrices are
tried, by default 2000. More take about 5 seconds per 1000:

    FAST_SPSOLVE_RANDOM_TESTS=100000 pytest tests/test_random.py
"""

import os

import numpy as np
import pytest
import scipy.sparse as sp

import fast_spsolve

COUNT = int(os.environ.get("FAST_SPSOLVE_RANDOM_TESTS", 2000))
GROUPS = 20
KINDS = [
    "definite", "indefinite", "saddle point", "symmetric, zero diagonal",
    "unsymmetric", "shuffled rows", "some zeros on the diagonal",
    "tiny diagonal", "dense row and column",
]


def random_matrix(kind, rng):
    n = int(rng.choice([1, 2, 3, 5, 10, 30, 80, 200]))
    density = min(1, rng.choice([1, 2, 4, 8]) / n)
    A = sp.random(n, n, density=density, random_state=rng, data_rvs=rng.standard_normal).tocsr()
    symmetric = kind in KINDS[:4]
    if symmetric:
        A = A + A.T
    dominant = np.asarray(abs(A).sum(axis=0)).ravel() + 0.1
    if kind == "definite":
        A = A + sp.diags(dominant)
    elif kind in ("indefinite", "unsymmetric"):
        A = A + sp.diags(rng.standard_normal(n))
    elif kind == "saddle point":
        m = max(1, n // 4)
        B = sp.random(m, n, density=min(1, 3 / n), random_state=rng) + sp.eye(m, n)
        A = sp.bmat([[A + sp.diags(dominant), B.T], [B, None]])
    elif kind == "shuffled rows":
        A = (A + rng.uniform(0.1, 5) * sp.eye(n)).tocsr()[rng.permutation(n)]
    elif kind == "some zeros on the diagonal":
        A = A + sp.diags(rng.integers(0, 2, n) * rng.standard_normal(n))
    elif kind == "tiny diagonal":
        A = A + sp.eye(n, k=1) + sp.diags(1e-8 * rng.standard_normal(n))
    elif kind == "dense row and column":
        A = sp.lil_matrix(A + sp.eye(n))
        A[0, :] = 1
        A[:, -1] = 2
    A = sp.csc_matrix(A)
    n = A.shape[0]
    if rng.random() < 0.3:
        A = A * (1 + 0.3j)
        if not symmetric:
            A.data = A.data * np.exp(1j * rng.uniform(0, 6, A.nnz))
    if rng.random() < 0.35:  # badly scaled
        R = sp.diags(10 ** rng.uniform(-8, 8, n))
        A = R @ A @ (R if symmetric else sp.diags(10 ** rng.uniform(-8, 8, n)))
    if symmetric and rng.random() < 0.3:  # rounding errors
        A = sp.csc_matrix(A)
        A.data = A.data * (1 + 1e-16 * rng.standard_normal(A.nnz))
    return sp.csc_matrix(A)


def scaled_condition(A):
    """The condition number after scaling the rows and columns."""
    A = abs(A).max() and A / np.maximum(abs(A).max(axis=1, keepdims=True), 1e-300)
    A = A / np.maximum(abs(A).max(axis=0, keepdims=True), 1e-300)
    return np.linalg.cond(A)


def run(number):
    """Test one matrix. Returns whether it is well enough conditioned for that."""
    rng = np.random.default_rng(number)
    kind = KINDS[number % len(KINDS)]
    A = random_matrix(kind, rng)
    n = A.shape[0]
    if A.nnz == 0 or not scaled_condition(A.toarray()) < 1e9:
        return False
    fast_spsolve.set_num_threads(int(rng.choice([1, 2, 4])))
    settings = dict(
        permc_spec=[None, "AMD", "METIS", "NATURAL"][rng.integers(4)],
        options=dict(SymmetricMode=bool(rng.random() < 0.7), Equil=bool(rng.random() < 0.7)),
    )
    where = f"matrix {number} ({kind}, n = {n}, {settings})"
    try:
        lu = fast_spsolve.splu(A, **settings)
        for trans, op in (("N", A), ("T", A.T), ("H", A.conj().T)):
            shape = [(n,), (n, 3), (n, 17)][rng.integers(3)]
            b = op @ rng.standard_normal(shape)
            x = lu.solve(b, trans)
            size = abs(op) @ abs(x) + abs(b)
            assert (abs(op @ x - b) <= 1e-9 * size).all(), f"{where}: solution, trans = {trans}"
        # a matrix by rows is factorized as the transpose
        c = A @ rng.standard_normal(n)
        y = fast_spsolve.spsolve(A.tocsr(), c, settings["permc_spec"])
        assert (abs(A @ y - c) <= 1e-9 * (abs(A) @ abs(y) + abs(c))).all(), f"{where}: spsolve, CSR"
        # Pr A Pc = L U, and both are triangular
        P = np.zeros((n, n), A.dtype)
        P[np.ix_(lu.perm_r, lu.perm_c)] = A.toarray()
        L, U = lu.L.toarray(), lu.U.toarray()
        # sparse products: the OpenBLAS in NumPy 1.23 multiplies dense matrices
        # wrongly on some processors
        LU, size = (lu.L @ lu.U).toarray(), (abs(lu.L) @ abs(lu.U)).toarray()
        assert (abs(P - LU) <= 1e-10 * size).all(), f"{where}: factors"
        assert not np.triu(L, 1).any() and not np.tril(U, -1).any() and (L.diagonal() == 1).all(), where
        np.testing.assert_array_equal(lu.refactorize(A).solve(b, "H"), x, where)
    except AssertionError:
        raise
    except Exception as e:
        raise AssertionError(where) from e
    return True


@pytest.mark.parametrize("group", range(GROUPS))
def test_random_matrices(group):
    before = fast_spsolve.get_num_threads()
    try:
        tested = [run(number) for number in range(group, COUNT, GROUPS)]
    finally:
        fast_spsolve.set_num_threads(before)
    assert sum(tested) > 0.6 * len(tested) or len(tested) < 20
