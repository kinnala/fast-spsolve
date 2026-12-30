"""The factorization on matrices that are difficult in one way or another."""

import multiprocessing
import sys
import threading

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.linalg import LinAlgWarning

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
    """AMD where it is good enough; METIS in 3D."""
    assert fast_spsolve.splu(sp.csc_array(grid(110))).info["ordering"] == "amd"
    assert fast_spsolve.splu(sp.csc_array(grid(34, 3))).info["ordering"] == "metis"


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


def symmetric_problem(name):
    """Definite, saddle-point or complex symmetric; with badly scaled rows."""
    rng = np.random.default_rng(5)
    A = grid(14, 3)
    A = sp.csc_array(A + A.T)
    if name == "saddle point":
        B = sp.random(500, A.shape[0], density=0.003, random_state=rng) + sp.eye(500, A.shape[0])
        A = sp.csc_array(sp.bmat([[A, B.T], [B, None]]))
    elif name == "complex":
        A = sp.csc_array(A - (3.1 + 0.4j) * sp.eye(A.shape[0]))
    elif name == "indefinite":  # several diagonal entries are unsuitable
        d = np.zeros(A.shape[0])
        d[rng.choice(len(d), 15, replace=False)] = A.diagonal()[0]
        A = sp.csc_array(A - sp.diags(d))
    elif name == "badly scaled":
        R = sp.diags(10.0 ** rng.uniform(-6, 6, A.shape[0]))
        A = sp.csc_array(R @ A @ R)
        A = sp.csc_array((A + A.T) / 2)
    A.eliminate_zeros()
    return A


SYMMETRIC = ["definite", "saddle point", "complex", "indefinite", "badly scaled"]


@pytest.mark.parametrize("equil", [False, True])
@pytest.mark.parametrize("name", SYMMETRIC)
def test_symmetric_matrices(name, equil):
    A = symmetric_problem(name)
    n = A.shape[0]
    if name == "badly scaled" and not equil:
        check(A)  # hardly any diagonal entries are acceptable
        return
    ldlt = fast_spsolve.splu(A, options=dict(Equil=equil))
    lu = fast_spsolve.splu(A, options=dict(Equil=equil, SymmetricMode=False))
    assert ldlt.info["method"] == "LDLT" and lu.info["method"] == "LU"
    b = np.random.default_rng(1).standard_normal((n, 11)) * abs(A).max(axis=1).toarray().reshape(-1, 1)
    if A.dtype == complex:
        b = b * (1 - 0.5j)
    for trans, op in (("N", A), ("T", A.T), ("H", A.conj().T)):
        for f in (ldlt, lu):
            assert backward_error(op, f.solve(b, trans), b) < 1e-11
            assert backward_error(op, f.solve(b[:, 0], trans), b[:, 0]) < 1e-11
    # the factors: Pr A Pc = L U
    P = sp.csc_array((np.ones(n), (ldlt.perm_r, np.arange(n))), shape=(n, n))
    Q = sp.csc_array((np.ones(n), (np.arange(n), ldlt.perm_c)), shape=(n, n))
    error = abs(P @ A @ Q - ldlt.L @ ldlt.U)
    size = abs(ldlt.L) @ abs(ldlt.U)
    assert (error - 1e-12 * size).max() <= 0
    assert abs(ldlt.L.diagonal() - 1).max() == 0
    assert sp.triu(ldlt.L, 1).nnz == 0 and sp.tril(ldlt.U, -1).nnz == 0


def test_when_a_matrix_counts_as_symmetric():
    A = symmetric_problem("definite")

    def method(A, **kwargs):
        return fast_spsolve.splu(sp.csc_array(A), **kwargs).info["method"]

    noise = sp.triu(A, 1).tocsc()
    noise.data = noise.data * np.random.default_rng(0).uniform(-1, 1, noise.nnz)
    assert method(A + 1e-15 * noise) == "LDLT"  # rounding errors
    assert method(A + 1e-10 * noise) == "LU"
    assert method((A + 1e-7 * noise).astype(np.float32)) == "LDLT"
    assert method(A, diag_pivot_thresh=1.0) == "LU"
    assert method(A, options=dict(SymmetricMode=True)) == "LDLT"
    # an entry that is missing on one side
    tiny = sp.csc_array(([1e-18], ([0], [700])), shape=A.shape)
    assert method(A + tiny) == "LDLT" and method(A + 1e10 * tiny) == "LU"
    # Hermitian is not symmetric
    skew = sp.triu(A, 1) - sp.tril(A, -1)
    assert method(A + 0.1j * skew) == "LU"


def test_symmetric_but_unsuitable():
    """Without acceptable diagonal entries, LU takes over; zeros stay singular."""
    n = 3000
    E = sp.random(n, n, density=1e-3, random_state=0)
    A = sp.csc_array(1e-9 * sp.eye(n) + E + E.T + 5 * (sp.eye(n, k=n // 2) + sp.eye(n, k=-(n // 2))))
    assert check(A).info["method"] == "LU"
    check(sp.csc_array([[0.0, 1.0], [1.0, 0.0]]))
    with pytest.raises(RuntimeError, match="singular"):
        fast_spsolve.splu(sp.csc_array(np.ones((5, 5))))


def test_refactorize_checks_the_symmetry_again():
    A = symmetric_problem("saddle point")
    b = np.ones(A.shape[0])
    B = A.copy()
    B.data = B.data * np.random.default_rng(0).uniform(0.9, 1.1, B.nnz)
    lu = fast_spsolve.splu(A)
    for M, method in ((B, "LU"), (2 * A, "LDLT"), (B, "LU")):
        lu = lu.refactorize(M)
        assert lu.info["method"] == method
        assert backward_error(M, lu.solve(b), b) < 1e-11


@pytest.mark.parametrize("name", SYMMETRIC)
def test_symmetric_same_result_for_any_number_of_threads(threads, name):
    A = symmetric_problem(name)
    b = np.random.default_rng(0).standard_normal((A.shape[0], 3))
    results = []
    for k in (1, 2, 5):
        fast_spsolve.set_num_threads(k)
        lu = fast_spsolve.splu(A)
        results.append((lu.solve(b), lu.L.data, lu.U.data))
    for other in results[1:]:
        for x, y in zip(results[0], other):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("n", [2, 40, 150])
def test_symmetric_front_finished_by_lu(n, dtype):
    """Dense, with zeros on the diagonal, so that some pivots are left over."""
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n)).astype(dtype)
    if dtype is complex:
        A += 1j * rng.standard_normal((n, n))
    A = A + A.T
    A[np.arange(n // 2, n), np.arange(n // 2, n)] = 0
    A[n // 2 :, n // 2 :] *= 1e-5
    D = np.diag(10.0 ** rng.uniform(-3, 3, n))
    A = D @ A @ D
    A = (A + A.T) / 2
    lu = check(A)
    assert lu.info["method"] == "LDLT"
    product = lu.L @ lu.U
    size = (abs(lu.L) @ abs(lu.U)).toarray()
    P = np.empty_like(A)
    P[np.ix_(lu.perm_r, lu.perm_c)] = A
    assert (abs(P - product.toarray()) <= 1e-12 * size).all()


def test_same_nested_dissection_for_any_number_of_threads(threads):
    A = grid(20, 3)
    A = sp.csc_array(A + A.T)
    orders = []
    for k in (1, 2, 5):
        fast_spsolve.set_num_threads(k)
        lu = fast_spsolve.splu(A, permc_spec="METIS")
        assert lu.info["ordering"] == "metis"
        orders.append(lu.perm_c)
    np.testing.assert_array_equal(orders[0], orders[1])
    np.testing.assert_array_equal(orders[0], orders[2])
    assert lu.nnz < fast_spsolve.splu(A, permc_spec="AMD").nnz


@pytest.mark.parametrize("share", [0.01, 0.4])
def test_symmetric_values_in_an_unsymmetric_pattern(threads, share):
    """Entries that are zero up to rounding errors, stored on one side only."""
    A = symmetric_problem("definite")
    n = A.shape[0]
    rng = np.random.default_rng(3)
    k = int(share * A.nnz)
    tiny = sp.csc_array((rng.uniform(-1e-17, 1e-17, k), (rng.integers(0, n, k), rng.integers(0, n, k))), shape=(n, n))
    B = sp.csc_array(A + tiny)
    b = rng.standard_normal(n)
    results = []
    for threads_ in (1, 4):
        fast_spsolve.set_num_threads(threads_)
        lu = fast_spsolve.splu(B)
        assert lu.info["method"] == "LDLT"
        assert lu.refactorize(B).info["method"] == "LDLT"
        assert backward_error(B, lu.solve(b), b) < 1e-14
        C = B.copy()
        C.data = C.data * rng.uniform(0.9, 1.1, C.nnz)
        other = lu.refactorize(C)
        assert other.info["method"] == "LU"
        assert backward_error(C, other.solve(b), b) < 1e-11
        results.append(lu.solve(b))
    np.testing.assert_array_equal(*results)


@pytest.mark.parametrize("dtype", [float, complex])
@pytest.mark.parametrize("n,pairs", [(12, 1), (60, 5), (150, 40)])
def test_symmetric_front_with_some_diagonal_pivots(n, pairs, dtype):
    """L D L^T whose last pivots are 2 x 2 blocks with a zero diagonal: after
    the others, no diagonal entries are left to choose from."""
    rng = np.random.default_rng(n)
    L = np.tril(rng.uniform(-0.5, 0.5, (n, n)), -1).astype(dtype)
    if dtype is complex:
        L += 0.3j * np.tril(rng.uniform(-1, 1, (n, n)), -1)
    L /= np.sqrt(n)
    np.fill_diagonal(L, 1)
    D = np.diag(rng.uniform(1, 2, n)).astype(dtype)
    for k in range(n - 2 * pairs, n, 2):
        D[k : k + 2, k : k + 2] = [[0, 1], [1, 0]]
    A = L @ D @ L.T
    for R in (np.eye(n), np.diag(10.0 ** rng.uniform(-3, 3, n))):  # without and with scaling
        B = R @ A @ R
        B = (B + B.T) / 2
        lu = check(B, 1e-13)
        assert lu.info["method"] == "LDLT"
        P = np.empty_like(B)
        P[np.ix_(lu.perm_r, lu.perm_c)] = B
        size = (abs(lu.L) @ abs(lu.U)).toarray()
        assert (abs(P - (lu.L @ lu.U).toarray()) <= 1e-12 * size).all()


@pytest.mark.parametrize("permc_spec", ["AMD", "METIS", None])
def test_several_unknowns_per_node(permc_spec):
    """Unknowns with the same neighbours are merged before nested dissection."""
    A = grid(13, 3)
    A = sp.csc_array(A + A.T)
    node = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 1.0], [0.5, 1.0, 5.0]])
    B = sp.csc_array(sp.kron(A, node))
    n = B.shape[0]
    p = np.random.default_rng(0).permutation(n)
    fill = 9 * fast_spsolve.splu(A, permc_spec=permc_spec).nnz
    for M in (B, sp.csc_array(B[p][:, p])):
        lu = check(M)
        lu = fast_spsolve.splu(M, permc_spec=permc_spec)
        b = np.ones(n)
        assert backward_error(M, lu.solve(b), b) < 1e-13
        assert lu.nnz < 1.2 * fill
        assert sorted(lu.perm_c) == list(range(n))


def test_natural_ordering_with_exchanged_pivots():
    """The first diagonal entry is too small, the second one is not."""
    A = np.array([[0.001, 1.0, 2.0], [1.0, 4.0, 1.0], [2.0, 1.0, 5.0]])
    for options in ({}, dict(SymmetricMode=False)):
        lu = fast_spsolve.splu(sp.csc_array(A), permc_spec="NATURAL", options=options)
        L, U = lu.L.toarray(), lu.U.toarray()
        assert not np.triu(L, 1).any() and not np.tril(U, -1).any()
        P = np.empty((3, 3))
        P[np.ix_(lu.perm_r, lu.perm_c)] = A
        np.testing.assert_allclose(L @ U, P, atol=1e-14)


def test_separate_components():
    blocks = [grid(k, d) for k, d in ((40, 2), (12, 3), (1, 2), (9, 3), (25, 2))] + [sp.eye(500)]
    A = sp.block_diag(blocks, format="csc")
    p = np.random.default_rng(0).permutation(A.shape[0])
    A = sp.csc_array(A[p][:, p])
    b = np.ones(A.shape[0])
    for permc_spec in ("AMD", "METIS"):
        lu = fast_spsolve.splu(A, permc_spec=permc_spec)
        assert backward_error(A, lu.solve(b), b) < 1e-13


@pytest.mark.parametrize("cls", [sp.csr_array, sp.csr_matrix])
@pytest.mark.parametrize("dtype", [np.float32, np.complex128])
def test_spsolve_by_rows(cls, dtype):
    # unsymmetric, with zeros on the diagonal, unsorted rows and duplicates
    rng = np.random.default_rng(3)
    n = 300
    A = (sp.random(n, n, density=0.01, random_state=4) + 3 * sp.eye(n)).tocsr()[rng.permutation(n)]
    A = A.astype(dtype)
    if dtype == np.complex128:
        A.data *= np.exp(1j * rng.uniform(0, 6, A.nnz))
    order = np.lexsort((rng.random(2 * A.nnz), np.tile(A.tocoo().row, 2)))
    B = cls((np.tile(A.data / 2, 2)[order], np.tile(A.indices, 2)[order], 2 * A.indptr), shape=A.shape)
    before = B.data.copy(), B.indices.copy(), B.indptr.copy()
    b = rng.standard_normal((n, 3)).astype(dtype)
    x = fast_spsolve.spsolve(B, b)
    assert x.dtype == dtype
    np.testing.assert_allclose(x, np.linalg.solve(A.toarray(), b), rtol=0, atol=1e4 * np.finfo(dtype).eps * abs(x).max())
    sparse = fast_spsolve.spsolve(B, sp.csc_array(b))
    assert type(sparse) is cls
    np.testing.assert_array_equal(sparse.toarray(), x)
    for new, old in zip((B.data, B.indices, B.indptr), before):
        np.testing.assert_array_equal(new, old)


def test_warning_for_an_inaccurate_solution():
    n = 30
    U = sp.eye(n) + 2 * sp.eye(n, k=1)  # condition number about 2^30 ...
    good = sp.csc_array(U)
    b = np.ones(n)
    fast_spsolve.spsolve(good, b)  # ... is no reason for a warning
    # an overflow
    bad = sp.csc_array(sp.diags(np.full(n, 1e-200)))
    with pytest.warns(LinAlgWarning, match="singular or nearly so"):
        fast_spsolve.splu(bad).solve(np.full(n, 1e200))
    with pytest.warns(LinAlgWarning) as record:
        fast_spsolve.spsolve(bad, np.full(n, 1e200))
    assert record[0].filename == __file__
    with pytest.warns(LinAlgWarning) as record:
        fast_spsolve.spsolve(bad, sp.csc_array(np.full((n, 2), 1e200)))
    assert record[0].filename == __file__
    # NaN in the right-hand side is not the fault of the matrix
    assert np.isnan(fast_spsolve.spsolve(good, np.full(n, np.nan))).any()
    fast_spsolve.splu(bad, options=dict(IterRefine="NOREFINE")).solve(np.full(n, 1e200))
