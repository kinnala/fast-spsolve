"""Factorization times of fast_spsolve and SciPy's SuperLU on model problems.

    python benchmarks/compare.py
"""

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import fast_spsolve


def convection_diffusion(k, dim):
    T = sp.diags([-1.0, 2.3, -1.2], [-1, 0, 1], shape=(k, k))
    A = T
    for d in range(1, dim):
        A = sp.kron(A, sp.eye(k)) + sp.kron(sp.eye(k**d), T)
    return sp.csc_array(A)


def shuffled(A):
    return sp.csc_array(A.tocsr()[np.random.default_rng(0).permutation(A.shape[0])])


def median_time(f, repeat=3):
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = f()
        times.append(time.perf_counter() - start)
    return np.median(times), result


CASES = {
    "2D, 300 x 300": convection_diffusion(300, 2),
    "3D, 25 x 25 x 25": convection_diffusion(25, 3),
    "2D, 200 x 200, complex": convection_diffusion(200, 2) * (1 + 0.1j),
    "2D, 200 x 200, rows shuffled": shuffled(convection_diffusion(200, 2)),
}

print(f"{'matrix':30s} {'n':>7s} {'fast_spsolve':>9s} {'SuperLU':>9s} {'residuals':>17s}")
for name, A in CASES.items():
    b = np.ones(A.shape[0], A.dtype)
    row = []
    for f in (fast_spsolve.splu, splu):
        seconds, lu = median_time(lambda: f(A))
        row.append((seconds, np.linalg.norm(A @ lu.solve(b) - b) / np.linalg.norm(b)))
    (t1, r1), (t2, r2) = row
    print(f"{name:30s} {A.shape[0]:7d} {t1:8.3f}s {t2:8.3f}s {r1:8.0e} {r2:8.0e}")
