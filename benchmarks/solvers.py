"""Compare sparse direct solvers; prints a Markdown table, one row per problem.

    pip install scikit-fem rslab pypardiso
    python benchmarks/solvers.py                      # all problems
    python benchmarks/solvers.py poisson_3d stokes_2d --repeat 9
    python benchmarks/solvers.py --scale 0.5 --solvers fast-spsolve scipy

The times are the median wall-clock seconds to solve A x = b once: analysis,
factorization and solution. All solvers compute an LU factorization, also of
symmetric matrices, with their default settings and the same number of threads.
Every solver runs in a process of its own and is warmed up by one solve that is
not counted.

These can be added with --solvers: fast-auto and rslab-auto choose the method,
such as LDL^T for symmetric matrices. cholmod is a Cholesky factorization, only
for positive definite matrices (others are marked with -). It needs SuiteSparse,
e.g. from Homebrew, and then: pip install scikit-sparse
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np
import scipy.sparse as sp

PROBLEMS = {}


class Unsuitable(Exception):
    """The solver is not meant for this matrix."""


def problem(title):
    """Register a function that returns the matrix, given a mesh scaling.

    The number of elements per direction is multiplied by the scaling.
    """

    def register(f):
        PROBLEMS[f.__name__] = (title, f)
        return f

    return register


def points(n, scale):
    return np.linspace(0, 1, max(3, round(n * scale) + 1))


def interior(A, dofs):
    """The matrix without the rows and columns of the constrained dofs."""
    keep = np.setdiff1d(np.arange(A.shape[0]), dofs)
    return A.tocsr()[keep][:, keep]


# ----------------------------------------------------------- finite elements


@problem("Poisson 2D, P1 triangles")
def poisson_2d(scale):
    import skfem as fem
    from skfem.models.poisson import laplace

    x = points(400, scale)
    basis = fem.Basis(fem.MeshTri.init_tensor(x, x), fem.ElementTriP1())
    return interior(laplace.assemble(basis), basis.get_dofs().all())


@problem("Poisson 3D, P2 tetrahedra")
def poisson_3d(scale):
    import skfem as fem
    from skfem.models.poisson import laplace

    x = points(17, scale)
    basis = fem.Basis(fem.MeshTet.init_tensor(x, x, x), fem.ElementTetP2())
    return interior(laplace.assemble(basis), basis.get_dofs().all())


@problem("Linear elasticity 3D, Q1 hexahedra")
def elasticity_3d(scale):
    """A cantilever: three displacements per node, clamped at one end."""
    import skfem as fem
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    x = points(12, scale)
    mesh = fem.MeshHex.init_tensor(4 * points(48, scale), x, x)
    basis = fem.Basis(mesh, fem.ElementVector(fem.ElementHex1()))
    K = linear_elasticity(*lame_parameters(1.0, 0.3)).assemble(basis)
    return interior(K, basis.get_dofs(lambda x: x[0] == 0).all())


@problem("Poisson 2D, P4 triangles")
def poisson_2d_p4(scale):
    import skfem as fem
    from skfem.models.poisson import laplace

    x = points(90, scale)
    basis = fem.Basis(fem.MeshTri.init_tensor(x, x), fem.ElementTriP4())
    return interior(laplace.assemble(basis), basis.get_dofs().all())


@problem("Linear elasticity 2D, P3 triangles")
def elasticity_2d_p3(scale):
    """A cantilever, clamped at one end."""
    import skfem as fem
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = fem.MeshTri.init_tensor(4 * points(160, scale), points(40, scale))
    basis = fem.Basis(mesh, fem.ElementVector(fem.ElementTriP3()))
    K = linear_elasticity(*lame_parameters(1.0, 0.3)).assemble(basis)
    return interior(K, basis.get_dofs(lambda x: x[0] == 0).all())


@problem("Poisson 3D, Q2 hexahedra")
def poisson_3d_q2(scale):
    import skfem as fem
    from skfem.models.poisson import laplace

    x = points(16, scale)
    basis = fem.Basis(fem.MeshHex.init_tensor(x, x, x), fem.ElementHex2())
    return interior(laplace.assemble(basis), basis.get_dofs().all())


@problem("Linear elasticity 3D, P2 tetrahedra")
def elasticity_3d_p2(scale):
    """A cantilever, clamped at one end."""
    import skfem as fem
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    x = points(6, scale)
    mesh = fem.MeshTet.init_tensor(4 * points(24, scale), x, x)
    basis = fem.Basis(mesh, fem.ElementVector(fem.ElementTetP2()))
    K = linear_elasticity(*lame_parameters(1.0, 0.3)).assemble(basis)
    return interior(K, basis.get_dofs(lambda x: x[0] == 0).all())


@problem("Kirchhoff plate 2D, Morley triangles")
def plate_2d(scale):
    """Fourth order: the condition number grows like h^-4."""
    import skfem as fem
    from skfem.helpers import dd, ddot, eye, trace

    @fem.BilinearForm
    def bending(u, v, w):
        nu = 0.3
        moment = (1 - nu) * dd(u) + nu * eye(trace(dd(u)), 2)
        return ddot(moment, dd(v))

    x = points(150, scale)
    basis = fem.Basis(fem.MeshTri.init_tensor(x, x), fem.ElementTriMorley())
    return interior(bending.assemble(basis), basis.get_dofs().all())


def taylor_hood(mesh, element_u, element_p, viscosity, wind=None):
    """[[A, B^T], [B, 0]] with fixed velocity on the boundary and one fixed
    pressure; A includes the convection by `wind`, if given."""
    import skfem as fem
    from skfem.helpers import ddot, div, dot, grad, mul

    @fem.BilinearForm
    def momentum(u, v, w):
        out = viscosity * ddot(grad(u), grad(v))
        return out if wind is None else out + dot(mul(grad(u), wind(w.x)), v)

    @fem.BilinearForm
    def divergence(u, q, w):
        return -div(u) * q

    ub = fem.Basis(mesh, fem.ElementVector(element_u), intorder=4)
    pb = ub.with_element(element_p)
    B = divergence.assemble(ub, pb)
    K = sp.bmat([[momentum.assemble(ub), B.T], [B, None]])
    return interior(K, np.append(ub.get_dofs().all(), ub.N))


@problem("Stokes 2D, Taylor-Hood P2-P1")
def stokes_2d(scale):
    """Symmetric indefinite, with a zero block on the diagonal."""
    import skfem as fem

    x = points(80, scale)
    mesh = fem.MeshTri.init_tensor(x, x)
    return taylor_hood(mesh, fem.ElementTriP2(), fem.ElementTriP1(), 1.0)


@problem("Navier-Stokes 3D (Oseen, Re = 100), Taylor-Hood P2-P1")
def navier_stokes_3d(scale):
    """Linearized around a given divergence-free vortex."""
    import skfem as fem

    def wind(x):
        s, c = np.sin(np.pi * x), np.cos(np.pi * x)
        return np.array([s[0] * c[2], 0 * x[1], -c[0] * s[2]])

    x = points(10, scale)
    mesh = fem.MeshTet.init_tensor(x, x, x)
    return taylor_hood(mesh, fem.ElementTetP2(), fem.ElementTetP1(), 0.01, wind)


@problem("Convection-diffusion 2D (SUPG), P1, locally refined mesh")
def convection_2d(scale):
    """Unsymmetric, dominated by convection, refined at the outflow."""
    import skfem as fem
    from skfem.helpers import dot, grad

    eps, wind = 1e-4, np.array([0.8, 0.6])

    @fem.BilinearForm
    def supg(u, v, w):
        bu = wind[0] * u.grad[0] + wind[1] * u.grad[1]
        bv = wind[0] * v.grad[0] + wind[1] * v.grad[1]
        return eps * dot(grad(u), grad(v)) + bu * v + w.h / 2 * bu * bv

    x = points(100, scale)
    mesh = fem.MeshTri.init_tensor(x, x)
    for distance in (0.2, 0.1, 0.05, 0.025):
        mid = mesh.p[:, mesh.t].mean(axis=1)
        mesh = mesh.refined(np.nonzero(mid.max(axis=0) > 1 - distance)[0])
    basis = fem.Basis(mesh, fem.ElementTriP1())
    return interior(supg.assemble(basis), basis.get_dofs().all())


@problem("Helmholtz 2D, P2 triangles, absorbing boundary (complex)")
def helmholtz_2d(scale):
    """Complex symmetric and indefinite; about 20 waves across the domain."""
    import skfem as fem
    from skfem.models.poisson import laplace, mass

    k = 2 * np.pi * 20
    x = points(150, scale)
    basis = fem.Basis(fem.MeshTri.init_tensor(x, x), fem.ElementTriP2())
    K, M = laplace.assemble(basis), mass.assemble(basis)
    return K - k**2 * M - 1j * k * mass.assemble(basis.boundary())


# ------------------------------------------------------------ other problems


@problem("Circuit: resistor network with controlled sources")
def circuit(scale):
    """Very sparse and unsymmetric, conductances over six decades."""
    rng = np.random.default_rng(0)
    k = max(10, round(250 * scale))
    n = k * k
    node = np.arange(n).reshape(k, k)
    i = np.concatenate([node[1:].ravel(), node[:, 1:].ravel(), rng.integers(0, n, n // 100)])
    j = np.concatenate([node[:-1].ravel(), node[:, :-1].ravel(), rng.integers(0, n, n // 100)])
    used = rng.random(len(i)) < 0.7
    i, j = i[used], j[used]
    g = 10 ** rng.uniform(-3, 3, len(i))
    G = sp.coo_matrix((np.r_[g, g, -g, -g], (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n))
    # currents controlled by the voltage of a nearby node
    out = rng.integers(0, n, n // 10)
    S = sp.coo_matrix((10 ** rng.uniform(-3, 0, len(out)), (out, (out + rng.integers(1, 5, len(out))) % n)), shape=(n, n))
    return G + S + 1e-3 * sp.eye(n)


@problem("Markov chain on a directed neighbour graph")
def markov_chain(scale):
    """I - 0.99 P^T with an unsymmetric pattern."""
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    n = max(100, round(60_000 * scale**2))
    x = rng.random((n, 2))
    neighbours = cKDTree(x).query(x, 5)[1][:, 1:]
    weights = rng.dirichlet(np.ones(4), n)
    P = sp.coo_matrix((weights.ravel(), (np.repeat(np.arange(n), 4), neighbours.ravel())), shape=(n, n))
    return sp.eye(n) - 0.99 * P.T


# -------------------------------------------------------------------- solvers


def fast_lu(A, threads):
    """LU, also for symmetric matrices."""
    import fast_spsolve

    fast_spsolve.set_num_threads(threads)
    lu = {"SymmetricMode": False}
    return lambda b: fast_spsolve.splu(A, options=lu).solve(b)


def fast_auto(A, threads):
    """The default: LDL^T if the matrix is symmetric, else LU."""
    import fast_spsolve

    fast_spsolve.set_num_threads(threads)
    return lambda b: fast_spsolve.spsolve(A, b)


def rslab_lu(A, threads):
    """Supernodal LU, also for symmetric matrices."""
    import rslab

    rslab.set_threads(threads)
    return lambda b: rslab.lu(A).solve(b)


def rslab_auto(A, threads):
    """Chooses between LDL^T, supernodal LU and KLU."""
    import rslab

    rslab.set_threads(threads)
    return lambda b: rslab.spsolve(A, b)


def pardiso(A, threads):
    """LU, threads are set by MKL_NUM_THREADS."""
    from pypardiso import PyPardisoSolver

    A = A.tocsr()
    A.sort_indices()
    PyPardisoSolver()  # raises ImportError without MKL, e.g. on Apple Silicon

    def solve(b):
        # 11: real, 13: complex unsymmetric. PyPardiso only accepts real
        # matrices, but its call into MKL works for both types.
        solver = PyPardisoSolver(mtype=13 if np.iscomplexobj(A) else 11)
        solver.set_phase(13)
        x = solver._call_pardiso(A, b)
        solver.set_phase(-1)
        solver._call_pardiso(A, b)  # free the memory
        return x

    return solve


def cholmod(A, threads):
    """Cholesky; the threads are those of its BLAS."""
    from sksparse import cholmod

    # it reads only one triangle, so it would not notice other matrices
    if abs(A - A.conj().T).max() > 1e-12 * abs(A).max():
        raise Unsuitable("not symmetric" if np.isrealobj(A) else "not Hermitian")
    A = sp.csc_matrix(A)
    A.sort_indices()

    def solve(b):
        try:
            if not hasattr(cholmod, "CholeskyFactor"):  # scikit-sparse < 0.5
                return cholmod.cholesky(A)(b)
            factor = cholmod.CholeskyFactor(A)
            factor.factorize(A)
            return factor.solve(b)
        except cholmod.CholmodNotPositiveDefiniteError:
            raise Unsuitable("not positive definite") from None

    return solve


def scipy(A, threads):
    """SuperLU, single-threaded."""
    from scipy.sparse.linalg import spsolve

    return lambda b: spsolve(A, b, use_umfpack=False)


SOLVERS = {
    "fast-spsolve": fast_lu,
    "rslab": rslab_lu,
    "PARDISO": pardiso,
    "fast-auto": fast_auto,
    "rslab-auto": rslab_auto,
    "cholmod": cholmod,
    "scipy": scipy,
}


def backward_error(A, x, b):
    """|b - A x| / (|A| |x| + |b|) in the maximum norm."""
    return float(abs(b - A @ x).max() / (abs(A).sum(axis=1).max() * abs(x).max() + abs(b).max()))


def worker(solver, path, threads, repeat, format):
    """Time one solver on one matrix; prints the result as JSON."""
    A = sp.load_npz(path).asformat(format)
    b = A @ np.random.default_rng(0).standard_normal(A.shape[0])
    try:
        solve = SOLVERS[solver](A, threads)
        solve(b)
    except (ImportError, OSError) as e:
        print("RESULT" + json.dumps({"missing": " ".join(str(e).split())}))
        return
    except Unsuitable as e:
        print("RESULT" + json.dumps({"unsuitable": str(e)}))
        return
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        x = solve(b)
        times.append(time.perf_counter() - start)
    print("RESULT" + json.dumps({"time": float(np.median(times)), "error": backward_error(A, x, b)}))


def run(solver, path, args):
    """`worker` in a new process: its result, or {"failure": reason}, or
    {"missing": reason} if the solver cannot be loaded, or
    {"unsuitable": reason} if it is not meant for the matrix."""
    command = [sys.executable, os.path.abspath(__file__), "--worker", solver, path]
    command += ["--threads", str(args.threads), "--repeat", str(args.repeat), "--format", args.format]
    threads = {f"{lib}_NUM_THREADS": str(args.threads) for lib in ("MKL", "OMP", "OPENBLAS", "RAYON")}
    threads["VECLIB_MAXIMUM_THREADS"] = str(args.threads)  # Apple's Accelerate
    try:
        p = subprocess.run(command, env={**os.environ, **threads}, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        return {"failure": f"no result after {args.timeout:g} s"}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT"):
            return json.loads(line[len("RESULT"):])
    if p.returncode < 0:
        return {"failure": f"killed by {signal.Signals(-p.returncode).name} (out of memory?)"}
    return {"failure": (p.stderr.strip().splitlines() or ["no output"])[-1]}


def table(rows, solvers, limit):
    """The Markdown table and its footnotes."""
    lines = ["| Problem | Unknowns | Nonzeros | " + " | ".join(solvers) + " |", "|---|--:|--:|" + "--:|" * len(solvers)]
    notes = [
        f"{solver} is not available: {reasons[0]}"
        for i, solver in enumerate(solvers)
        if (reasons := [row[3][i]["missing"] for row in rows if "missing" in row[3][i]])
    ]
    for title, n, nnz, results in rows:
        good = [r["time"] for r in results if "time" in r and r["error"] <= limit]
        cells = []
        for solver, r in zip(solvers, results):
            if "missing" in r:
                cells.append("n/a")
                continue
            if "unsuitable" in r:
                cells.append("-")
                continue
            if "failure" in r:
                notes.append(f"{title}, {solver}: {r['failure']}")
                cells.append(f"failed [{len(notes)}]")
                continue
            cell = f"{r['time']:.3f}"
            if not r["error"] <= limit:
                notes.append(f"{title}, {solver}: inaccurate, backward error {r['error']:.0e}")
                cell += f" [{len(notes)}]"
            elif r["time"] == min(good):
                cell = f"**{cell}**"
            cells.append(cell)
        lines.append(f"| {title} | {n:,} | {nnz:,} | " + " | ".join(cells) + " |")
    return "\n".join(lines + [""] * bool(notes) + [f"[{i}] {note}  " for i, note in enumerate(notes, 1)])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problems", nargs="*", metavar="PROBLEM", help=f"default: all of {', '.join(PROBLEMS)}")
    parser.add_argument("--solvers", nargs="+", choices=SOLVERS, default=["fast-spsolve", "rslab", "PARDISO"])
    parser.add_argument("--repeat", type=int, default=5, help="timed solves per solver (default: 5)")
    parser.add_argument("--threads", type=int, default=os.cpu_count(), help="default: number of CPUs")
    parser.add_argument("--format", choices=["csc", "csr"], default="csc", help="of the given matrices (default: csc)")
    parser.add_argument("--scale", type=float, default=1.0, help="scale the mesh resolution (default: 1)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per solver and problem (default: 600)")
    parser.add_argument("--limit", type=float, default=1e-10, help="backward error above which a result is marked")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(*args.worker, args.threads, args.repeat, args.format)
    unknown = set(args.problems) - set(PROBLEMS)
    if unknown:
        parser.error(f"unknown problem {', '.join(sorted(unknown))}; choose from {', '.join(PROBLEMS)}")

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.problems or PROBLEMS:
            title, build = PROBLEMS[name]
            A = sp.csc_matrix(build(args.scale))
            A.sum_duplicates()
            A.eliminate_zeros()
            path = os.path.join(tmp, name + ".npz")
            sp.save_npz(path, A, compressed=False)
            n, nnz = A.shape[0], A.nnz
            del A
            results = []
            for solver in args.solvers:
                print(f"{name}: {solver} ...", file=sys.stderr, flush=True)
                results.append(run(solver, path, args))
                print(f"    {results[-1]}", file=sys.stderr, flush=True)
            rows.append((title, n, nnz, results))
    print(table(rows, args.solvers, args.limit))


if __name__ == "__main__":
    main()
