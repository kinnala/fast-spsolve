"""The interface of ``scipy.sparse.linalg`` on top of the Rust extension."""

from functools import cached_property
from warnings import warn

import numpy as np
from scipy.linalg import LinAlgWarning
from scipy.sparse import SparseEfficiencyWarning, csc_array, issparse
from scipy.sparse.linalg import MatrixRankWarning

from . import _core

__all__ = ["SparseLU", "factorized", "splu", "spsolve"]

# SciPy's column permutations and the additional names of this package
_ORDERINGS = {
    "COLAMD": "auto",
    "MMD_ATA": "auto",
    "MMD_AT_PLUS_A": "amd",
    "NATURAL": "natural",
    "AMD": "amd",
    "METIS": "metis",
}

# Solutions with a larger backward error cause a warning. After refinement it is
# about 1e-16, unless the matrix is singular up to rounding errors.
_MAX_BACKWARD_ERROR = 1e-8

# SuperLU options that tune or report on SuperLU itself
_IGNORED_OPTIONS = {
    "PanelSize", "Relax", "PivotGrowth",
    "ConditionNumber", "PrintStat", "ReplaceTinyPivot", "RowPerm",
}


def _is_pydata(A):
    """Whether A is an array of the PyData ``sparse`` package."""
    return type(A).__module__.partition(".")[0] == "sparse" and hasattr(A, "to_scipy_sparse")


def _floating(A):
    """A with SciPy's choice of a floating point type for its values."""
    for dtype in "fdFD":
        if np.can_cast(A.dtype, dtype):
            return A.astype(dtype, copy=False)
    raise TypeError(f"cannot upcast [{A.dtype.name}] to a floating point format")


def _working(dtype):
    """The type in which the arithmetic for `dtype` is done."""
    return np.complex128 if np.issubdtype(dtype, np.complexfloating) else np.float64


def _index_type(a):
    small = a.size == 0 or a.max() <= np.iinfo(np.int32).max
    return a.astype(np.int32) if small else a


def _csc(A, what):
    """A as a CSC array/matrix with a floating point type."""
    if _is_pydata(A):
        A = A.to_scipy_sparse().tocsc()
    if not (issparse(A) and A.format == "csc"):
        A = csc_array(A)
        warn(f"{what} converted its input to CSC format", SparseEfficiencyWarning, stacklevel=3)
    return _floating(A)


def _core_arrays(A):
    """indptr, indices and data for the extension; A itself is not modified."""
    indptr, indices = A.indptr, A.indices
    # Do not trust the cached flag `has_canonical_format`: it is not updated
    # when the arrays are changed by hand.
    if len(indices) > 1:
        rising = np.diff(indices) > 0
        ends = indptr[1:-1]
        rising[ends[(ends > 0) & (ends < len(indices))] - 1] = True
        if not rising.all():
            A = csc_array((A.data.copy(), indices.copy(), indptr.copy()), shape=A.shape)
            A.has_sorted_indices = A.has_canonical_format = False
            A.sum_duplicates()
            indptr, indices = A.indptr, A.indices
    nnz = indptr[-1]
    return (
        np.ascontiguousarray(indptr, dtype=np.int64),
        np.ascontiguousarray(indices[:nnz], dtype=np.int64),
        np.ascontiguousarray(A.data[:nnz], dtype=_working(A.dtype)),
    )


class SparseLU:
    """LU factorization of a sparse matrix, as returned by :func:`splu`.

    It has the attributes and the method of :class:`scipy.sparse.linalg.SuperLU`
    with the same meaning, ``Pr @ A @ Pc = L @ U``, and in addition
    :meth:`refactorize` and :attr:`info`.

    Attributes
    ----------
    shape : tuple of int
        Shape of the matrix.
    nnz : int
        Number of entries of the factors, including zeros in their dense
        blocks. For a symmetric matrix, only half of them are stored.
    perm_r, perm_c : ndarray of int
        Row ``i`` of the matrix is row ``perm_r[i]`` of ``L @ U``, column ``j``
        is column ``perm_c[j]``.
    L, U : scipy.sparse.csc_array
        The nonzeros of the factors; ``L`` has a unit diagonal. They are built
        when first accessed, and are not needed for :meth:`solve`.
    info : dict
        ``method``: ``'LDLT'`` if the matrix is symmetric and was factorized as
        such (then ``U`` is ``D @ L.T``), else ``'LU'``;
        ``ordering``: the fill-reducing ordering that was used;
        ``delayed_pivots``: how often a pivot was postponed for stability;
        ``row_matching``: whether the rows were permuted first because of a
        zero diagonal.
    """

    def __init__(self, core, shape, dtype):
        self._core = core
        self._dtype = dtype
        self.shape = shape

    def __repr__(self):
        n = self.shape[0]
        return f"<SparseLU of a {n}x{n} matrix of dtype '{self._dtype}' with {self.nnz} stored entries>"

    def solve(self, rhs, trans="N"):
        """Solve linear systems with one or several right-hand sides.

        Parameters
        ----------
        rhs : ndarray, shape (n,) or (n, k)
            The right-hand sides.
        trans : {'N', 'T', 'H'}, optional
            Solve with the matrix (default), its transpose or its conjugate
            transpose.

        Returns
        -------
        ndarray
            The solutions, with the shape of `rhs`.

        Warns
        -----
        scipy.linalg.LinAlgWarning
            If the solutions are inaccurate even after iterative refinement,
            because the matrix is singular up to rounding errors.
        """
        if trans not in ("N", "T", "H"):
            raise ValueError("trans must be N, T, or H")
        if issparse(rhs) or _is_pydata(rhs):
            raise TypeError("the right-hand side must be a dense array")
        rhs = np.asarray(rhs)
        if not np.can_cast(rhs.dtype, self._dtype, "safe"):
            raise TypeError(
                f"Cannot cast array data from {rhs.dtype!r} to {self._dtype!r} "
                "according to the rule 'safe'"
            )
        return self._solve(rhs, trans)

    def _solve(self, rhs, trans="N", stacklevel=3):
        if rhs.ndim not in (1, 2):
            raise ValueError("object too deep for desired array: b must have one or two dimensions")
        if rhs.shape[0] != self.shape[0]:
            raise ValueError("b is of incompatible size")
        nrhs = 1 if rhs.ndim == 1 else rhs.shape[1]
        b = np.ascontiguousarray(rhs.ravel(order="F"), dtype=_working(self._dtype))
        x, error = self._core.solve(b, nrhs, trans)
        if error > _MAX_BACKWARD_ERROR:
            warn(f"The matrix is singular or nearly so: the solution may be wrong (backward error {error:.0e})",
                 LinAlgWarning, stacklevel=stacklevel)
        return x.astype(self._dtype, copy=False).reshape(rhs.shape, order="F")

    def refactorize(self, A):
        """Factorize a matrix with the same sparsity pattern and other values.

        The ordering and the structure of the factors are reused, which saves
        time in Newton iterations and time stepping. Explicit zeros belong to
        the pattern.

        Parameters
        ----------
        A : sparse array or matrix
            The new matrix.

        Returns
        -------
        SparseLU
            A new factorization; this one stays valid.
        """
        A = _csc(A, "refactorize")
        if A.shape != self.shape:
            raise ValueError("the matrix has a different shape")
        if _working(A.dtype) != _working(self._dtype):
            raise TypeError("cannot switch between real and complex values")
        return SparseLU(self._core.refactorize(*_core_arrays(A)), self.shape, A.dtype)

    @property
    def nnz(self):
        return self._core.nnz

    @property
    def info(self):
        return {
            "method": "LDLT" if self._core.symmetric else "LU",
            "ordering": self._core.ordering,
            "delayed_pivots": self._core.delayed_pivots,
            "row_matching": self._core.row_matched,
        }

    @cached_property
    def _perm(self):
        return tuple(p.astype(np.int32 if len(p) <= 2**31 else np.int64) for p in self._core.permutations())

    @property
    def perm_r(self):
        return self._perm[0]

    @property
    def perm_c(self):
        return self._perm[1]

    @cached_property
    def _factors(self):
        return tuple(
            csc_array(
                (data.astype(self._dtype, copy=False), _index_type(indices), _index_type(indptr)),
                shape=self.shape,
            )
            for indptr, indices, data in self._core.factors()
        )

    @property
    def L(self):
        return self._factors[0]

    @property
    def U(self):
        return self._factors[1]


def _settings(permc_spec, diag_pivot_thresh, options):
    options = dict(options or {})
    permc_spec = options.pop("ColPerm", permc_spec)
    diag_pivot_thresh = options.pop("DiagPivotThresh", diag_pivot_thresh)
    refine = options.pop("IterRefine", None)
    equil = options.pop("Equil", None)
    symmetric = options.pop("SymmetricMode", None)
    for key in options:
        if key not in _IGNORED_OPTIONS:
            raise TypeError(f"unknown option {key!r}")
    ordering = "auto"
    if permc_spec is not None:
        ordering = _ORDERINGS.get(str(permc_spec).upper())
        if ordering is None:
            raise ValueError(f"invalid column permutation {permc_spec!r}, use one of {', '.join(_ORDERINGS)}")

    def enabled(value):  # as in SuperLU, 'NO...' and False switch an option off
        return value is None or (bool(value) and str(value).upper() not in ("NO", "NOREFINE"))

    threshold = 0.01 if diag_pivot_thresh is None else float(diag_pivot_thresh)
    return ordering, threshold, enabled(refine), enabled(equil), enabled(symmetric)


def _factorize(A, settings=("auto", 0.01, True, True, True)):
    # matrices count as symmetric if they are up to rounding in their own type
    tolerance = 50 * float(np.finfo(A.dtype).eps) if settings[-1] else None
    core = _core.Factorization(A.shape[0], *_core_arrays(A), *settings[:-1], tolerance)
    return SparseLU(core, A.shape, A.dtype)


def splu(A, permc_spec=None, diag_pivot_thresh=None, relax=None, panel_size=None, options=None):
    """Compute the LU factorization of a sparse, square matrix.

    Replaces :func:`scipy.sparse.linalg.splu`.

    Parameters
    ----------
    A : sparse array or matrix
        The matrix, ideally in CSC format.
    permc_spec : str, optional
        The fill-reducing ordering. ``'NATURAL'`` keeps the given order (up to
        an equivalent one); ``'AMD'`` or SciPy's ``'MMD_AT_PLUS_A'`` is
        approximate minimum degree; ``'METIS'`` is nested
        dissection. By default, and for ``'COLAMD'`` and ``'MMD_ATA'``, the
        ordering with the least predicted work is chosen.
    diag_pivot_thresh : float, optional
        A diagonal entry is accepted as the pivot if its magnitude is at least
        this fraction (0 to 1) of the largest one in its column. Default: 0.01.
    relax, panel_size : optional
        Accepted for compatibility and ignored: they tune SuperLU.
    options : dict, optional
        SuperLU options. ``ColPerm`` and ``DiagPivotThresh`` override the
        arguments above; ``IterRefine='NOREFINE'`` switches off the iterative
        refinement of the solutions; ``Equil=False`` switches off the scaling
        that is applied when choosing pivots; ``SymmetricMode=False`` uses LU
        also for symmetric matrices; options that tune SuperLU are ignored.

    Returns
    -------
    SparseLU
        An object with a ``solve`` method.

    Raises
    ------
    RuntimeError
        If the matrix is exactly singular.

    Examples
    --------
    >>> import numpy as np
    >>> from scipy.sparse import csc_array
    >>> from fast_spsolve import splu
    >>> A = csc_array([[2., -1., 0.], [-1., 2., -1.], [0., -1., 2.]])
    >>> splu(A).solve(np.array([1., 0., 1.]))
    array([1., 1., 1.])
    """
    A = _csc(A, "splu")
    if A.shape[0] != A.shape[1]:
        raise ValueError("can only factor square matrices")
    return _factorize(A, _settings(permc_spec, diag_pivot_thresh, options))


def factorized(A):
    """Return a function for solving linear systems with a fixed matrix.

    Replaces :func:`scipy.sparse.linalg.factorized`.

    Parameters
    ----------
    A : sparse array or matrix
        The matrix, ideally in CSC format.

    Returns
    -------
    callable
        ``solve(b)``, the method :meth:`SparseLU.solve` of the factorization.
    """
    A = _csc(A, "factorized")
    if A.shape[0] != A.shape[1]:
        raise ValueError("can only factor square matrices")
    return _factorize(A).solve


def spsolve(A, b, permc_spec=None, use_umfpack=True):
    """Solve the sparse linear system ``A x = b``.

    Replaces :func:`scipy.sparse.linalg.spsolve`.

    Parameters
    ----------
    A : sparse array or matrix
        The square matrix, ideally in CSC or CSR format.
    b : ndarray or sparse array or matrix
        One right-hand side, of shape ``(n,)`` or ``(n, 1)``, or several, of
        shape ``(n, k)``.
    permc_spec : str, optional
        The fill-reducing ordering, see :func:`splu`.
    use_umfpack : bool, optional
        Accepted for compatibility and ignored.

    Returns
    -------
    ndarray or sparse array or matrix
        A vector of shape ``(n,)`` for one right-hand side, else ``(n, k)``.
        The result is sparse if `b` is sparse and has several columns. If the
        matrix is exactly singular, a :class:`MatrixRankWarning` is issued and
        the result is NaN (for a sparse `b`: a RuntimeError is raised). If it is
        singular only up to rounding errors and the result is inaccurate, a
        :class:`scipy.linalg.LinAlgWarning` is issued.
    """
    pydata = type(b) if _is_pydata(b) else None
    if _is_pydata(A):
        A = A.to_scipy_sparse()
        A = A if A.format in ("csc", "csr") else A.tocsc()
    if pydata:
        b = b.to_scipy_sparse()
    if not (issparse(A) and A.format in ("csc", "csr")):
        A = csc_array(A)
        warn("spsolve requires A be CSC or CSR matrix format", SparseEfficiencyWarning, stacklevel=2)
    if not issparse(b):
        b = np.asarray(b)
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"matrix must be square (has shape {A.shape})")
    if b.ndim not in (1, 2):
        raise ValueError("object too deep for desired array: b must have one or two dimensions")
    if A.shape[0] != b.shape[0]:
        raise ValueError(f"matrix - rhs dimension mismatch ({A.shape} - {b.shape[0]})")

    is_vector = b.ndim == 1 or b.shape[1] == 1
    if is_vector and issparse(b):
        b = b.toarray()

    cls = type(A)
    A = _floating(A)
    dtype = np.promote_types(A.dtype, b.dtype)
    if not np.can_cast(dtype, np.complex128):
        raise TypeError(f"cannot solve with values of type {dtype}")
    # not necessarily canonical: _core_arrays sorts and adds up duplicates
    A = A.astype(dtype, copy=False)
    trans = "N"
    if A.format == "csr":  # the same arrays are the transpose in CSC format
        A = csc_array((A.data, A.indices, A.indptr), shape=A.shape)
        trans = "T"
    settings = _settings(permc_spec, None, None)

    if issparse(b):
        lu = _factorize(A, settings)
        if b.format != "csc" and not pydata:
            warn("spsolve is more efficient when sparse b is in the CSC matrix format",
                 SparseEfficiencyWarning, stacklevel=2)
        x = _solve_sparse(lu, b.tocsc(), cls, trans)
        return pydata.from_scipy_sparse(x) if pydata else x

    try:
        x = _factorize(A, settings)._solve(b, trans)
    except _core.SingularError:
        warn("Matrix is exactly singular", MatrixRankWarning, stacklevel=2)
        x = np.full(b.shape, np.nan, dtype=dtype)
    return x.ravel() if is_vector else x


def _solve_sparse(lu, b, cls, trans, block=64):
    """Solve for the columns of a CSC matrix, `block` at a time."""
    data, rows, counts = [], [], [np.zeros(1, dtype=np.int64)]
    for j in range(0, b.shape[1], block):
        x = lu._solve(b[:, j:j + block].toarray(), trans, stacklevel=4).T
        col, row = np.nonzero(x)
        data.append(x[col, row])
        rows.append(row)
        counts.append(np.bincount(col, minlength=x.shape[0]))
    if not data:
        return cls(b.shape, dtype=lu._dtype)
    indptr = np.cumsum(np.concatenate(counts))
    x = csc_array((np.concatenate(data), np.concatenate(rows), indptr), shape=b.shape)
    return cls(x)
