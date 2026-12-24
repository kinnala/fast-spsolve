"""Multifrontal sparse LU, a drop-in replacement for the direct solvers of SciPy.

:func:`spsolve`, :func:`splu` and :func:`factorized` take the arguments and
return the types of their namesakes in :mod:`scipy.sparse.linalg`.
"""

from ._core import __version__, get_num_threads, set_num_threads
from ._linsolve import SparseLU, factorized, splu, spsolve

__all__ = [
    "SparseLU",
    "factorized",
    "get_num_threads",
    "set_num_threads",
    "splu",
    "spsolve",
]
