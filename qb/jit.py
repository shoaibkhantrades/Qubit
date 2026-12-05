"""JIT shim: real numba when installed (and QB_NOJIT is unset), otherwise pure-Python no-ops.
Every kernel in qb is plain Python that is also valid numba, so the same code runs (slowly) under QB_NOJIT=1 for tests."""
import os

try:
    if os.environ.get("QB_NOJIT"):
        raise ImportError("QB_NOJIT set")
    import numba as _nb
    HAVE = True
except ImportError:
    _nb, HAVE = None, False


def njit(fn=None, **kw):
    """@njit or @njit(parallel=True): cache=True and nogil=True by default."""
    def deco(f):
        return _nb.njit(f, **{"cache": True, "nogil": True, **kw}) if HAVE else f
    return deco(fn) if fn is not None else deco


prange = _nb.prange if HAVE else range


def threads() -> int:
    """Number of numba threads used by kernels (1 without numba)."""
    return _nb.get_num_threads() if HAVE else 1
