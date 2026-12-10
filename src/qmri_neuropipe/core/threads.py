"""Thread-count environment variables for numerical libraries and tools.

One place for the variable names, so every step limits the same libraries
the same way. The groups match what each call site set before.
"""

from __future__ import annotations

import os
from typing import Iterable, MutableMapping, Optional

# OpenMP plus the two BLAS libraries NumPy/SciPy are usually built against.
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# Apple Accelerate and numexpr.
EXTRA_MATH_THREAD_VARS = ("VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
# ANTs / ITK (also read by ANTsPy).
ITK_THREAD_VARS = ("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS",)
NUMBA_THREAD_VARS = ("NUMBA_NUM_THREADS",)
# Hard OpenMP ceiling, honored even when a program calls omp_set_num_threads().
OMP_LIMIT_VARS = ("OMP_THREAD_LIMIT",)


def thread_env(n_threads, names: Iterable[str] = BLAS_THREAD_VARS) -> dict[str, str]:
    """Return ``{name: str(n_threads)}`` for each variable name."""
    value = str(n_threads)
    return {name: value for name in names}


def set_thread_env(
    n_threads,
    names: Iterable[str] = BLAS_THREAD_VARS,
    environ: Optional[MutableMapping[str, str]] = None,
) -> None:
    """Set each thread variable in ``environ`` (default: this process's environment).

    Libraries read these when they are first loaded, so call this before
    importing ANTsPy, NumPy-backed fitting code, numba, and similar.
    """
    target = os.environ if environ is None else environ
    target.update(thread_env(n_threads, names))
