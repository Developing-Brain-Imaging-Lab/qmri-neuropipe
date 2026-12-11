"""DIPY-based preprocessing and model fitting (DTI, DKI, MAP-MRI, FWE-DTI).

Split from the former single ``interfaces/dipy.py`` module. Every name it defined
is still importable from ``qmri_neuropipe.interfaces.dipy``.
"""

from __future__ import annotations

import warnings

# Suppress resource_tracker warnings (benign semaphore "leaks" at shutdown in some envs)
warnings.filterwarnings("ignore", category=UserWarning, module="multiprocessing.resource_tracker")
warnings.filterwarnings("ignore", message=".*resource_tracker: There appear to be.*leaked semaphore.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Solution may be inaccurate.*", category=UserWarning)

from .dki import (  # noqa: F401
    _dki_worker,
    _normalize_dki_fit_method,
    fit_dki,
)
from .dti import (  # noqa: F401
    _dti_worker,
    fit_dti,
)
from .fwe_dti import (  # noqa: F401
    _fwe_dti_worker,
    fit_fwe_dti,
)
from .gnl import (  # noqa: F401
    _execute_gnl_fit,
    _gnl_worker_func,
    _resolve_iterative_params,
)
from .mapmri import (  # noqa: F401
    _mapmri_worker,
    fit_mapmri,
)
from .mapmri_metrics import (  # noqa: F401
    _MAPMRI_METRIC_ALIASES,
    _mapmri_metric_suffix,
    _mapmri_peaks_from_fit,
    _normalize_mapmri_metrics,
)
from .parallel import (  # noqa: F401
    _default_model_param_shape,
    _fit_model_params_with_voxel_fallback,
    _global_driver_wrapper,
    _parallel_fit_driver,
    _serial_fit_driver,
)
from .preprocessing import (  # noqa: F401
    gibbs_unring,
    mppca,
    nlmeans,
    patch2self,
    synb0_estimation,
)
from .tensors import (  # noqa: F401
    _affine_direction_basis,
    _load_timings,
    _reorient_eigenvectors_to_world,
    _reorient_tensor_matrices_to_world,
    _tensor_matrices_to_fsl_components,
    _tensor_matrices_to_mrtrix_components,
)

__all__ = [
    "patch2self",
    "mppca",
    "nlmeans",
    "gibbs_unring",
    "synb0_estimation",
    "fit_dti",
    "fit_dki",
    "fit_mapmri",
    "fit_fwe_dti",
]
