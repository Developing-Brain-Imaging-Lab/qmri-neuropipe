"""dmipy (dmipy-fit) microstructure models: NODDI, SANDI, microglia and generic models.

Package layout (formerly ``interfaces/dmipy.py`` and ``interfaces/dmipy_*.py``):

- ``fitting``: NODDI and SANDI fits and the helpers they share
- ``backend``: model registry, runtime detection and fit execution
- ``capabilities``, ``models``, ``generic``, ``microglia``: model contracts and fits
- ``derivatives``, ``manifest``: BIDS outputs and run manifests
- ``jax_gnl``, ``jax_initialization``, ``sandi_jax``: JAX and GNL-aware fitting

Every name ``interfaces/dmipy.py`` defined is still importable from here. The
old ``qmri_neuropipe.interfaces.dmipy_<name>`` modules remain as aliases of
``qmri_neuropipe.interfaces.dmipy.<name>``.
"""

from __future__ import annotations

from . import fitting  # noqa: F401  (tests and callers patch helpers on this module)
from .fitting import (  # noqa: F401
    _NODDI_OUTPUT_SPECS,
    DmipyFitRequest,
    DmipyRuntime,
    _build_dmipy_scheme,
    _build_noddi_model,
    _build_sandi_model,
    _fit_chunk,
    _fit_chunk_gnl,
    _fit_sandi_chunk,
    _fit_sandi_chunk_gnl,
    _initialize_param_storage,
    _load_external_fiso,
    _load_sandi_gradients,
    _load_sandi_timing,
    _reshape_gnl_tensor,
    _rotate_gradients_for_gnl,
    _safe_rotate_gradients_for_gnl,
    _sandi_fraction_maps,
    _save_noddi_outputs,
    _store_param_result,
    _validate_sandi_fit_results,
    _voxel_signal_is_valid,
    acquisition_scheme_from_bvalues,
    collect_pool_results_with_heartbeat,
    dmipy_fit_output,
    execute_dmipy_fit,
    fit_noddi,
    fit_sandi,
    install_dmipy_jax_postprocessing_workaround,
    jax_run_summary,
    write_dmipy_derivatives,
)
