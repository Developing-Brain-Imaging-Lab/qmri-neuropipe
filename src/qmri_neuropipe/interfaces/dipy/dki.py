"""Diffusion kurtosis imaging (DKI) fit."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import nibabel as nib

from ...core.types import DWIFile, ImageLike
from ...core.utils import extract_image_path
from .gnl import _execute_gnl_fit, _resolve_iterative_params
from .parallel import (
    _fit_model_params_with_voxel_fallback,
    _parallel_fit_driver,
    _serial_fit_driver,
)
from .tensors import _load_timings

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _dki_worker(chunk_id, data_chunk, gtab, kwargs):

    import dipy.reconst.dki as dipy_dki
    import dipy.reconst.msdki as dipy_msdki

    # Suppress RuntimeWarnings
    warnings.simplefilter("ignore", RuntimeWarning)

    # Check for MSDKI
    use_msdki = kwargs.pop('use_msdki', False)

    # Filter out kwargs that dipy models don't accept but might be passed by pipeline
    fit_kwargs = kwargs.copy()
    fit_kwargs.pop('n_cpus', None)
    fit_kwargs.pop('nthreads', None)
    fit_kwargs.pop('grad_nonlin', None) # GNL is handled by splitting, not passed to fit directly here
    fit_kwargs.pop('sub_method', None)
    fit_method = _normalize_dki_fit_method(fit_kwargs.pop('fit_method', 'WLLS'))
    if fit_kwargs.get('weights_method') is not None or fit_method == 'IRLS':
        fit_kwargs['return_S0_hat'] = True
        fit_kwargs.setdefault('min_signal', 1e-6)
        if fit_method == 'IRLS':
            fit_method = 'WLS'

    if use_msdki:
        model = dipy_msdki.MeanDiffusionKurtosisModel(gtab, fit_method=fit_method, **fit_kwargs)
    else:
        model = dipy_dki.DiffusionKurtosisModel(gtab, fit_method=fit_method, **fit_kwargs)

    # Reshape to 4D to ensure safe broadcasting
    n_vox = data_chunk.shape[0]
    n_vols = data_chunk.shape[1]
    data_4d = data_chunk.reshape(n_vox, 1, 1, n_vols)

    return _fit_model_params_with_voxel_fallback(
        model,
        data_chunk,
        chunk_id,
        "DKI",
        reshape_4d=True,
    )


def _normalize_dki_fit_method(fit_method: str) -> str:
    """
    Map pipeline-friendly DKI fit labels to the subset accepted by DIPY's
    DiffusionKurtosisModel constructor.
    """
    normalized = str(fit_method or "WLLS").strip().upper()
    aliases = {
        "WLLS": "WLS",
        "UWLLS": "WLS",
        "WLS": "WLS",
        "OLS": "OLS",
        "ULLS": "OLS",
        "LS": "OLS",
        "LLS": "OLS",
        "NLS": "NLLS",
        "NLLS": "NLLS",
        "IRLS": "WLS",
        "CLS": "CLS",
        "CWLS": "CWLS",
    }
    return aliases.get(normalized, normalized)


def fit_dki(
    in_file: Path | ImageLike,
    out_dir: Path,
    bval_file: Path | None = None,
    bvec_file: Path | None = None,
    mask_file: Path | None = None,
    fit_method: str = "WLLS",
    metrics: list[str] | None = None,
    nthreads: int = 1,
    Delta_file: Path | None = None,
    delta_file: Path | None = None,
    **kwargs
) -> dict[str, Path]:
    """
    Fit Diffusion Kurtosis Imaging (DKI) model.
    """
    if metrics is None:
        metrics = ["mk", "ak", "rk", "fa", "md"]
    import dipy.reconst.dki as dipy_dki
    from dipy.core.gradients import gradient_table
    from dipy.io.gradients import read_bvals_bvecs
    from qmri_neuropipe.io.bids import build_bids_name, get_entities_from_path

    # Resolve iterative parameters if needed
    _resolve_iterative_params(fit_method, kwargs)
    dki_fit_method = _normalize_dki_fit_method(fit_method)

    in_path = extract_image_path(in_file)
    img = nib.load(str(in_path))
    data = img.get_fdata()

    if bval_file is None or bvec_file is None:
        if isinstance(in_file, DWIFile):
            bval_file = bval_file or in_file.bval
            bvec_file = bvec_file or in_file.bvec

    if not bval_file or not bvec_file:
         raise ValueError("Gradient files (bval/bvec) are required but not provided or found in input DWIFile.")

    bvals, bvecs = read_bvals_bvecs(str(bval_file), str(bvec_file))
    big_delta, small_delta = _load_timings(Delta_file, delta_file)
    gtab = gradient_table(bvals, bvecs=bvecs, big_delta=big_delta, small_delta=small_delta, b0_threshold=kwargs.get('b0_threshold', 50))
    if big_delta is not None and small_delta is not None:
         print(f"  - Using custom diffusion times (Delta/delta)")

    # Handle optional smoothing
    smoothing_fwhm = kwargs.pop('smoothing_fwhm', None)
    if smoothing_fwhm:
        import scipy.ndimage
        # FWHM = 2.355 * sigma
        sigma = float(smoothing_fwhm) / 2.3548200450309493
        print(f"  - Applying Gaussian smoothing (FWHM={smoothing_fwhm}mm, sigma={sigma:.2f})")
        # Apply smoothing spatially (axes 0,1,2), independent over volumes (axis 3)
        # Using 4D sigma with 0 on 4th dimension achieves this efficiently
        scipy.ndimage.gaussian_filter(data, sigma=[sigma, sigma, sigma, 0], output=data)

    if mask_file and mask_file.exists():
        mask = nib.load(str(mask_file)).get_fdata().astype(bool)
    else:
        mask = None

    # Check for MSDKI flag
    use_msdki = kwargs.pop('mean_signal', False)

    if use_msdki:
        import dipy.reconst.msdki as dipy_msdki
        ModelClass = dipy_msdki.MeanDiffusionKurtosisModel
        FitClass = dipy_msdki.MeanDiffusionKurtosisFit
    else:
        ModelClass = dipy_dki.DiffusionKurtosisModel
        FitClass = dipy_dki.DiffusionKurtosisFit

    # Build clean kwargs for direct DIPY model initialization
    dki_kwargs = kwargs.copy()
    dki_kwargs.pop('n_cpus', None)
    dki_kwargs.pop('nthreads', None)
    dki_kwargs.pop('smoothing_fwhm', None)
    dki_kwargs.pop('grad_nonlin', None)
    dki_kwargs.pop('sub_method', None)
    dki_kwargs['fit_method'] = dki_fit_method
    if dki_kwargs.get('weights_method') is not None or str(fit_method).strip().upper() == 'IRLS':
        dki_kwargs['return_S0_hat'] = True
        dki_kwargs.setdefault('min_signal', 1e-6)

    dkimodel = ModelClass(gtab, **dki_kwargs)

    # Fit
    try:
        # Check for GNL
        if kwargs.get('grad_nonlin'):
            grad_nonlin = Path(kwargs['grad_nonlin'])
            # Clean kwargs for GNL fit function if needed, but it passes model_kwargs to init
            # _execute_gnl_fit splits data then calls model_class(gtab, **model_kwargs).fit(data)

            # For GNL fit, we must pass the correct class.

            # We need to make sure 'grad_nonlin' key is passed?
            # Actually, `_execute_gnl_fit` expects `model_kwargs` to be clean enough for initialization.
            # But we popped 'mean_signal' and 'smoothing_fwhm' so they are gone.
            # We added 'use_msdki'.
            # _dki_worker handles 'use_msdki' but `_execute_gnl_fit` uses `voxel_fit` directly usually?
            # Wait, `_execute_gnl_fit` rotates bvecs and runs.
            # If `_execute_gnl_fit` instantiates `ModelClass`, does it handle `use_msdki`?
            # No, `ModelClass` (DIPY model) doesn't know `use_msdki`.
            # So `model_kwargs` passed to `_execute_gnl_fit` MUST NOT have `use_msdki` if passing `MeanDiffusionKurtosisModel` explicitly.

            gnl_kwargs = dki_kwargs.copy()
            gnl_kwargs.pop('grad_nonlin', None)
            gnl_kwargs = {k:v for k,v in gnl_kwargs.items() if k not in ['n_cpus', 'nthreads']}

            vol_params = _execute_gnl_fit(
                data=data,
                mask=mask,
                gnl_map_path=grad_nonlin,
                bvals=bvals,
                bvecs=bvecs,
                model_class=ModelClass,
                model_kwargs=gnl_kwargs,
                nthreads=nthreads,
                big_delta=big_delta,
                small_delta=small_delta
            )
            dkifit = FitClass(dkimodel, vol_params)

        elif nthreads > 1:
            # Parallel Fit
            worker_kwargs = dki_kwargs.copy()
            worker_kwargs['use_msdki'] = use_msdki
            vol_params = _parallel_fit_driver(
                data,
                mask,
                gtab,
                _dki_worker,
                nthreads,
                worker_kwargs=worker_kwargs
            )

            dkifit = FitClass(dkimodel, vol_params)

        else:
            # Serial Fit
            worker_kwargs = dki_kwargs.copy()
            worker_kwargs['use_msdki'] = use_msdki
            vol_params = _serial_fit_driver(
                data,
                mask,
                gtab,
                _dki_worker,
                worker_kwargs=worker_kwargs
            )
            dkifit = FitClass(dkimodel, vol_params)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"DKI fitting failed: {e}") from e

    output_files = {}
    # Save Outputs
    ent_base = get_entities_from_path(in_path)
    if 'desc' in ent_base: del ent_base['desc']
    ent_base['model'] = 'DKI'

    sidecar = {
        "ModelName": "Diffusion Kurtosis Imaging",
        "FittingSoftware": "DIPY",
        "InputData": in_path.name,
        "FittingMethod": fit_method,
        "ResolvedFittingMethod": dki_fit_method,
        "Metrics": metrics
    }

    for metric in metrics:
        m_norm = metric.strip().lower()
        metric_suffix = m_norm.upper()

        # Create output path
        out_name = build_bids_name({**ent_base, 'suffix': metric_suffix})
        out_path = out_dir / out_name

        saved = False
        if m_norm == 'mk':
            nib.save(nib.Nifti1Image(dkifit.mk(), img.affine), str(out_path))
            saved = True
        elif m_norm == 'ak':
            nib.save(nib.Nifti1Image(dkifit.ak(), img.affine), str(out_path))
            saved = True
        elif m_norm == 'rk':
            nib.save(nib.Nifti1Image(dkifit.rk(), img.affine), str(out_path))
            saved = True
        elif m_norm == 'fa':
            nib.save(nib.Nifti1Image(dkifit.fa, img.affine), str(out_path))
            saved = True
        elif m_norm == 'md':
            nib.save(nib.Nifti1Image(dkifit.md, img.affine), str(out_path))
            saved = True
        elif m_norm == 'ad':
            nib.save(nib.Nifti1Image(dkifit.ad, img.affine), str(out_path))
            saved = True
        elif m_norm == 'rd':
            nib.save(nib.Nifti1Image(dkifit.rd, img.affine), str(out_path))
            saved = True
        elif m_norm == 'kfa':
            nib.save(nib.Nifti1Image(dkifit.kfa, img.affine), str(out_path))
            saved = True

        if saved:
             output_files[m_norm] = out_path
        else:
             print(f"Warning: Unknown DKI metric requested: {metric}")

        # Save sidecar
        sidecar_path = str(out_path).replace('.nii.gz', '.json')
        with open(sidecar_path, 'w') as f:
             json.dump(sidecar, f, indent=4)

    return output_files
