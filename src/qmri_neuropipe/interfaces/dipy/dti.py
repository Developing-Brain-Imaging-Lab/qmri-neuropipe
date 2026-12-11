"""Diffusion tensor imaging (DTI) fit."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...core.types import DWIFile, ImageLike
from ...core.utils import extract_image_path
from .gnl import _execute_gnl_fit, _resolve_iterative_params
from .parallel import (
    _fit_model_params_with_voxel_fallback,
    _parallel_fit_driver,
    _serial_fit_driver,
)
from .tensors import (
    _load_timings,
    _reorient_eigenvectors_to_world,
    _reorient_tensor_matrices_to_world,
    _tensor_matrices_to_fsl_components,
    _tensor_matrices_to_mrtrix_components,
)

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _dti_worker(chunk_id, data_chunk, gtab, kwargs):
    import dipy.reconst.dti as dipy_dti
    fit_method = kwargs.get('fit_method', 'WLLS')

    # Filter kwargs
    fit_kwargs = kwargs.copy()
    fit_kwargs.pop('n_cpus', None)
    fit_kwargs.pop('nthreads', None)
    fit_kwargs.pop('smoothing_fwhm', None)
    fit_kwargs.pop('grad_nonlin', None)
    fit_kwargs.pop('sub_method', None)  # Fix for NLLS/WLLS not accepting sub_method

    # Handle Legacy defaults
    if fit_method != 'RESTORE' and 'return_leverages' not in fit_kwargs:
         fit_kwargs['return_leverages'] = True

    model = dipy_dti.TensorModel(gtab, **fit_kwargs)

    # Reshape to 4D to ensure DIPY handles it as a volume (avoiding 2D broadcasting issues)
    # data_chunk is (N, B)
    n_vox = data_chunk.shape[0]

    if data_chunk.ndim == 1:
        # Unexpected 1D data (e.g. from 4D mask on 4D data)
        # We assume n_vox is 1 and B is the whole length (or vice versa? usually B is the dim)
        # But if it's 1D, we can't reliably know. Better to raise descriptive error or wrap.
        raise ValueError(f"Worker received 1D data chunk (shape {data_chunk.shape}). Expected 2D (N, B). Check mask dimensions.")

    n_vols = data_chunk.shape[1]

    # Reshape to (N, 1, 1, B)
    data_4d = data_chunk.reshape(n_vox, 1, 1, n_vols)

    return _fit_model_params_with_voxel_fallback(
        model,
        data_chunk,
        chunk_id,
        "DTI",
        reshape_4d=True,
    )


def fit_dti(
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
    Fit Diffusion Tensor Imaging (DTI) model using DIPY.

    Parameters
    ----------
    in_file : Path or ImageLike
        Input DWI NIfTI file or ImageLike object.
    out_dir : Path
        Output directory.
    bval_file : Path, optional
        Path to bval file.
    bvec_file : Path, optional
        Path to bvec file.
    mask_file : Path, optional
        Path to brain mask.
    fit_method : str
        Method: "WLLS" (Weighted Linear Least Squares), "OLS" (Ordinary), "NLLS" (Non-Linear), "RESTORE".
    metrics : list
        Metrics to calculate: fa, md, ad, rd, color_fa.
    nthreads : int
        Number of CPUs to use (not currently fully utilized by standard DIPY fit, but reserved for future parallelization).
    Delta_file: Path, optional
        Path to Big Delta timings.
    delta_file: Path, optional
        Path to small delta timings.
    """
    if metrics is None:
        metrics = ["fa", "md", "ad", "rd", "color_fa", "evals", "evecs"]
    import dipy.reconst.dti as dipy_dti
    from dipy.core.gradients import gradient_table
    from dipy.io.gradients import read_bvals_bvecs
    from qmri_neuropipe.io.bids import build_bids_name, get_entities_from_path

    # Resolve iterative parameters if needed
    _resolve_iterative_params(fit_method, kwargs)

    # Read data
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

    # Read mask
    if mask_file and mask_file.exists():
        mask = nib.load(str(mask_file)).get_fdata().astype(bool)
    else:
        # Create full mask if none provided
        mask = np.ones(data.shape[:3], dtype=bool)

    # Initialize Model for metadata or serial fallback
    dti_kwargs = kwargs.copy()
    # Remove pipeline-only keys before creating DIPY model; these may be
    # forwarded into low-level fit methods and trigger unexpected kwarg errors.
    dti_kwargs.pop('grad_nonlin', None)
    dti_kwargs.pop('nthreads', None)
    dti_kwargs.pop('n_cpus', None)
    dti_kwargs.pop('smoothing_fwhm', None)
    dti_kwargs.pop('sub_method', None)

    if fit_method != 'RESTORE' and 'return_leverages' not in dti_kwargs:
         dti_kwargs['return_leverages'] = True

    dti_model = dipy_dti.TensorModel(gtab, fit_method=fit_method, **dti_kwargs)

    # Convert grad_nonlin path to Path if str
    if kwargs.get('grad_nonlin'):
         grad_nonlin = Path(kwargs['grad_nonlin'])
    else:
         grad_nonlin = None

    # Fit
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)

            if grad_nonlin:
                 # GNL Correction Voxel-wise Fit

                 # Prepare model kwargs
                 model_kwargs = {
                     'fit_method': fit_method
                 }
                 if fit_method != 'RESTORE':
                     model_kwargs['return_leverages'] = True
                 else:
                     model_kwargs['sigma'] = None # or None

                 vol_params = _execute_gnl_fit(
                    data=data,
                    mask=mask,
                    gnl_map_path=grad_nonlin,
                    bvals=bvals,
                    bvecs=bvecs,
                    model_class=dipy_dti.TensorModel,
                    model_kwargs=model_kwargs,
                    nthreads=nthreads,
                    big_delta=big_delta,
                    small_delta=small_delta
                 )

                 dti_fit = dipy_dti.TensorFit(dti_model, vol_params)

            elif nthreads > 1:
                # Parallel Fit using Unified Driver
                worker_kwargs = kwargs.copy()
                worker_kwargs['fit_method'] = fit_method

                if fit_method != 'RESTORE' and 'return_leverages' not in worker_kwargs:
                     worker_kwargs['return_leverages'] = True

                vol_params = _parallel_fit_driver(
                    data,
                    mask,
                    gtab,
                    _dti_worker,
                    nthreads,
                    worker_kwargs=worker_kwargs
                )

                dti_fit = dipy_dti.TensorFit(dti_model, vol_params)

            else:
                 worker_kwargs = kwargs.copy()
                 worker_kwargs['fit_method'] = fit_method
                 if fit_method != 'RESTORE' and 'return_leverages' not in worker_kwargs:
                     worker_kwargs['return_leverages'] = True
                 vol_params = _serial_fit_driver(
                    data,
                    mask,
                    gtab,
                    _dti_worker,
                    worker_kwargs=worker_kwargs
                 )
                 dti_fit = dipy_dti.TensorFit(dti_model, vol_params)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"DTI fitting failed: {e}") from e


    # Save Outputs
    output_files = {}
    ent_base = get_entities_from_path(in_path)
    if 'desc' in ent_base: del ent_base['desc']
    ent_base['model'] = 'DTI'

    sidecar = {
        "ModelName": "Diffusion Tensor Imaging",
        "FittingSoftware": "DIPY",
        "InputData": in_path.name,
        "FittingMethod": fit_method,
        "Metrics": metrics
    }

    def _write_sidecar(path: Path, output_metric: str, extras: dict[str, Any] | None = None) -> None:
        payload = dict(sidecar)
        payload["OutputMetric"] = output_metric
        if extras:
            payload.update(extras)
        sidecar_path = str(path).replace('.nii.gz', '.json')
        with open(sidecar_path, 'w') as f:
            json.dump(payload, f, indent=4)

    tensor_matrices = np.asarray(dti_fit.quadratic_form, dtype=np.float32)
    tensor_matrices_world = _reorient_tensor_matrices_to_world(tensor_matrices, img.affine).astype(np.float32)
    evecs_world = _reorient_eigenvectors_to_world(np.asarray(dti_fit.evecs, dtype=np.float32), img.affine).astype(np.float32)
    evals = np.asarray(dti_fit.evals, dtype=np.float32)
    metrics_norm = {metric.strip().lower() for metric in metrics}

    for metric in metrics:
        m_norm = metric.strip().lower()
        metric_suffix = m_norm.upper()
        if m_norm == 'color_fa': metric_suffix = 'DECFA'

        # Build path
        out_name = build_bids_name({**ent_base, 'suffix': metric_suffix})
        out_path = out_dir / out_name

        saved = False
        if m_norm == 'fa':
            nib.save(nib.Nifti1Image(dti_fit.fa, img.affine), str(out_path))
            saved = True
        elif m_norm == 'md':
            nib.save(nib.Nifti1Image(dti_fit.md, img.affine), str(out_path))
            saved = True
        elif m_norm == 'ad':
            nib.save(nib.Nifti1Image(dti_fit.ad, img.affine), str(out_path))
            saved = True
        elif m_norm == 'rd':
            nib.save(nib.Nifti1Image(dti_fit.rd, img.affine), str(out_path))
            saved = True
        elif m_norm == 'color_fa':
            nib.save(nib.Nifti1Image(dti_fit.color_fa, img.affine), str(out_path))
            saved = True
        elif m_norm == 'evals':
             nib.save(nib.Nifti1Image(evals, img.affine), str(out_path))
             saved = True
        elif m_norm == 'evecs':
             nib.save(nib.Nifti1Image(evecs_world, img.affine), str(out_path))
             saved = True
        elif m_norm == 'l1':
             nib.save(nib.Nifti1Image(evals[..., 0], img.affine), str(out_path))
             saved = True
        elif m_norm == 'l2':
             nib.save(nib.Nifti1Image(evals[..., 1], img.affine), str(out_path))
             saved = True
        elif m_norm == 'l3':
             nib.save(nib.Nifti1Image(evals[..., 2], img.affine), str(out_path))
             saved = True
        elif m_norm == 'v1':
             nib.save(nib.Nifti1Image(evecs_world[..., 0, :], img.affine), str(out_path))
             saved = True
        elif m_norm == 'v2':
             nib.save(nib.Nifti1Image(evecs_world[..., 1, :], img.affine), str(out_path))
             saved = True
        elif m_norm == 'v3':
             nib.save(nib.Nifti1Image(evecs_world[..., 2, :], img.affine), str(out_path))
             saved = True

        if saved:
             output_files[m_norm] = out_path
             _write_sidecar(
                 out_path,
                 metric_suffix,
                 extras={"VectorConvention": "world"} if m_norm in {'evecs', 'v1', 'v2', 'v3'} else None,
             )
        elif m_norm not in ['tensor', 'tensor_fsl', 'tensor_mrtrix']:
             # Tensors are handled separately below, don't warn for them
             print(f"Warning: Unknown or unhandled DTI metric requested: {metric}")

    # Handle explicit tensor outputs if requested
    tensor_fsl = _tensor_matrices_to_fsl_components(tensor_matrices)
    tensor_mrtrix = _tensor_matrices_to_mrtrix_components(tensor_matrices_world)

    if "tensor" in metrics_norm:
        out_path = out_dir / build_bids_name({**ent_base, 'suffix': 'tensor'})
        nib.save(nib.Nifti1Image(tensor_fsl, img.affine), str(out_path))
        output_files['tensor'] = out_path
        _write_sidecar(out_path, "tensor", extras={"TensorConvention": "FSL", "TensorBasis": "voxel"})

    if "tensor_fsl" in metrics_norm:
        out_path = out_dir / build_bids_name({**ent_base, 'suffix': 'tensorFSL'})
        nib.save(nib.Nifti1Image(tensor_fsl, img.affine), str(out_path))
        output_files['tensor_fsl'] = out_path
        _write_sidecar(out_path, "tensorFSL", extras={"TensorConvention": "FSL", "TensorBasis": "voxel"})

    if "tensor_mrtrix" in metrics_norm:
        out_path = out_dir / build_bids_name({**ent_base, 'suffix': 'tensorMRTRIX'})
        nib.save(nib.Nifti1Image(tensor_mrtrix, img.affine), str(out_path))
        output_files['tensor_mrtrix'] = out_path
        _write_sidecar(out_path, "tensorMRTRIX", extras={"TensorConvention": "MRtrix", "TensorBasis": "world"})

    return output_files
