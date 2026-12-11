"""Free-water-eliminated DTI fit."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib

from ...core.types import DWIFile, ImageLike
from ...core.utils import extract_image_path
from .gnl import _execute_gnl_fit
from .parallel import (
    _fit_model_params_with_voxel_fallback,
    _parallel_fit_driver,
    _serial_fit_driver,
)

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _fwe_dti_worker(chunk_id, data_chunk, gtab, kwargs):
    import dipy.reconst.fwdti as fwdti
    fit_method = kwargs.get('fit_method', 'NLLS') # Default to NLLS for FWE

    # Filter out pipeline-specific kwargs
    fwe_kwargs = kwargs.copy()
    fwe_kwargs.pop('fit_method', None)
    fwe_kwargs.pop('n_cpus', None)
    fwe_kwargs.pop('nthreads', None)
    fwe_kwargs.pop('smoothing_fwhm', None)
    fwe_kwargs.pop('grad_nonlin', None)
    fwe_kwargs.pop('sub_method', None)

    model = fwdti.FreeWaterTensorModel(gtab, fit_method=fit_method, **fwe_kwargs)

    return _fit_model_params_with_voxel_fallback(
        model,
        data_chunk,
        chunk_id,
        "FWE-DTI",
    )


def fit_fwe_dti(
    in_file: Path | ImageLike,
    out_dir: Path,
    bval_file: Path | None = None,
    bvec_file: Path | None = None,
    mask_file: Path | None = None,
    fit_method: str = "NLLS",
    metrics: list[str] | None = None,
    nthreads: int = 1,
    **kwargs
) -> dict[str, Path]:
    """
    Fit Free-Water Elimination DTI (FWE-DTI) model using DIPY.
    """
    if metrics is None:
        metrics = ["fa", "md", "ad", "rd", "f"]
    import dipy.reconst.fwdti as fwdti
    from dipy.core.gradients import gradient_table
    from dipy.io.gradients import read_bvals_bvecs
    from qmri_neuropipe.io.bids import build_bids_name, get_entities_from_path

    in_path = extract_image_path(in_file)
    img = nib.load(str(in_path))
    data = img.get_fdata()

    if bval_file is None or bvec_file is None:
        if isinstance(in_file, DWIFile):
            bval_file = bval_file or in_file.bval
            bvec_file = bvec_file or in_file.bvec

    if not bval_file or not bvec_file:
         raise ValueError("Gradient files (bval/bvec) are required.")

    bvals, bvecs = read_bvals_bvecs(str(bval_file), str(bvec_file))
    gtab = gradient_table(bvals, bvecs=bvecs)

    if mask_file and mask_file.exists():
        mask = nib.load(str(mask_file)).get_fdata().astype(bool)
    else:
        mask = None

    fwe_kwargs = kwargs.copy()
    fwe_kwargs.pop('n_cpus', None)
    fwe_kwargs.pop('nthreads', None)
    fwe_kwargs.pop('smoothing_fwhm', None)
    fwe_kwargs.pop('grad_nonlin', None)
    fwe_kwargs.pop('sub_method', None)

    fwe_model = fwdti.FreeWaterTensorModel(gtab, fit_method=fit_method, **fwe_kwargs)

    try:
        if kwargs.get('grad_nonlin'):
            grad_nonlin = Path(kwargs['grad_nonlin'])
            # Reuse cleaned kwargs for voxel-wise model construction
            model_kwargs = fwe_kwargs.copy()
            model_kwargs['fit_method'] = fit_method

            vol_params = _execute_gnl_fit(
                data=data,
                mask=mask,
                gnl_map_path=grad_nonlin,
                bvals=bvals,
                bvecs=bvecs,
                model_class=fwdti.FreeWaterTensorModel,
                model_kwargs=model_kwargs,
                nthreads=nthreads
            )
            fwe_fit = fwdti.FreeWaterTensorFit(fwe_model, vol_params)

        elif nthreads > 1:
            worker_kwargs = fwe_kwargs.copy()
            worker_kwargs['fit_method'] = fit_method
            vol_params = _parallel_fit_driver(
                data,
                mask,
                gtab,
                _fwe_dti_worker,
                nthreads,
                worker_kwargs=worker_kwargs
            )
            fwe_fit = fwdti.FreeWaterTensorFit(fwe_model, vol_params)
        else:
            worker_kwargs = fwe_kwargs.copy()
            worker_kwargs['fit_method'] = fit_method
            vol_params = _serial_fit_driver(
                data,
                mask,
                gtab,
                _fwe_dti_worker,
                worker_kwargs=worker_kwargs
            )
            fwe_fit = fwdti.FreeWaterTensorFit(fwe_model, vol_params)

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"FWE-DTI fitting failed: {e}") from e

    # Save Outputs
    output_files = {}
    ent_base = get_entities_from_path(in_path)
    if 'desc' in ent_base: del ent_base['desc']
    ent_base['model'] = 'FWDTI'

    sidecar = {
        "ModelName": "Free-Water Elimination DTI",
        "FittingSoftware": "DIPY",
        "InputData": in_path.name,
        "FittingMethod": fit_method,
        "Metrics": metrics
    }

    for metric in metrics:
        metric_suffix = metric.upper()
        if metric == 'f': metric_suffix = 'F' # Free Water Fraction

        out_name = build_bids_name({**ent_base, 'suffix': metric_suffix})
        out_path = out_dir / out_name

        # Extract metric
        val = None
        if metric == 'fa': val = fwe_fit.fa
        elif metric == 'md': val = fwe_fit.md
        elif metric == 'ad': val = fwe_fit.ad
        elif metric == 'rd': val = fwe_fit.rd
        elif metric == 'f': val = fwe_fit.f
        elif metric == 'prediction': val = fwe_fit.predict(gtab, S0=1.) # Optional?

        if val is not None:
             nib.save(nib.Nifti1Image(val, img.affine), str(out_path))
             output_files[metric] = out_path

             sidecar_path = str(out_path).replace('.nii.gz', '.json')
             with open(sidecar_path, 'w') as f:
                 json.dump(sidecar, f, indent=4)

    return output_files
