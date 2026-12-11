"""MAP-MRI fit."""

from __future__ import annotations

import json
import logging
import warnings
from pathlib import Path

import nibabel as nib
import numpy as np

from ...core.types import DWIFile, ImageLike
from ...core.utils import extract_image_path
from .gnl import _execute_gnl_fit
from .mapmri_metrics import (
    _MAPMRI_METRIC_ALIASES,
    _mapmri_metric_suffix,
    _mapmri_peaks_from_fit,
    _normalize_mapmri_metrics,
)
from .parallel import _parallel_fit_driver, _serial_fit_driver
from .tensors import _load_timings

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _mapmri_worker(chunk_id, data_chunk, gtab, kwargs):

    import numpy as np

    import dipy.reconst.mapmri as mapmri
    warnings.filterwarnings("ignore", message=".*Solution may be inaccurate.*", category=UserWarning)

    fit_kwargs = kwargs.copy()
    fit_kwargs.pop('n_cpus', None)
    fit_kwargs.pop('nthreads', None)
    fit_kwargs.pop('smoothing_fwhm', None)
    fit_kwargs.pop('grad_nonlin', None)

    # Check if metrics requested
    metrics = fit_kwargs.pop('metrics', None)
    peak_npeaks = int(fit_kwargs.pop('peak_npeaks', 3))
    peak_relative_threshold = float(fit_kwargs.pop('peak_relative_threshold', 0.5))
    peak_min_separation_angle = float(fit_kwargs.pop('peak_min_separation_angle', 25.0))

    model = mapmri.MapmriModel(gtab, **fit_kwargs)

    if metrics:
        failed = 0
        rows = []
        for vox_data in data_chunk:
            try:
                if not np.all(np.isfinite(vox_data)) or np.all(vox_data <= 0):
                    raise ValueError("invalid MAPMRI signal vector")

                fit = model.fit(vox_data[None, :])
                row = []
                for m in metrics:
                    if m == 'rtop': val = fit.rtop()
                    elif m == 'rtap': val = fit.rtap()
                    elif m == 'rtpp': val = fit.rtpp()
                    elif m == 'qiv': val = fit.qiv()
                    elif m == 'msd': val = fit.msd()
                    elif m == 'ng': val = fit.ng()
                    elif m == 'peaks':
                        val = _mapmri_peaks_from_fit(
                            fit,
                            n_peaks=peak_npeaks,
                            relative_peak_threshold=peak_relative_threshold,
                            min_separation_angle=peak_min_separation_angle,
                        )[0]
                    elif m == 'ng_par': val = fit.ng_parallel()
                    elif m == 'ng_perp': val = fit.ng_perpendicular()
                    else: val = np.nan

                    val = np.asarray(val)
                    if val.size == 1:
                        row.append(val.item())
                    else:
                        row.append(val.reshape(-1))
            except Exception:
                failed += 1
                row = []
                for m in metrics:
                    if m == 'peaks':
                        row.append(np.full(peak_npeaks * 3, np.nan, dtype=np.float32))
                    else:
                        row.append(np.nan)

            if len(row) == 1:
                rows.append(row[0])
            else:
                rows.append(row)

        if failed:
            print(f"  - WARNING: MAPMRI worker {chunk_id} failed on {failed}/{data_chunk.shape[0]} voxels; writing NaN for those voxels.")
        return np.asarray(rows)

    fit = model.fit(data_chunk)

    if hasattr(fit, 'mapmri_params'):
        return fit.mapmri_params
    if hasattr(fit, 'mapmri_coeffs'):
        return fit.mapmri_coeffs
    if hasattr(fit, 'mapmri_coeff'):
        return fit.mapmri_coeff
    return fit.model_params


def fit_mapmri(
    in_file: Path | ImageLike,
    out_dir: Path,
    bval_file: Path | None = None,
    bvec_file: Path | None = None,
    mask_file: Path | None = None,
    laplacian: bool = True,
    positivity: bool = True,
    global_constraints: bool = False,
    metrics: list[str] | None = None,
    nthreads: int = 1,
    Delta_file: Path | None = None,
    delta_file: Path | None = None,
    **kwargs
) -> dict[str, Path]:
    """
    Fit MAP-MRI model.
    """
    if metrics is None:
        metrics = ["rtop", "rtap", "rtpp", "qiv", "msd", "ng"]
    import dipy.reconst.mapmri as mapmri
    from dipy.core.gradients import gradient_table
    from dipy.io.gradients import read_bvals_bvecs
    from qmri_neuropipe.io.bids import build_bids_name, get_entities_from_path

    in_path = extract_image_path(in_file)
    img = nib.load(str(in_path))
    data = img.get_fdata()
    metrics = _normalize_mapmri_metrics(metrics)
    if not metrics:
        metrics = ["rtop", "rtap", "rtpp", "qiv", "msd", "ng"]
    scalar_metrics = [metric for metric in metrics if metric != 'peaks']
    peaks_requested = 'peaks' in metrics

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
        sigma = float(smoothing_fwhm) / 2.3548200450309493
        print(f"  - Applying Gaussian smoothing (FWHM={smoothing_fwhm}mm, sigma={sigma:.2f})")
        scipy.ndimage.gaussian_filter(data, sigma=[sigma, sigma, sigma, 0], output=data)

    if mask_file and mask_file.exists():
        mask = nib.load(str(mask_file)).get_fdata().astype(bool)
    else:
        mask = None

    # Prepare MapmriModel kwargs
    map_kwargs = kwargs.copy()
    # Map explicit function args to model init args
    map_kwargs.setdefault('laplacian_regularization', laplacian)
    map_kwargs.setdefault('positivity_constraint', positivity)
    map_kwargs.setdefault('global_constraints', global_constraints)
    peak_npeaks = int(map_kwargs.pop('peak_npeaks', 3))
    peak_relative_threshold = float(map_kwargs.pop('peak_relative_threshold', 0.5))
    peak_min_separation_angle = float(map_kwargs.pop('peak_min_separation_angle', 25.0))

    # Extract GNL path and remove from kwargs passed to Model
    if 'grad_nonlin' in map_kwargs:
        grad_nonlin_path = map_kwargs.pop('grad_nonlin')
        if grad_nonlin_path:
             grad_nonlin = Path(grad_nonlin_path)
        else:
             grad_nonlin = None
    else:
        grad_nonlin = None

    final_data = None
    mapfit = None
    peak_data = None
    map_model_kwargs = dict(map_kwargs)

    try:
        if scalar_metrics:
            scalar_kwargs = dict(map_model_kwargs)
            scalar_kwargs['metrics'] = scalar_metrics

            if grad_nonlin:
                 print(f"  - applying Gradient Nonlinearity Correction (voxel-wise)...")

                 final_data = _execute_gnl_fit(
                    data=data,
                    mask=mask,
                    gnl_map_path=grad_nonlin,
                    bvals=bvals,
                    bvecs=bvecs,
                    model_class=mapmri.MapmriModel,
                    model_kwargs=scalar_kwargs,
                    nthreads=nthreads,
                    big_delta=big_delta,
                    small_delta=small_delta
                 )
            elif nthreads > 1:
                 final_data = _parallel_fit_driver(
                    data,
                    mask,
                    gtab,
                    _mapmri_worker,
                    nthreads,
                    worker_kwargs=scalar_kwargs
                 )
            else:
                 final_data = _serial_fit_driver(
                    data,
                    mask,
                    gtab,
                    _mapmri_worker,
                    worker_kwargs=scalar_kwargs
                 )

        if peaks_requested:
            peak_kwargs = dict(map_model_kwargs)
            peak_kwargs['metrics'] = ['peaks']
            peak_kwargs['peak_npeaks'] = peak_npeaks
            peak_kwargs['peak_relative_threshold'] = peak_relative_threshold
            peak_kwargs['peak_min_separation_angle'] = peak_min_separation_angle

            if grad_nonlin:
                peak_data = _execute_gnl_fit(
                    data=data,
                    mask=mask,
                    gnl_map_path=grad_nonlin,
                    bvals=bvals,
                    bvecs=bvecs,
                    model_class=mapmri.MapmriModel,
                    model_kwargs=peak_kwargs,
                    nthreads=nthreads,
                    big_delta=big_delta,
                    small_delta=small_delta
                )
            elif nthreads > 1:
                peak_data = _parallel_fit_driver(
                    data,
                    mask,
                    gtab,
                    _mapmri_worker,
                    nthreads,
                    worker_kwargs=peak_kwargs
                )
            else:
                peak_data = _serial_fit_driver(
                    data,
                    mask,
                    gtab,
                    _mapmri_worker,
                    worker_kwargs=peak_kwargs
                )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise RuntimeError(f"MAPMRI fitting failed: {e}") from e

    output_files = {}
    # Save Outputs
    ent_base = get_entities_from_path(in_path)
    if 'desc' in ent_base: del ent_base['desc']
    ent_base['model'] = 'MAPMRI'

    sidecar = {
        "ModelName": "Mean Apparent Propagator MRI",
        "FittingSoftware": "DIPY",
        "InputData": in_path.name,
        "FittingParameters": {
             "laplacian": laplacian,
             "positivity": positivity,
             "global_constraints": global_constraints,
             "peak_npeaks": peak_npeaks,
             "peak_relative_threshold": peak_relative_threshold,
             "peak_min_separation_angle": peak_min_separation_angle,
        },
        "Metrics": metrics
    }

    # Handling Outputs
    for i, metric in enumerate(scalar_metrics):
        metric_lower = _MAPMRI_METRIC_ALIASES.get(metric.lower(), metric.lower())
        metric_suffix = _mapmri_metric_suffix(metric_lower)
        out_name = build_bids_name({**ent_base, 'suffix': metric_suffix})
        out_path = out_dir / out_name

        val = None
        if final_data is not None:
             # Data is in final_data (vol_params)
             if final_data.ndim == 4:
                  val = final_data[..., i]
             else:
                  # Should not happen with current driver but for safety
                  val = final_data
        else:
             # Using MapmriFit object methods (Serial path)
             if metric_lower == 'rtop': val = mapfit.rtop()
             elif metric_lower == 'rtap': val = mapfit.rtap()
             elif metric_lower == 'rtpp': val = mapfit.rtpp()
             elif metric_lower == 'qiv': val = mapfit.qiv()
             elif metric_lower == 'msd': val = mapfit.msd()
             elif metric_lower == 'ng': val = mapfit.ng()
             elif metric_lower == 'ng_par': val = mapfit.ng_parallel()
             elif metric_lower == 'ng_perp': val = mapfit.ng_perpendicular()

        if val is not None:
             nib.save(nib.Nifti1Image(val, img.affine), str(out_path))
             output_files[metric_lower] = out_path

             sidecar_path = str(out_path).replace('.nii.gz', '.json')
             with open(sidecar_path, 'w') as f:
                  json.dump(sidecar, f, indent=4)

    if peaks_requested and peak_data is not None:
         peak_suffix = _mapmri_metric_suffix('peaks')
         peak_name = build_bids_name({**ent_base, 'suffix': peak_suffix})
         peak_path = out_dir / peak_name
         nib.save(nib.Nifti1Image(np.asarray(peak_data, dtype=np.float32), img.affine), str(peak_path))
         output_files['peaks'] = peak_path

         peak_sidecar = dict(sidecar)
         peak_sidecar["OutputMetric"] = "peaks"
         peak_sidecar["PeakComponents"] = [
             "peak1_x", "peak1_y", "peak1_z",
             "peak2_x", "peak2_y", "peak2_z",
             "peak3_x", "peak3_y", "peak3_z",
         ][:peak_npeaks * 3]
         with open(str(peak_path).replace('.nii.gz', '.json'), 'w') as f:
              json.dump(peak_sidecar, f, indent=4)

    return output_files
