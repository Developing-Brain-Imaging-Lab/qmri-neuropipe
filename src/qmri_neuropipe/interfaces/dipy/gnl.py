"""Gradient-nonlinearity-aware fitting (per-voxel b-matrices) and iterative-fit parameters."""

from __future__ import annotations

import logging
import multiprocessing
import warnings

import nibabel as nib
import numpy as np

from .mapmri_metrics import _mapmri_peaks_from_fit
from .parallel import _default_model_param_shape, _global_driver_wrapper

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def _gnl_worker_func(chunk_id, chunk_data, _, kwargs):
    """
    Generic worker for voxel-wise fitting with varying gradient tables (GNL).
    """

    from dipy.core.gradients import gradient_table

    # Suppress RuntimeWarnings (e.g. overflow in exp) common in DKI fits on noisy data
    warnings.simplefilter("ignore", RuntimeWarning)
    # Suppress cvxpy warnings in GNL fits (MAPMRI)
    warnings.filterwarnings("ignore", message=".*Solution may be inaccurate.*", category=UserWarning)

    # Unpack kwargs
    gnl_chunk = kwargs['gnl_chunk'] # (N, ...)
    bvals = kwargs['bvals']
    bvecs = kwargs['bvecs'] # (N_gradients, 3)
    big_delta = kwargs.get('big_delta')
    small_delta = kwargs.get('small_delta')
    model_class = kwargs['model_class']
    # Copy model_kwargs so we can safely modify
    full_kwargs = kwargs.get('model_kwargs', {}).copy()
    # These are pipeline/driver controls, not DIPY model constructor kwargs.
    for key in ('n_cpus', 'nthreads', 'smoothing_fwhm', 'grad_nonlin', 'sub_method'):
        full_kwargs.pop(key, None)
    metrics = full_kwargs.pop('metrics', None)
    peak_npeaks = int(full_kwargs.pop('peak_npeaks', 3))
    peak_relative_threshold = float(full_kwargs.pop('peak_relative_threshold', 0.5))
    peak_min_separation_angle = float(full_kwargs.pop('peak_min_separation_angle', 25.0))

    res_params = []
    pending_failed = 0
    param_shape = None
    failed = 0

    for i in range(chunk_data.shape[0]):
        vox_data = chunk_data[i]
        vox_gnl = gnl_chunk[i]

        # Reshape GNL tensor to 3x3 if needed
        # It handles flattened 9-element arrays or 3x3 matrices
        if vox_gnl.size == 9:
            rot_mat = vox_gnl.reshape(3, 3)
        elif vox_gnl.shape == (3,3):
            rot_mat = vox_gnl
        else:
            # Fallback or error assumption
            rot_mat = vox_gnl.reshape(3,3)

        # Rotate bvecs: bvecs_new = bvecs @ R.T
        rot_bvecs = np.dot(bvecs, rot_mat.T)

        # Recalculate b-values and normalize b-vectors to satisfy Gtab requirements
        # Effective b-value scales with square of gradient amplitude change
        norms = np.linalg.norm(rot_bvecs, axis=1)
        new_bvals = bvals * (norms ** 2)

        # Normalize bvecs (handle zero norms safely, though unlikely for non-b0)
        safe_norms = norms.copy()
        safe_norms[safe_norms == 0] = 1.0
        new_bvecs = rot_bvecs / safe_norms[:, None]

        # Create new gradient table
        # Optimized: minimal check
        vox_gtab = gradient_table(new_bvals, bvecs=new_bvecs, big_delta=big_delta, small_delta=small_delta, b0_threshold=kwargs.get('b0_threshold', 50))

        # Instantiate model with compatibility guards for iterative DTI/DKI only.
        model_name = model_class.__name__
        supports_iterative_guards = model_name in {
            'TensorModel',
            'DiffusionKurtosisModel',
            'MeanDiffusionKurtosisModel',
        }
        if supports_iterative_guards and 'min_signal' not in full_kwargs:
             full_kwargs['min_signal'] = 1e-6
        if supports_iterative_guards and 'return_S0_hat' not in full_kwargs:
             full_kwargs['return_S0_hat'] = True

        model = model_class(vox_gtab, **full_kwargs)

        # Fit
        # Force 2D input (1, N_grads) to avoid indexing errors in some DIPY models (e.g. DKI iterative fit)
        # when processing single voxels.
        try:
            if model_name == 'MapmriModel' and (not np.all(np.isfinite(vox_data)) or np.all(vox_data <= 0)):
                raise ValueError("invalid MAPMRI signal vector")
            fit = model.fit(vox_data[None, :])
        except Exception:
            failed += 1
            if model_name != 'MapmriModel' and metrics:
                raise

            if metrics:
                failed_row = []
                for m in metrics:
                     if m == 'peaks':
                         failed_row.append(np.full(peak_npeaks * 3, np.nan, dtype=np.float32))
                     else:
                         failed_row.append(np.nan)

                if len(failed_row) == 1 and np.asarray(failed_row[0]).ndim > 0:
                    res_params.append(np.asarray(failed_row[0]))
                else:
                    res_params.append(failed_row)
            else:
                if param_shape is None:
                    pending_failed += 1
                else:
                    res_params.append(np.full(param_shape, np.nan, dtype=np.float32))
            continue

        # Check if Metrics requested
        # metrics extracted earlier


        if metrics:
            # We assume the fit object has methods corresponding to metric names
            m_res = []
            for m in metrics:
                 # Standardize lookup
                 if m == 'rtop' and hasattr(fit, 'rtop'): val = fit.rtop()
                 elif m == 'rtap' and hasattr(fit, 'rtap'): val = fit.rtap()
                 elif m == 'rtpp' and hasattr(fit, 'rtpp'): val = fit.rtpp()
                 elif m == 'qiv' and hasattr(fit, 'qiv'): val = fit.qiv()
                 elif m == 'msd' and hasattr(fit, 'msd'): val = fit.msd()
                 elif m == 'ng' and hasattr(fit, 'ng'): val = fit.ng()
                 elif m == 'peaks': val = _mapmri_peaks_from_fit(
                     fit,
                     n_peaks=peak_npeaks,
                     relative_peak_threshold=peak_relative_threshold,
                     min_separation_angle=peak_min_separation_angle,
                 )[0]
                 elif m == 'ng_par' and hasattr(fit, 'ng_parallel'): val = fit.ng_parallel()
                 elif m == 'ng_perp' and hasattr(fit, 'ng_perpendicular'): val = fit.ng_perpendicular()
                 elif hasattr(fit, m): val = getattr(fit, m) # generic property?
                 else: val = 0.0 # Nan?

                 # Unwrap if array (since we passed batch of 1)
                 if isinstance(val, (np.ndarray, list)) and np.size(val) == 1:
                     val = np.array(val).item()

                 m_res.append(val)
            if len(m_res) == 1 and np.asarray(m_res[0]).ndim > 0:
                res_params.append(np.asarray(m_res[0]))
            else:
                res_params.append(m_res)
        else:
            # Collect parameters
            # Most models stick params in model_params
            if hasattr(fit, 'mapmri_params'):
                 res = fit.mapmri_params
            elif hasattr(fit, 'mapmri_coeffs'):
                 res = fit.mapmri_coeffs
            elif hasattr(fit, 'mapmri_coeff'):
                 res = fit.mapmri_coeff
            elif hasattr(fit, 'model_params'):
                 res = fit.model_params
            else:
                 # Fallback
                 raise AttributeError(f"Fit object {type(fit)} has neither 'model_params' nor 'mapmri_params' nor 'mapmri_coeff'.")

            # Unwrap (1, P) -> (P,)
            if hasattr(res, 'ndim') and res.ndim > 1 and res.shape[0] == 1:
                res = res[0]

            res = np.asarray(res)
            if param_shape is None:
                param_shape = res.shape
                res_params.extend(np.full(param_shape, np.nan, dtype=np.float32) for _ in range(pending_failed))
                pending_failed = 0
            res_params.append(res)

    if pending_failed:
        param_shape = _default_model_param_shape(model_class.__name__)
        if param_shape is None:
            raise RuntimeError(f"{model_class.__name__} GNL worker {chunk_id} could not fit any voxels in its chunk.")
        res_params.extend(np.full(param_shape, np.nan, dtype=np.float32) for _ in range(pending_failed))
    if failed:
        print(f"  - WARNING: {model_class.__name__} GNL worker {chunk_id} failed on {failed}/{chunk_data.shape[0]} voxels; writing NaN for those voxels.")

    return np.array(res_params)


def _execute_gnl_fit(data, mask, gnl_map_path, bvals, bvecs, model_class, model_kwargs, nthreads=1, big_delta=None, small_delta=None):
    """
    Driver to execute GNL-corrected fitting.
    """

    # 1. Load Map
    gnl_img = nib.load(str(gnl_map_path))
    gnl_data = gnl_img.get_fdata()

    if gnl_data.shape[:3] != data.shape[:3]:
        raise RuntimeError(f"GNL map dimensions {gnl_data.shape} do not match data {data.shape}")

    # 2. Flatten data
    if mask is None:
        mask = np.ones(data.shape[:3], dtype=bool)

    data_flat = data[mask]
    gnl_flat = gnl_data[mask]

    n_samples = data_flat.shape[0]
    if n_samples == 0:
        raise ValueError("No voxels in mask.")

    # 3. Parallelize
    if nthreads > 1:
        chunks_data = np.array_split(data_flat, nthreads)
        chunks_gnl = np.array_split(gnl_flat, nthreads)

        pool_args = []
        for i in range(nthreads):
            if chunks_data[i].size == 0: continue
            kw = {
                'gnl_chunk': chunks_gnl[i],
                'bvals': bvals,
                'bvecs': bvecs,
                'big_delta': big_delta,
                'small_delta': small_delta,
                'model_class': model_class,
                'model_kwargs': model_kwargs,
                'b0_threshold': model_kwargs.get('b0_threshold', 50)
            }
            # Use global generic wrapper
            pool_args.append((i, chunks_data[i], None, _gnl_worker_func, kw))

        try:
            ctx = multiprocessing.get_context('spawn')
        except ValueError:
            ctx = multiprocessing.get_context('fork')

        with ctx.Pool(processes=nthreads) as pool:
            res_list = pool.map(_global_driver_wrapper, pool_args)

        all_params = np.concatenate(res_list, axis=0) if res_list else np.array([])

    else:
        # Serial
        kw = {
            'gnl_chunk': gnl_flat,
            'bvals': bvals,
            'bvecs': bvecs,
            'big_delta': big_delta,
            'small_delta': small_delta,
            'model_class': model_class,
            'model_kwargs': model_kwargs,
            'b0_threshold': model_kwargs.get('b0_threshold', 50)
        }
        all_params = _gnl_worker_func(0, data_flat, None, kw)

    # 4. Map back to volume
    if all_params.size > 0:
        param_shape = all_params.shape[1:]
        out_shape = data.shape[:3] + param_shape
        vol_params = np.zeros(out_shape, dtype=all_params.dtype)
        vol_params[mask] = all_params
        return vol_params
    else:
        raise RuntimeError("GNL Fit resulted in empty parameters.")


def _resolve_iterative_params(fit_method, kwargs):
    """
    Resolve parameters for iterative fitting (IRLS).
    Ensures 'weights_method' is a callable and 'fit_type' is set.
    """
    if fit_method not in ['IRLS']:
        return

    # Extract optional cutoff (z-score threshold) - remove from kwargs as Model init doesn't take it
    cutoff = kwargs.pop('weights_cutoff', None)

    # 1. Resolve weights_method
    weights_method = kwargs.get('weights_method')

    try:
        from functools import partial

        import dipy.reconst.weights_method as wm

        # If using IRLS, weights_method is mandatory. Default if missing.
        if weights_method is None:
            kwargs['weights_method'] = wm.weights_method_wls_m_est

        elif isinstance(weights_method, str):
            w_str = weights_method.lower()
            if w_str in ['gm', 'geman-mcclure']:
                 kwargs['weights_method'] = partial(wm.weights_method_wls_m_est, m_est='gm')
            elif w_str == 'cauchy':
                 kwargs['weights_method'] = partial(wm.weights_method_wls_m_est, m_est='cauchy')
            elif w_str in ['wls_m_est', 'ols', 'default']:
                 kwargs['weights_method'] = wm.weights_method_wls_m_est
            elif w_str == 'nlls_m_est':
                 kwargs['weights_method'] = wm.weights_method_nlls_m_est
            else:
                 # Check if attribute exists
                 if hasattr(wm, weights_method):
                      kwargs['weights_method'] = getattr(wm, weights_method)
                 else:
                      print(f"  - WARNING: Unknown weights_method string '{weights_method}'. defaulting to wls_m_est.")
                      kwargs['weights_method'] = wm.weights_method_wls_m_est

        # Apply Custom Cutoff if provided
        if cutoff is not None and 'weights_method' in kwargs:
             # Wrap existing callable (partial or func) with new cutoff
             kwargs['weights_method'] = partial(kwargs['weights_method'], cutoff=float(cutoff))

    except ImportError:
        print("  - WARNING: Could not import dipy.reconst.weights_method to resolve string.")

    # 2. Resolve fit_type
    # iterative_fit_tensor requires fit_type ('WLS' or 'NLLS')
    if 'fit_type' not in kwargs:
         # Default to WLS as it aligns with default weights_method_wls_m_est
         kwargs['fit_type'] = 'WLS'
