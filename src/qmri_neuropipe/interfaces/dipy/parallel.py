"""Chunked serial and parallel voxelwise fitting drivers shared by the DIPY models."""

from __future__ import annotations

import logging
import multiprocessing

import numpy as np

from qmri_neuropipe.core.threads import (
    BLAS_THREAD_VARS,
    EXTRA_MATH_THREAD_VARS,
    set_thread_env,
)

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


# --- Unified Parallelization Helpers ---
def _global_driver_wrapper(args):
    """
    Global wrapper to unpack arguments for parallel worker.
    args: (chunk_id, chunk_data, gtab, worker_func, kwargs)
    """
    # Limit internal threading for each worker to avoid oversubscription
    set_thread_env("1", BLAS_THREAD_VARS + EXTRA_MATH_THREAD_VARS)

    chunk_id, chunk_data, gtab, worker_func, kwargs = args

    # Try using threadpoolctl for reliable limiting of BLAS/OpenMP
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            return worker_func(chunk_id, chunk_data, gtab, kwargs)
    except ImportError:
        return worker_func(chunk_id, chunk_data, gtab, kwargs)


def _parallel_fit_driver(data, mask, gtab, worker_func, nthreads, worker_kwargs=None):
    """
    Unified driver for parallel DIPY model fitting.

    Args:
        data: 4D numpy array (volumetric data)
        mask: 3D boolean mask
        gtab: Gradient table
        worker_func: Function that takes (chunk_id, chunk_data, gtab, kwargs) and returns fitted parameters
        nthreads: Number of parallel processes
        worker_kwargs: Additional kwargs to pass to the worker

    Returns:
        vol_params: 4D array of fitted parameters wrapped in the original volume shape
    """

    if worker_kwargs is None:
        worker_kwargs = {}

    print(f"  - Starting parallel fit with {nthreads} threads...")

    # 1. Flatten data within mask
    if mask is None:
        mask = np.ones(data.shape[:3], dtype=bool)

    # Verification: data MUST be at least 4D for diffusion fitting (X, Y, Z, Vol)
    if data.ndim < 4:
         raise RuntimeError(f"Parallel fit driver received {data.ndim}D data (shape: {data.shape}). "
                            f"Diffusion models require a 4D volume series. "
                            f"This often happens if the coregistration or resampling step produced a 3D instead of 4D output.")

    # Ensure mask is 3D (X, Y, Z) and boolean
    if mask.ndim == 4:
         print(f"  - WARNING: 4D mask detected (shape {mask.shape}). Using first volume.")
         mask = mask[..., 0]
    mask = mask.astype(bool)

    # Ensure mask and data dimensions match
    if data.shape[:3] != mask.shape[:3]:
         raise RuntimeError(f"Dimension mismatch between data {data.shape[:3]} and mask {mask.shape[:3]}. "
                            f"The data may have been resampled (e.g. to anatomical space) but the mask was not, "
                            f"possibly due to a cached output. Please check the coregistration/masking steps.")

    data_flat = data[mask]
    n_samples = data_flat.shape[0]

    if n_samples == 0:
        raise ValueError("No voxels found in the provided mask (mask is empty). Cannot perform fitting.")

    # 2. Create Chunks
    # Use array_split to ensure we strictly partition the data
    chunks = np.array_split(data_flat, nthreads)

    # Prune empty chunks if any
    chunks = [c for c in chunks if c.shape[0] > 0]

    # 3. Prepare Args
    # (chunk_id, chunk_data, gtab, worker_func, worker_kwargs)
    chunk_args = []
    for i, c in enumerate(chunks):
        # We must pass the worker_func in the args now if we use a generic wrapper
        chunk_args.append((i, c, gtab, worker_func, worker_kwargs))

    # 4. Run Pool
    results = []

    # Use 'spawn' for safety against BLAS/Numba crashes
    try:
        ctx = multiprocessing.get_context('spawn')
    except ValueError:
        ctx = multiprocessing.get_context('fork')

    with ctx.Pool(processes=nthreads) as pool:
        # Use imap to guarantee order
        # Use the GLOBAL wrapper defined below/above
        iterator = pool.imap(_global_driver_wrapper, chunk_args)

        for res in iterator:
            results.append(res)


    # 5. Reassemble
    if not results:
        raise RuntimeError("No results from parallel fitting.")

    # Concatenate along the first axis (samples)
    all_params = np.concatenate(results, axis=0)

    # 6. Map back to volume
    if all_params.ndim == 1:
        out_shape = mask.shape
    else:
        out_shape = mask.shape + all_params.shape[1:]

    vol_params = np.zeros(out_shape, dtype=all_params.dtype)
    vol_params[mask] = all_params

    return vol_params


def _serial_fit_driver(data, mask, gtab, worker_func, worker_kwargs=None):
    """Run a parallel-driver compatible worker in-process and reassemble output."""

    if worker_kwargs is None:
        worker_kwargs = {}

    if mask is None:
        mask = np.ones(data.shape[:3], dtype=bool)
    if data.ndim < 4:
        raise RuntimeError(f"Serial fit driver received {data.ndim}D data (shape: {data.shape}). "
                           f"Diffusion models require a 4D volume series.")
    if mask.ndim == 4:
        print(f"  - WARNING: 4D mask detected (shape {mask.shape}). Using first volume.")
        mask = mask[..., 0]
    mask = mask.astype(bool)
    if data.shape[:3] != mask.shape[:3]:
        raise RuntimeError(f"Dimension mismatch between data {data.shape[:3]} and mask {mask.shape[:3]}.")

    data_flat = data[mask]
    if data_flat.shape[0] == 0:
        raise ValueError("No voxels found in the provided mask (mask is empty). Cannot perform fitting.")

    all_params = worker_func(0, data_flat, gtab, worker_kwargs)
    if all_params.ndim == 1:
        out_shape = mask.shape
    else:
        out_shape = mask.shape + all_params.shape[1:]

    vol_params = np.zeros(out_shape, dtype=all_params.dtype)
    vol_params[mask] = all_params
    return vol_params


def _default_model_param_shape(model_name):
    param_sizes = {
        "TensorModel": (12,),
        "DiffusionKurtosisModel": (27,),
        "MeanDiffusionKurtosisModel": (2,),
        "FreeWaterTensorModel": (13,),
    }
    return param_sizes.get(model_name)


def _fit_model_params_with_voxel_fallback(model, data_chunk, chunk_id, model_name, *, reshape_4d=False):
    """Fit a chunk, falling back to per-voxel NaNs if isolated voxels fail."""
    model_class_name = model.__class__.__name__

    def _fit_params(voxels):
        fit_data = voxels
        if reshape_4d:
            fit_data = voxels.reshape(voxels.shape[0], 1, 1, voxels.shape[1])
        fit = model.fit(fit_data)
        params = np.asarray(fit.model_params)
        if params.shape[0] == voxels.shape[0]:
            return params.reshape(voxels.shape[0], -1)
        if voxels.shape[0] == 1:
            return params.reshape(1, -1)
        return params.squeeze()

    try:
        return _fit_params(data_chunk)
    except Exception as exc:
        logger.debug(
            "%s chunk %s failed as a block (%s); fitting voxel by voxel.", model_name, chunk_id, exc
        )

    rows = []
    pending_failed = 0
    param_shape = None
    failed = 0

    for vox_data in data_chunk:
        try:
            if not np.all(np.isfinite(vox_data)) or np.all(vox_data <= 0):
                raise ValueError("invalid signal vector")

            params = np.asarray(_fit_params(vox_data[None, :]))
            if params.ndim > 1 and params.shape[0] == 1:
                params = params[0]
            params = np.squeeze(params)
            if param_shape is None:
                param_shape = params.shape
                rows.extend(np.full(param_shape, np.nan, dtype=np.float32) for _ in range(pending_failed))
                pending_failed = 0
            rows.append(params)
        except Exception:
            failed += 1
            if param_shape is None:
                pending_failed += 1
            else:
                rows.append(np.full(param_shape, np.nan, dtype=np.float32))

    if param_shape is None:
        param_shape = _default_model_param_shape(model_class_name)
        if param_shape is None:
            raise RuntimeError(f"{model_name} worker {chunk_id} could not fit any voxels in its chunk.")
        rows.extend(np.full(param_shape, np.nan, dtype=np.float32) for _ in range(pending_failed))

    if failed:
        print(f"  - WARNING: {model_name} worker {chunk_id} failed on {failed}/{data_chunk.shape[0]} voxels; writing NaN for those voxels.")

    return np.asarray(rows)
