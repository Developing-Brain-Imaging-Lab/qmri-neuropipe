"""DIPY preprocessing: Patch2Self, MP-PCA, NLMeans, Gibbs unringing and Synb0 estimation."""

from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from qmri_neuropipe.core.threads import (
    set_thread_env,
)

from ...core.utils import ensure_dir, extract_image_path

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


def patch2self(in_file: Path, out_file: Path, bval_file: Path, patch_radius: int | None = None, model: str = "ridge", nthreads: int = 1, force: bool = False):
    """
        Run Patch2Self denoising.

        Best for dMRI data with multiple volumes.

        Args:
            in_file: Input 4D NIfTI file
            out_file: Output path
            bval_file: Path to bval file
            patch_radius: Patch radius (default 1)
            model: Regression model (default 'ridge')
            nthreads: Number of threads

        Returns:
            Output file path
        """
    try:
        from dipy.denoise.patch2self import patch2self as p2s
        from dipy.io.gradients import read_bvals_bvecs
    except ImportError as err:
         raise ImportError("DIPY is required for patch2self but not installed.") from err

    img = nib.load(in_file)

    if not force and out_file.exists():
        return out_file

    # Load bvals
    # read_bvals_bvecs returns (bvals, bvecs)
    bvals, _ = read_bvals_bvecs(str(bval_file), None)

    set_thread_env(nthreads, ('OMP_NUM_THREADS',))
    # patch2self signature: data, bvals, ...
    den = p2s(img.get_fdata(), bvals, b0_threshold=50, model=model)
    nib.Nifti1Image(den, img.affine, img.header).to_filename(out_file)
    return out_file


def mppca(
    in_file: Path,
    out_file: Path,
    mask: Path | None = None,
    noise_map: Path | None = None,
    patch_radius: int = 2,
    pca_method: str = "eig",
    preserve_outside_mask: bool = False,
    nthreads: int = 1,
    force: bool = False,
    **kwargs,
) -> tuple[Path, Path | None]:
        """
        Run Marchenko-Pastur PCA denoising.

        Best for dMRI data with multiple volumes.

        Args:
            in_img: 4D array (x, y, z, volumes)
            mask: Optional 3D binary mask
            pca_method: Method for PCA ('eig' or 'svd')
            preserve_outside_mask: Restore original values outside the mask
                after denoising instead of leaving DIPY's zero-filled exterior.
            **kwargs: Additional parameters

        Returns:
            Tuple of (denoised_data, sigma_map)
        """
        try:
             from dipy.denoise.localpca import mppca as dipy_mppca
        except ImportError as err:
             raise ImportError("DIPY is required for mppca but not installed.") from err

        if not force and out_file.exists() and (not noise_map or noise_map.exists()):
            return out_file, (noise_map if noise_map else None)

        # Get patch radius from kwargs or use default
        patch_radius = kwargs.get('patch_radius', patch_radius)

        img = nib.load(in_file)
        data = img.get_fdata()

        if mask is not None:
            mask_img = nib.load(mask)
            mask = mask_img.get_fdata().astype(bool)
        else:
            mask = None

        # Run MP-PCA
        set_thread_env(nthreads, ('OMP_NUM_THREADS',))
        denoised_arr, sigma = dipy_mppca(data, mask=mask, patch_radius=patch_radius, pca_method=pca_method, return_sigma=True)

        if mask is not None and preserve_outside_mask:
            denoised_arr[~mask] = data[~mask]

        # Calculate noise reduction
        if mask is not None:
            original_std = np.std(data[mask])
            denoised_std = np.std(denoised_arr[mask])
        else:
            original_std = np.std(data)
            denoised_std = np.std(denoised_arr)

        noise_reduction = (1 - denoised_std / original_std) * 100



        denoised_img = nib.Nifti1Image(denoised_arr, img.affine, img.header)
        nib.save(denoised_img, str(out_file))

        if noise_map is not None:
            sigma_img = nib.Nifti1Image(sigma, img.affine, img.header)
            nib.save(sigma_img, noise_map)

        return out_file, noise_map


def nlmeans(in_file: Path, out_file: Path, mask: Path | None=None, sigma: float=None, patch_radius: int=1, block_radius: int=5, nthreads: int = 1, force: bool = False, **kwargs):
    """
    Run Non-Local Means denoising.
    """
    try:
        from dipy.denoise.denspeed import determine_num_threads
        from dipy.denoise.nlmeans import nlmeans as dipy_nlmeans
        from dipy.denoise.noise_estimate import estimate_sigma
    except ImportError as err:
         raise ImportError("DIPY is required for nlmeans but not installed.") from err

    # Optimize threads
    n_jobs = determine_num_threads(nthreads)

    in_path = extract_image_path(in_file)
    out_p = ensure_dir(out_file)

    if not force and out_p.exists():
        return out_p

    img = nib.load(in_path)
    data = img.get_fdata()

    if sigma is None:
        sigma = estimate_sigma(data, N=0)

    den = dipy_nlmeans(data, sigma=sigma, mask=None, patch_radius=patch_radius, block_radius=block_radius, rician=True, num_threads=n_jobs)
    nib.Nifti1Image(den, img.affine, img.header).to_filename(out_p)
    return out_p


def gibbs_unring(in_file: Path, out_file: Path, nthreads: int = 1, force: bool = False, **kwargs):
    """
    Run Gibbs unringing.
    """
    try:
        from dipy.denoise.gibbs import gibbs_removal
    except ImportError as err:
         raise ImportError("DIPY is required for gibbs_unring but not installed.") from err

    in_path = extract_image_path(in_file)
    out_p = ensure_dir(out_file)

    if not force and out_p.exists():
        return out_p

    img = nib.load(in_path)
    data = img.get_fdata()

    # Optimize threads
    try:
         from dipy.denoise.denspeed import determine_num_threads
         n_jobs = determine_num_threads(nthreads)
    except ImportError:
         n_jobs = nthreads # Fallback

    den = gibbs_removal(data, num_processes=n_jobs) # slice_axis? n_points? defaults usually ok for full volume
    nib.Nifti1Image(den, img.affine, img.header).to_filename(out_p)
    return out_p


def synb0_estimation(in_file: Path, t1_file: Path, out_file: Path, b0_mask_path: Path | None = None, t1_mask_path: Path | None = None) -> Path:
    """
    Estimate synthetic b0 with reversed phase encoding using DIPY's Deep Learning Synb0.

    Args:
        b0_path: Path to b0 image
        t1_path: Path to T1w image
        out_path: Path to save synthetic b0
        b0_mask_path: Optional path to b0 brain mask
        t1_mask_path: Optional path to T1 brain mask

    Returns:
        Path to the generated synthetic b0 file.
    """
    if out_file.exists():
        return out_file

    import gc

    import nibabel as nib

    try:
        import tensorflow  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "DIPY Synb0 requires a working TensorFlow import. TensorFlow is "
            "missing or its installation is incomplete/corrupt. Install "
            "qmri-neuropipe with the synb0 extra (`pip install .[synb0]`) or "
            "rebuild the container after installing `tensorflow>=2.21,<2.22`."
        ) from e

    # Import inside function to avoid heavy TF import if not used
    try:
        from dipy.nn.tf.synb0 import Synb0
    except ImportError:
        # Fallback or error if module structure is different than expected
        # User specified dipy.nn.tf.synb0
        try:
             import dipy.nn.synb0 as synb0_module
             synb0 = synb0_module.synb0
        except ImportError as err:
             raise ImportError("Could not import dipy.nn.tf.synb0. Ensure DIPY and TensorFlow are installed correctly.") from err

    # Load images
    b0_img = nib.load(str(in_file))
    t1_img = nib.load(str(t1_file))

    b0_data = b0_img.get_fdata()
    t1_data = t1_img.get_fdata()

    # Run prediction
    # Assuming synb0 signature: synb0(b0, t1, b0_mask=None, t1_mask=None) -> synthetic_b0_data
    # Note: We might need to handle 3D/4D shapes. b0 should be 3D.
    if b0_data.ndim == 4:
        b0_data = b0_data[..., 0]

    SyNb0       = Synb0(verbose=False)
    rev_b0_data = SyNb0.predict(b0_data, t1_data)

    # Release GPU memory
    del SyNb0
    gc.collect()

    # Save output
    nib.Nifti1Image(rev_b0_data, b0_img.affine, b0_img.header).to_filename(out_file)

    return out_file
