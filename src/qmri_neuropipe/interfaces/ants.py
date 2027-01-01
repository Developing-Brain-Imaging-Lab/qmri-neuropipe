from __future__ import annotations

import math
import os
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from qmri_neuropipe.core.threads import ITK_THREAD_VARS, set_thread_env

from ..core.types import ImageLike
from ..core.utils import ensure_dir, extract_image_path


def run_cmd(cmd: str | list[str], label: str = "", n_threads: int = 1) -> None:
    """Run an ANTs command without a shell (a string is split with ``shlex``)."""
    env = os.environ.copy()
    set_thread_env(n_threads, ITK_THREAD_VARS, environ=env)
    args = shlex.split(cmd) if isinstance(cmd, str) else [str(part) for part in cmd]
    result = subprocess.run(args, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed (exit {result.returncode}):\n{result.stderr}")

_NIFTI_INTENT_VECTOR = 1007


def _stray_vector_intent(image) -> bool:
    """True for a NIfTI flagged VECTOR whose data are not a vector field.

    NIfTI keeps vector components on the 5th axis, so a 3D or 4D image with
    the VECTOR intent (often copied from a DWI header) is not one.
    """
    try:
        intent = int(image.header["intent_code"])
    except (KeyError, TypeError, ValueError):
        return False
    return intent == _NIFTI_INTENT_VECTOR and len(image.shape) <= 4


def _read_image(ants, path: Path):
    """Read an image with ANTsPy, avoiding two inputs that make it segfault.

    ANTsPy crashes in ``clone``/``split_channels`` during ``apply_transforms``
    for (1) a 4D image whose last axis has length 1, and (2) an image flagged
    with the NIfTI VECTOR intent that is not a vector field. The Synb0 real b0
    had both: ``(X, Y, Z, 1)`` with the intent copied from the DWI header.
    Such an image is read from a copy that is 3D and has no intent; the data
    and the voxel grid are unchanged. Other images are read as they are.
    """
    import nibabel as nib

    try:
        image = nib.load(str(path))
    except Exception:  # a format nibabel cannot read; leave it to ANTsPy
        return ants.image_read(str(path))
    one_volume_4d = len(image.shape) == 4 and image.shape[3] == 1
    if not (one_volume_4d or _stray_vector_intent(image)):
        return ants.image_read(str(path))
    data = np.asanyarray(image.dataobj)
    if one_volume_4d:
        data = data[..., 0]
    cleaned = nib.Nifti1Image(data, image.affine, image.header)
    cleaned.header.set_intent("none")
    work_dir = Path(tempfile.mkdtemp(prefix="qmri_ants_3d_"))
    try:
        volume = work_dir / "volume.nii.gz"
        nib.save(cleaned, str(volume))
        return ants.image_read(str(volume))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _write_image(ants, image, path: Path) -> None:
    """Write an image with ANTsPy and check that all of it reached the disk.

    When the disk or quota is full, ANTsPy leaves a cut-off file and raises
    nothing. That file is removed and an error that names the cause is raised.
    """
    path = Path(path)
    ants.image_write(image, str(path))
    if not _is_cut_off(path):
        return
    written = path.stat().st_size
    path.unlink()
    free = shutil.disk_usage(path.parent).free
    raise OSError(
        f"Could not write all of {path}: the write stopped after {written / 1e9:.2f} GB. "
        f"The disk or your quota is probably full ({free / 1e9:.2f} GB free in "
        f"{path.parent} after removing the partial file). Free some space or use a "
        "larger voxel size, then run again."
    )


def _is_cut_off(path: Path) -> bool:
    """True when a NIfTI holds less data than its header says.

    A gzip file ends with its uncompressed size (modulo 2**32), so large
    images are checked without being decompressed.
    """
    import nibabel as nib

    if not path.name.endswith((".nii", ".nii.gz")) or not path.is_file():
        return False
    try:
        stored = nib.load(str(path)).dataobj
    except Exception:  # not even the header was written
        return True
    expected = stored.offset + math.prod(stored.shape) * stored.dtype.itemsize
    if path.suffix != ".gz":
        return path.stat().st_size < expected
    with path.open("rb") as stream:
        stream.seek(-4, os.SEEK_END)
        recorded = int.from_bytes(stream.read(4), "little")
    return recorded != expected % 2**32


# Lazy import ants inside functions to allow thread setting

def n4bias(in_file: ImageLike | Path, out_file: Path, nthreads: int = 1, shrink: int | None = 2, iters=None, mask: Path | None=None, bias_field: Path | None=None):

    if iters is None:
        iters = [50,50,30,20]
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants
    import numpy as np

    in_p = extract_image_path(in_file)
    out_p = ensure_dir(out_file)
    bf_p = ensure_dir(bias_field) if bias_field else None

    mask_p = extract_image_path(mask) if mask else None

    image  = ants.image_read( str(in_p) )

    if image.dimension == 4:
        # For 4D images (like DWI), estimate bias field on a reference volume (usually first)
        b0_np = image.numpy()[..., 0]
        # Create 3D ANTsImage for N4
        b0 = ants.from_numpy(b0_np, origin=image.origin[:3], spacing=image.spacing[:3], direction=image.direction[:3,:3])

        # Prepare 3D mask
        ants_mask = None
        if mask_p:
            ants_mask = ants.image_read(str(mask_p))
            if ants_mask.dimension == 4:
                ants_mask = ants.from_numpy(ants_mask.numpy()[...,0], origin=ants_mask.origin[:3], spacing=ants_mask.spacing[:3], direction=ants_mask.direction[:3,:3])

        # Estimate bias field (3D)
        b_field = ants.n4_bias_field_correction(
            b0, shrink_factor=shrink,
            convergence={'iters': iters, 'tol':1e-7},
            mask=ants_mask,
            return_bias_field=True
        )

        # Apply to entire 4D series
        img_np = image.numpy()
        bf_np = b_field.numpy()
        # Avoid division by zero
        bf_np[bf_np == 0] = 1.0

        corrected_np = img_np / bf_np[..., np.newaxis]
        n4_img = ants.from_numpy(corrected_np, origin=image.origin, spacing=image.spacing, direction=image.direction)

        if bf_p:
            _write_image(ants, b_field, bf_p)

    else:
        # Standard 2D/3D case
        ants_mask = ants.image_read(str(mask_p)) if mask_p else None
        n4_img = ants.n4_bias_field_correction(image,
                                               shrink_factor=shrink,
                                               convergence={'iters': iters, 'tol':1e-7},
                                               mask=ants_mask)
        if bf_p:
            b_field = ants.n4_bias_field_correction(image,
                                                    shrink_factor=shrink,
                                                    convergence={'iters': iters, 'tol':1e-7},
                                                    mask=ants_mask,
                                                    return_bias_field=True)
            _write_image(ants, b_field, bf_p)

    _write_image(ants, n4_img, out_p)

    return str(out_p), (str(bf_p) if bf_p else None)


def denoise_image(in_file: ImageLike | Path, out_file: Path, noise_model: str = "Rician", nthreads: int = 1, mask: Path | None=None, noise_map: Path | None=None):

    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    in_p = extract_image_path(in_file)
    out_p = ensure_dir(out_file)
    nm_p  = ensure_dir(noise_map) if noise_map else None

    mask_p = extract_image_path(mask) if mask else None

    image   = ants.image_read( str(in_p) )
    den_img = ants.denoise_image(image,
                                 noise_model=noise_model,
                                 mask=ants.image_read( str(mask_p) ) if mask_p else None )

    _write_image(ants, den_img, out_p)

    return out_p, (nm_p if nm_p else None)

# ANTsPyNet brain_extraction() models that return a single brain-probability map.
ANTSPYNET_BRAIN_MODALITIES = (
    "t1", "t1.v0", "t1.v1", "t1nobrainer", "t1combined",
    "t2", "t2.v0", "t2star", "flair", "flair.v0", "bold", "bold.v0", "fa", "fa.v0", "mra",
    "t1infant", "t2infant",
)


def ants_brain_extraction(
    in_file: ImageLike | Path,
    out_file: Path,
    nthreads: int = 1,
    mask_out: Path | None = None,
    modality: str = "t1",
    threshold: float = 0.5,
):
    """Brain extraction with ANTsPyNet's deep-learning ``brain_extraction``.

    Writes the skull-stripped image to ``out_file`` and, when given, the binary
    mask to ``mask_out``. The mask is the probability map thresholded at
    ``threshold``, reduced to its largest connected component, with holes filled.

    Args:
        in_file: 3D input image.
        out_file: Skull-stripped output image.
        nthreads: ITK threads.
        mask_out: Optional output brain mask.
        modality: ANTsPyNet model ("t1" for T1w, "t2" for T2w or b0 images, ...).
        threshold: Probability above which a voxel is brain.

    Returns:
        ``(out_file, mask_out)``.
    """
    set_thread_env(nthreads, ITK_THREAD_VARS)

    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Outputs made by an earlier run are still reused.
    if out.exists() and (not mask_out or Path(mask_out).exists()):
        return out, mask_out

    modality = str(modality or "t1").strip().lower()
    if modality not in ANTSPYNET_BRAIN_MODALITIES:
        raise ValueError(
            f"Unsupported ANTs brain-extraction modality {modality!r}; "
            f"choose one of: {', '.join(ANTSPYNET_BRAIN_MODALITIES)}."
        )

    import ants
    try:
        import antspynet
    except ImportError as err:
        raise ImportError(
            "mask.method: ants needs ANTsPyNet. Install qmri-neuropipe with the "
            "antspynet extra (`pip install .[antspynet]`)."
        ) from err

    image = ants.image_read(str(extract_image_path(in_file)))
    if image.dimension != 3:
        raise ValueError(f"ANTs brain extraction needs a 3D image, got {image.dimension}D: {in_file}")

    probability = antspynet.brain_extraction(image, modality=modality, verbose=False)
    mask = ants.threshold_image(probability, threshold, 1.0e9, 1, 0)
    mask = ants.iMath(mask, "GetLargestComponent")
    mask = ants.iMath(mask, "FillHoles").astype("uint8")

    _write_image(ants, image * mask, out)
    if mask_out:
        Path(mask_out).parent.mkdir(parents=True, exist_ok=True)
        _write_image(ants, mask, mask_out)
    return out, mask_out


def _normalize_interpolator(interpolator: str) -> str:
    """Translate pipeline interpolation aliases to ANTsPy names."""
    value = str(interpolator or "linear").strip()
    aliases = {
        "nearest": "nearestNeighbor",
        "nearestneighbor": "nearestNeighbor",
        "trilinear": "linear",
        "cubic": "bSpline",
        "bspline": "bSpline",
        "spline": "bSpline",
        # ``sinc`` is the generic name exposed by the pipeline and MRtrix/FSL.
        # ANTs requires callers to select a window; Lanczos is the closest
        # conventional high-quality default.
        "sinc": "lanczosWindowedSinc",
        "lanczos": "lanczosWindowedSinc",
        "label": "genericLabel",
        "multilabel": "multiLabel",
    }
    return aliases.get(value.lower(), value)


_REGISTRATION_SCHEDULE_KEYS = {
    "aff_iterations",
    "aff_shrink_factors",
    "aff_smoothing_sigmas",
}


def _normalize_registration_schedule_kwargs(kwargs: dict) -> dict:
    """Convert YAML sequence values to the tuples expected by ANTsPy."""
    normalized = dict(kwargs)
    for key in _REGISTRATION_SCHEDULE_KEYS:
        value = normalized.get(key)
        if isinstance(value, list):
            normalized[key] = tuple(value)
    return normalized


def _rotation_search_config(value) -> dict:
    """Normalize the optional ANTs affine-initializer configuration."""
    if value is None:
        return {"enabled": False}
    if isinstance(value, bool):
        return {"enabled": value}
    config = dict(value or {})
    enabled = config.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in {"1", "true", "yes", "on"}
    config["enabled"] = bool(enabled)
    return config


def _rigidize_initializer(ants_module, initializer: Path, output: Path, dimension: int) -> Path:
    """Project an affine initializer onto the nearest proper rigid transform."""
    transform = ants_module.read_transform(str(initializer))
    parameters = np.asarray(transform.parameters, dtype=float)
    matrix_size = dimension * dimension
    if parameters.size < matrix_size + dimension:
        raise ValueError(
            "ANTs rotation-search initializer did not contain a linear transform."
        )
    matrix = parameters[:matrix_size].reshape(dimension, dimension)
    left, _, right = np.linalg.svd(matrix)
    rotation = left @ right
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right
    translation = parameters[matrix_size : matrix_size + dimension]
    center = np.asarray(transform.fixed_parameters, dtype=float)[:dimension]
    rigid = ants_module.create_ants_transform(
        transform_type="AffineTransform",
        dimension=dimension,
        matrix=rotation,
        translation=translation,
        center=center,
    )
    ants_module.write_transform(rigid, str(output))
    return output


def _rotation_search_initializer(
    ants_module,
    fixed_img,
    moving_img,
    out_prefix: Path,
    transform_type: str,
    config: dict,
) -> Path:
    """Run ANTs' multi-start angular search and return an initial transform."""
    search_factor = float(config.get("search_factor", 20))
    radian_fraction = float(config.get("radian_fraction", 0.1))
    local_iterations = int(config.get("local_search_iterations", 10))
    if search_factor <= 0:
        raise ValueError("rotation_search.search_factor must be greater than zero.")
    if not 0 < radian_fraction <= 1:
        raise ValueError("rotation_search.radian_fraction must be in (0, 1].")
    if local_iterations < 0:
        raise ValueError(
            "rotation_search.local_search_iterations cannot be negative."
        )

    affine_path = Path(f"{out_prefix}RotationSearchAffine.mat")
    initializer = Path(
        ants_module.affine_initializer(
            fixed_image=fixed_img,
            moving_image=moving_img,
            search_factor=search_factor,
            radian_fraction=radian_fraction,
            use_principal_axis=bool(config.get("use_principal_axis", False)),
            local_search_iterations=local_iterations,
            txfn=str(affine_path),
        )
    )
    default_rigidize = "rigid" in str(transform_type).lower()
    if bool(config.get("rigidize", default_rigidize)):
        rigid_path = Path(f"{out_prefix}RotationSearchRigid.mat")
        return _rigidize_initializer(
            ants_module,
            initializer,
            rigid_path,
            int(fixed_img.dimension),
        )
    return initializer


def apply_transforms(fixed_file: ImageLike | Path, moving_file: ImageLike | Path, out_file: Path, transforms: list[Path], invert_transforms: list[bool] = None, interpolator: str = "linear", nthreads: int = 1, **kwargs):
    """
    Apply ANTs transforms.
    """
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)

    fixed_p = extract_image_path(fixed_file)
    moving_p = extract_image_path(moving_file)

    fixed_img = _read_image(ants, fixed_p)
    moving_img = _read_image(ants, moving_p)

    # ANTsPy expects transforms as a list of strings
    transform_list = [str(t) for t in transforms]

    # Merge kwargs
    call_kwargs = kwargs.copy()
    if invert_transforms:
        call_kwargs['whichtoinvert'] = invert_transforms

    warped_img = ants.apply_transforms(
        fixed=fixed_img,
        moving=moving_img,
        transformlist=transform_list,
        interpolator=_normalize_interpolator(interpolator),
        **call_kwargs,
    )

    _write_image(ants, warped_img, out)
    return out


def collapse_transforms(
    reference_file: ImageLike | Path,
    transforms: list[Path],
    out_file: Path,
    collapse: str = "displacement",
    invert_transforms: list[bool] | None = None,
    nthreads: int = 1,
    dimensionality: int = 3,
):
    """
    Collapse a transform chain into a single displacement field or composite transform.
    """
    ref_p = extract_image_path(reference_file)
    out_p = ensure_dir(out_file)

    if invert_transforms and len(invert_transforms) != len(transforms):
        raise ValueError("invert_transforms must match transforms length")

    out_arg = f"DisplacementField[{out_p}]" if collapse == "displacement" else f"CompositeTransform[{out_p}]"
    args = ["antsApplyTransforms", "-d", str(dimensionality), "-r", str(ref_p), "-o", out_arg]
    for idx, transform in enumerate(transforms):
        if invert_transforms and invert_transforms[idx]:
            args.extend(["-t", f"[{transform},1]"])
        else:
            args.extend(["-t", str(transform)])
    run_cmd(args, label="antsCollapseTransforms", n_threads=nthreads)
    return out_p

def registration(fixed_file: ImageLike | Path, moving_file: ImageLike | Path, out_prefix: Path, transform_type: str = "Rigid", interpolator: str = "linear", nthreads: int = 1, **kwargs):
    """
    Run ANTs registration.
    """
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    fixed_p = extract_image_path(fixed_file)
    moving_p = extract_image_path(moving_file)
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    warped_out = out_prefix.with_suffix("").parent / (out_prefix.name + "Warped.nii.gz")

    fixed_img = _read_image(ants, fixed_p)
    moving_img = _read_image(ants, moving_p)
    kwargs = _normalize_registration_schedule_kwargs(kwargs)

    rotation_search = _rotation_search_config(kwargs.pop("rotation_search", None))
    if rotation_search.get("enabled", False):
        existing_initializer = kwargs.get("initial_transform")
        if existing_initializer not in (None, "Identity"):
            raise ValueError(
                "rotation_search cannot be combined with a custom "
                "initial_transform. Remove one of these settings."
            )
        kwargs["initial_transform"] = str(
            _rotation_search_initializer(
                ants,
                fixed_img,
                moving_img,
                out_prefix,
                transform_type,
                rotation_search,
            )
        )

    multivariate_extras = kwargs.pop("multivariate_extras", None)
    if multivariate_extras:
        ants_extras = []
        for metric, fixed_extra, moving_extra, weight, sampling in multivariate_extras:
            ants_extras.append((
                metric,
                ants.image_read(str(extract_image_path(fixed_extra))),
                ants.image_read(str(extract_image_path(moving_extra))),
                weight,
                sampling,
            ))
        kwargs["multivariate_extras"] = ants_extras

    # Remove interpolator from kwargs if present to avoid passing it to optimization routine
    if 'interpolator' in kwargs:
        kwargs.pop('interpolator')

    mytx = ants.registration(fixed=fixed_img, moving=moving_img, type_of_transform=transform_type, outprefix=str(out_prefix), **kwargs)
    apply_kwargs = {
        k: v
        for k, v in kwargs.items()
        if k not in {"multivariate_extras"} | _REGISTRATION_SCHEDULE_KEYS
    }

    #Apply transforms to moving image (force implementation)
    apply_transforms(fixed_file=fixed_p,
                     moving_file=moving_p,
                     out_file=warped_out,
                     transforms=mytx['fwdtransforms'],
                     interpolator=interpolator,
                     **apply_kwargs)

    return warped_out, mytx['fwdtransforms']


def phase_encode_displacement(
    fixed: np.ndarray,
    moving: np.ndarray,
    spacing: tuple[float, float, float],
    axis: int,
    out_prefix: Path,
    nthreads: int = 1,
    **options,
) -> np.ndarray:
    """Estimate a SyN displacement that only moves voxels along one voxel axis.

    ``fixed`` and ``moving`` are arrays on the same grid. ANTs restricts a
    displacement field per physical axis, not per voxel axis, so the arrays are
    registered in a frame without rotation: the restriction then follows the
    voxel axis for oblique acquisitions too.

    Returns:
        Displacement in millimetres along ``axis``, on the shared grid. The
        aligned image is ``moving(x + displacement(x))``.
    """
    if fixed.shape != moving.shape or fixed.ndim != 3:
        raise ValueError(f"Images must share one 3D grid, got {fixed.shape} and {moving.shape}")
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    spacing = tuple(float(value) for value in spacing)
    settings = _normalize_registration_schedule_kwargs(options)
    if isinstance(settings.get("reg_iterations"), list):
        settings["reg_iterations"] = tuple(settings["reg_iterations"])
    result = ants.registration(
        fixed=ants.from_numpy(np.asarray(fixed, dtype=np.float32), spacing=spacing),
        moving=ants.from_numpy(np.asarray(moving, dtype=np.float32), spacing=spacing),
        type_of_transform="SyNOnly",
        initial_transform="Identity",
        restrict_transformation=tuple(int(index == axis) for index in range(3)),
        outprefix=str(out_prefix),
        **settings,
    )
    warps = [path for path in result["fwdtransforms"] if str(path).endswith(".nii.gz")]
    if len(warps) != 1:
        raise RuntimeError(f"Expected one displacement field, got: {result['fwdtransforms']}")
    return ants.image_read(str(warps[0])).numpy()[..., axis]


def iMath(in_file: ImageLike | Path, out_file: Path, operation: str, *args, nthreads: int = 1, **kwargs):
    """
    Wrapper for ANTs iMath.
    """
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    in_p = extract_image_path(in_file)
    out_p = ensure_dir(out_file)

    image = ants.image_read(str(in_p))
    result = ants.iMath(image, operation, *args, **kwargs)

    _write_image(ants, result, out_p)
    return out_p

def resample_to_image(source_file: ImageLike | Path, reference_file: ImageLike | Path, out_file: Path, interpolator: str = "linear", nthreads: int = 1) -> Path:
    """
    Resample source_file to the resolution/grid of reference_file.
    """
    set_thread_env(nthreads, ITK_THREAD_VARS)
    import ants

    src_p = extract_image_path(source_file)
    ref_p = extract_image_path(reference_file)
    out_p = ensure_dir(out_file)

    # We can use ants.resample_image_to_target which handles everything
    src_img = _read_image(ants, src_p)
    ref_img = _read_image(ants, ref_p)

    # INTERPOLATION MAP
    # generic 'linear' -> ants 'linear'
    # generic 'nearest' -> ants 'nearestNeighbor'
    # generic 'cubic', 'spline' -> ants 'bspline' or 'cubic' (ants supports: linear, nearestNeighbor, multiLabel, gaussian, bspline, cosineWindowedSinc, welchWindowedSinc, hammingWindowedSinc, lanczosWindowedSinc, blackmanWindowedSinc, cosineWindowedSinc, welchWindowedSinc, hammingWindowedSinc, lanczosWindowedSinc, blackmanWindowedSinc)

    ants_interp = _normalize_interpolator(interpolator)

    resampled = ants.resample_image_to_target(
        image=src_img,
        target=ref_img,
        interp_type=ants_interp
    )

    _write_image(ants, resampled, out_p)

    return out_p
