"""
Registration module for generic coregistration.

Supports coregistration of any two images using ANTs, FSL, FreeSurfer, or
SynthMorph.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.run import quote_arg, run_cmd
from ...core.types import DWIFile, ImageFile
from ...core.utils import (
    check_nifti_integrity,
    publish_file,
    resolve_freesurfer_subjects_dir,
    staged_output,
)
from ...interfaces import ants, c3d, fireants, freesurfer, fsl, mrtrix
from ...io.bids import build_bids_name
from .json_metadata import copy_json_with_metadata
from .spatial_transforms import write_transform_chain_to_sidecar

_SKULL_STRIP_OPTION_KEYS = {
    "skull_strip",
    "skull_strip_registration",
    "skullstrip",
    "skullstrip_registration",
    "brain_extract_registration",
    "brain_extraction",
}
_SKULL_STRIP_AUX_OPTION_KEYS = {
    "skull_strip_enabled",
    "skullstrip_enabled",
    "skull_strip_method",
    "skullstrip_method",
    "brain_extraction_method",
    "skull_strip_moving",
    "skull_strip_fixed",
    "skull_strip_use_gpu",
    "skull_strip_mask_input",
}
_ALL_SKULL_STRIP_OPTION_KEYS = _SKULL_STRIP_OPTION_KEYS | _SKULL_STRIP_AUX_OPTION_KEYS


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on", "enabled"}
    return bool(value)


def _normalize_skull_strip_method(method: Any) -> str:
    value = str(method or "fsl").strip().lower()
    aliases = {
        "bet": "fsl",
        "fsl-bet": "fsl",
        "fsl_bet": "fsl",
        "hdbet": "hd-bet",
        "hd_bet": "hd-bet",
        "synth-strip": "synthstrip",
        "mri_synthstrip": "synthstrip",
    }
    return aliases.get(value, value)


def _preserve_header_only_bvec(
    input_bvec: Path,
    output_dir: Path,
    entities: dict[str, Any],
    description: str,
) -> Path:
    """Copy unchanged image-space gradients for header-only registration."""
    output_bvec = output_dir / build_bids_name(
        {**entities, "desc": description},
        suffix="bvec",
        extension=".bvec",
    )
    shutil.copy(input_bvec, output_bvec)
    return output_bvec


def _flatten_registration_options(options: dict[str, Any] | None) -> dict[str, Any]:
    flattened = dict(options or {})
    nested = flattened.pop("options", None)
    if isinstance(nested, dict):
        merged = dict(nested)
        merged.update(flattened)
        return merged
    return flattened


def _bbregister_contrast(
    options: dict[str, Any],
    *,
    is_dwi: bool,
    target_modality: str,
) -> str:
    """Resolve bbregister contrast from the moving image modality."""
    explicit = options.get("contrast_type")
    if explicit:
        return str(explicit).strip().lower()
    if is_dwi:
        return "dti"
    if target_modality == "T2w":
        return "t2"
    return "t1"


def _synthmorph_coregistration_model(options: dict[str, Any]) -> str:
    """Resolve a linear SynthMorph model suitable for DWI coregistration."""
    requested = options.get("synthmorph_model", options.get("transform_type", "rigid"))
    model = str(requested or "rigid").strip().lower()
    aliases = {
        "rigidbody": "rigid",
        "rigid-body": "rigid",
        "linear": "affine",
    }
    model = aliases.get(model, model)
    if model not in {"rigid", "affine"}:
        raise ProcessingError(
            "dMRI SynthMorph coregistration requires a linear model, either "
            f"'rigid' or 'affine'; got {requested!r}. Deformable transforms "
            "cannot be represented by one global b-vector rotation."
        )
    return model


SUPERSYNTH_REFERENCE_IMAGES = frozenset({
    "supersynth", "syntht1w", "synthetic_t1w", "supersynth_multivariate",
})
REFERENCE_IMAGE_CHOICES = ("auto", "T1w", "T2w")
MOVING_IMAGE_CHOICES = ("mean_dwi", "mean_b0", "supersynth")
ANAT_MOVING_IMAGE_CHOICES = ("native", "supersynth")
FIXED_IMAGE_CHOICES = ("native", "supersynth")


@dataclass(frozen=True)
class RegistrationImages:
    """What a coregistration estimates its transform from.

    ``reference`` is the anatomical scan (``auto`` = T1w, else T2w).
    ``moving_image``/``fixed_image`` say whether each side is used as acquired
    or replaced by a SuperSynth synthetic T1w. ``moving_image`` is ``None``
    when the automatic choice applies (dMRI: mean DWI).
    """

    reference: str
    moving_image: str | None
    fixed_image: str
    multivariate: bool

    @property
    def uses_supersynth(self) -> bool:
        return "supersynth" in (self.moving_image, self.fixed_image)

    def anatomical_order(self) -> tuple[str, ...]:
        """Anatomical scans to try, preferred first."""
        return ("T2w", "T1w") if self.reference == "T2w" else ("T1w", "T2w")


def _canonical_reference(value: Any) -> str | None:
    text = str(value or "auto").strip().lower()
    return {"auto": "auto", "t1w": "T1w", "t2w": "T2w"}.get(text)


def resolve_registration_images(
    reference_image: Any,
    options: dict,
    *,
    modality: str = "dwi",
    logger: logging.Logger | None = None,
) -> RegistrationImages:
    """Resolve ``reference_image``, ``moving_image`` and ``fixed_image``.

    ``reference_image`` picks the anatomical scan (``auto``, ``T1w``, ``T2w``).
    ``moving_image`` is ``mean_dwi``/``mean_b0``/``supersynth`` for dMRI and
    ``native``/``supersynth`` for anatomical coregistration; ``fixed_image``
    is ``native``/``supersynth``. ``supersynth_registration: multivariate``
    needs ``supersynth`` on both sides.

    Deprecated: ``reference_image: supersynth`` (or ``synthT1w``,
    ``synthetic_t1w``, ``supersynth_multivariate``) still works. It means
    ``supersynth`` on both sides, with the scan taken from ``supersynth_input``.
    """
    log = logger or logging.getLogger(__name__)
    raw = str(reference_image or "auto").strip().lower()
    multivariate = str(options.get("supersynth_registration", "")).strip().lower() == "multivariate"
    legacy_supersynth = raw in SUPERSYNTH_REFERENCE_IMAGES

    if legacy_supersynth:
        source = str(options.get("supersynth_input", "auto")).strip().lower()
        reference = _canonical_reference(source) or "auto"
        multivariate = multivariate or raw == "supersynth_multivariate"
        log.warning(
            "coregistration reference_image=%r is deprecated; use reference_image: %s "
            "with moving_image: supersynth and fixed_image: supersynth%s.",
            reference_image,
            reference,
            " and supersynth_registration: multivariate" if multivariate else "",
        )
    else:
        reference = _canonical_reference(raw)
        if reference is None:
            raise ValidationError(
                f"Unknown coregistration reference_image={reference_image!r}; "
                f"expected one of: {', '.join(REFERENCE_IMAGE_CHOICES)}."
            )
        if options.get("supersynth_input") not in (None, "", "auto"):
            log.warning(
                "coregistration supersynth_input is deprecated and ignored; "
                "reference_image selects the anatomical scan."
            )

    moving_choices = MOVING_IMAGE_CHOICES if modality == "dwi" else ANAT_MOVING_IMAGE_CHOICES
    moving = options.get("moving_image")
    moving = None if moving is None else str(moving).strip().lower()
    if moving == "auto":
        moving = None
    if moving is None and legacy_supersynth:
        moving = "supersynth"
    if moving is None and modality != "dwi":
        moving = "native"
    if moving is not None and moving not in moving_choices:
        raise ValidationError(
            f"Unknown coregistration moving_image={options.get('moving_image')!r}; "
            f"expected one of: auto, {', '.join(moving_choices)}."
        )

    fixed = options.get("fixed_image")
    fixed = None if fixed is None else str(fixed).strip().lower()
    if fixed in {None, "auto"}:
        fixed = "supersynth" if legacy_supersynth else "native"
    if fixed not in FIXED_IMAGE_CHOICES:
        raise ValidationError(
            f"Unknown coregistration fixed_image={options.get('fixed_image')!r}; "
            f"expected one of: auto, {', '.join(FIXED_IMAGE_CHOICES)}."
        )

    if multivariate and (moving, fixed) != ("supersynth", "supersynth"):
        raise ValidationError(
            "SuperSynth multivariate registration needs synthetic images on both sides; "
            f"got moving_image={moving!r}, fixed_image={fixed!r}."
        )
    return RegistrationImages(reference, moving, fixed, multivariate)


def parse_coregistration_resolution(value: str | float) -> str | float:
    """Resolve a grid mode or positive isotropic voxel spacing in millimeters."""
    mode = str(value).strip().lower()
    if mode in {"native", "dwi", "anatomical", "dwi-spacing"}:
        return mode
    try:
        spacing = float(mode)
    except ValueError:
        spacing = float("nan")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValidationError(
            "output_resolution must be native, anatomical, dwi-spacing, "
            "or a positive voxel size in mm."
        )
    return spacing


def _anatomical_spacing_reference(
    reference: Path, spacing: tuple[float, ...], destination: Path
) -> Path:
    """Build a sampling lattice centered on the anatomical field of view."""
    image = nib.load(reference)
    original_spacing = nib.affines.voxel_sizes(image.affine)
    original_shape = np.asarray(image.shape[:3])
    shape = np.maximum(1, np.ceil(original_shape * original_spacing / spacing)).astype(int)
    affine = image.affine.copy()
    affine[:3, :3] *= np.asarray(spacing) / original_spacing
    center = nib.affines.apply_affine(image.affine, (original_shape - 1) / 2)
    affine[:3, 3] = center - affine[:3, :3] @ ((shape - 1) / 2)
    nib.save(nib.Nifti1Image(np.zeros(tuple(shape), dtype=np.uint8), affine), destination)
    return destination


def _mrtrix_coregistration_grid_options(
    output_grid_ref: Path,
    output_resolution: str | float,
) -> dict[str, Path]:
    """Return MRtrix grid options without reslicing native-space DWI data."""
    grid_options = {"strides": Path(output_grid_ref)}
    if str(output_resolution).lower() not in {"native", "dwi"}:
        grid_options["template"] = Path(output_grid_ref)
    return grid_options


def _first_config_value(config, keys, default=None):
    for key in keys:
        value = config.get(key) if hasattr(config, "get") else None
        if value not in (None, ""):
            return value
    return default


def _build_multivariate_extras(options: dict[str, Any]) -> list[tuple] | None:
    fixed_extras = options.get("registration_fixed_extras") or []
    moving_extras = options.get("registration_moving_extras") or []
    if not fixed_extras or not moving_extras:
        return None
    if len(fixed_extras) != len(moving_extras):
        raise ProcessingError(
            "registration_fixed_extras and registration_moving_extras must have the same length."
        )

    metric = options.get("multivariate_metric", "Mattes")
    weight = float(options.get("multivariate_weight", 0.5))
    sampling = int(options.get("multivariate_sampling", 32))
    return [
        (metric, fixed, moving, weight, sampling)
        for fixed, moving in zip(fixed_extras, moving_extras, strict=True)
    ]


def _registration_skull_strip_config(options: dict[str, Any] | None) -> dict[str, Any] | None:
    options = _flatten_registration_options(options)
    raw = None
    for key in _SKULL_STRIP_OPTION_KEYS:
        if key in options:
            raw = options.get(key)
            break

    if raw is None:
        enabled = options.get("skull_strip_enabled")
        if enabled is None:
            enabled = options.get("skullstrip_enabled")
        if enabled is None:
            return None
        raw = enabled

    if isinstance(raw, dict):
        cfg = dict(raw)
        enabled = cfg.get("enabled", True)
    else:
        enabled = raw
        cfg = {}

    if not _normalize_bool(enabled):
        return None

    method = (
        cfg.get("method")
        or options.get("skull_strip_method")
        or options.get("skullstrip_method")
        or options.get("brain_extraction_method")
        or "fsl"
    )
    cfg["method"] = _normalize_skull_strip_method(method)
    cfg["strip_moving"] = _normalize_bool(cfg.get("strip_moving", options.get("skull_strip_moving", True)))
    cfg["strip_fixed"] = _normalize_bool(cfg.get("strip_fixed", options.get("skull_strip_fixed", True)))
    cfg["use_gpu"] = cfg.get("use_gpu", options.get("skull_strip_use_gpu", options.get("use_gpu", False)))
    cfg["mask_input"] = cfg.get("mask_input", options.get("skull_strip_mask_input", "b0"))
    return cfg


def _strip_for_registration(
    config,
    logger: logging.Logger,
    image_path: Path,
    output_dir: Path,
    label: str,
    skull_cfg: dict[str, Any],
    nthreads: int,
    force: bool = False,
) -> Path:
    """Return a skull-stripped copy for transform estimation only."""
    from .mask import BrainMaskingStep

    image_path = Path(image_path)
    if not image_path.exists():
        raise ProcessingError(f"Cannot skull-strip missing registration {label} image: {image_path}")

    strip_dir = output_dir / "registration_skullstrip" / label
    strip_dir.mkdir(parents=True, exist_ok=True)
    method = str(skull_cfg.get("method", "fsl"))
    logger.info(
        f"Skull-stripping registration {label} image with {method}: {image_path.name}"
    )
    step = BrainMaskingStep(
        config=config,
        logger=logger,
        provenance=None,
        method=method,
        nthreads=nthreads,
        apply_mask=True,
        mask_input=str(skull_cfg.get("mask_input", "b0")),
        use_gpu=skull_cfg.get("use_gpu"),
    )
    result = step.run(image_path, strip_dir, force=force, nthreads=nthreads)
    stripped_path = Path(result.img if hasattr(result, "img") else result)
    if not stripped_path.exists():
        raise ProcessingError(
            f"Skull stripping did not produce a registration {label} image: {stripped_path}"
        )
    return stripped_path


def prepare_registration_images(
    config,
    logger: logging.Logger,
    moving: Path,
    fixed: Path,
    output_dir: Path,
    options: dict[str, Any] | None,
    nthreads: int,
    force: bool = False,
) -> tuple[Path, Path, bool]:
    """
    Optionally skull-strip moving/fixed images for transform estimation.

    The returned paths must only be used to estimate the transform. Downstream
    transform application should still use the original moving image.
    """
    skull_cfg = _registration_skull_strip_config(options)
    moving_for_reg = Path(moving)
    fixed_for_reg = Path(fixed)
    if not skull_cfg:
        return moving_for_reg, fixed_for_reg, False

    changed = False
    if skull_cfg.get("strip_moving", True):
        moving_for_reg = _strip_for_registration(
            config, logger, moving_for_reg, output_dir, "moving", skull_cfg, nthreads, force=force
        )
        changed = True
    if skull_cfg.get("strip_fixed", True):
        fixed_for_reg = _strip_for_registration(
            config, logger, fixed_for_reg, output_dir, "fixed", skull_cfg, nthreads, force=force
        )
        changed = True
    return moving_for_reg, fixed_for_reg, changed


def prepare_multivariate_registration_images(
    config,
    logger: logging.Logger,
    fixed_images: list[Path],
    moving_images: list[Path],
    output_dir: Path,
    options: dict[str, Any] | None,
    nthreads: int,
    force: bool = False,
) -> tuple[list[Path], list[Path]]:
    """Apply the registration-only skull-strip policy to extra metric pairs."""
    if len(fixed_images) != len(moving_images):
        raise ProcessingError(
            "Multivariate fixed and moving registration images must have "
            "matching lengths."
        )

    prepared_fixed: list[Path] = []
    prepared_moving: list[Path] = []
    for index, (fixed, moving) in enumerate(zip(fixed_images, moving_images, strict=True)):
        moving_reg, fixed_reg, _ = prepare_registration_images(
            config,
            logger,
            Path(moving),
            Path(fixed),
            Path(output_dir) / "registration_multivariate" / str(index),
            options,
            nthreads,
            force=force,
        )
        prepared_fixed.append(fixed_reg)
        prepared_moving.append(moving_reg)
    return prepared_fixed, prepared_moving


def _ensure_fsl_registration_nifti(
    image_path: Path,
    output_dir: Path,
    label: str,
    logger: logging.Logger,
    force: bool = False,
) -> Path:
    """Convert MGH/MGZ registration inputs to NIfTI for reliable FSL I/O."""
    image_path = Path(image_path)
    if image_path.suffix.lower() not in {".mgh", ".mgz"}:
        return image_path

    output_path = output_dir / f"fsl_{label}_{image_path.stem}.nii.gz"
    if output_path.exists() and not force and check_nifti_integrity(output_path):
        return output_path

    logger.info(
        f"Converting FSL registration {label} from {image_path.suffix} to NIfTI: "
        f"{output_path.name}"
    )
    try:
        source = nib.load(str(image_path))
        converted = nib.Nifti1Image.from_image(source)
        nib.save(converted, str(output_path))
    except Exception as exc:
        raise ProcessingError(
            f"Could not convert FSL registration {label} image to NIfTI: "
            f"{image_path}"
        ) from exc

    if not check_nifti_integrity(output_path):
        raise ProcessingError(
            f"FSL registration {label} conversion produced an invalid NIfTI: "
            f"{output_path}"
        )
    return output_path


def _coregistration_output_reference(
    input_image: Path,
    registration_target: Path,
    application_fixed: Path | None,
    output_resolution: str | float,
) -> Path:
    """Resolve the grid used when applying a coregistration transform."""
    if str(output_resolution).lower() in {"dwi", "native"}:
        return Path(input_image)
    if application_fixed is not None:
        return Path(application_fixed)
    return Path(registration_target)


def _spatial_grids_match(first: Path, second: Path, atol: float = 1e-5) -> bool:
    """Return whether two NIfTI images use the same 3D lattice and affine."""
    first_image = nib.load(str(first))
    second_image = nib.load(str(second))
    return (
        first_image.shape[:3] == second_image.shape[:3]
        and np.allclose(first_image.affine, second_image.affine, rtol=1e-5, atol=atol)
    )


def _mrtrix_header_alignment_matches(
    output_file: Path,
    input_file: Path,
    transform_file: Path,
    atol: float = 1e-5,
) -> bool:
    """Return whether MRtrix applied a linear transform without regridding.

    Without ``-template``, ``mrtransform -linear`` retains the input voxel
    array and composes the inverse of MRtrix's fixed-to-moving transform into
    the image header.  This deliberately changes the affine, so native output
    must not be compared with the input using :func:`_spatial_grids_match`.
    """
    try:
        output_image = nib.load(str(output_file))
        input_image = nib.load(str(input_file))
        transform = np.asarray(np.loadtxt(transform_file), dtype=float)
    except (OSError, ValueError):
        return False
    if output_image.shape != input_image.shape:
        return False

    if transform.shape == (3, 4):
        transform = np.vstack([transform, [0.0, 0.0, 0.0, 1.0]])
    if transform.shape != (4, 4) or not np.all(np.isfinite(transform)):
        return False

    try:
        expected_affine = np.linalg.inv(transform) @ input_image.affine
    except np.linalg.LinAlgError:
        return False
    return np.allclose(
        output_image.affine,
        expected_affine,
        rtol=1e-5,
        atol=atol,
    )


def _ants_affine_to_ras_matrix(transform_file: Path) -> np.ndarray:
    """Read an ANTs/ITK affine and return its moving-to-fixed RAS matrix.

    ANTs stores the affine used by image resampling as a fixed-to-moving
    (output-to-input) pull transform.  Header-only registration needs the
    opposite, moving-to-fixed mapping before composing it with the input
    voxel-to-world affine.
    """
    import ants as antspy

    transform = antspy.read_transform(str(transform_file))
    parameters = np.asarray(transform.parameters, dtype=float)
    fixed_parameters = np.asarray(transform.fixed_parameters, dtype=float)
    if parameters.size != 12 or fixed_parameters.size < 3:
        raise ProcessingError(
            "Header-only coregistration requires a 3D affine ANTs transform; "
            f"got {parameters.size} parameters from {transform_file}."
        )

    linear = parameters[:9].reshape(3, 3)
    if not np.allclose(linear.T @ linear, np.eye(3), rtol=1e-5, atol=1e-5) or not np.isclose(
        np.linalg.det(linear), 1.0, rtol=1e-5, atol=1e-5
    ):
        raise ProcessingError(
            "Header-only coregistration received a transform containing scale, shear, "
            f"or reflection: {transform_file}"
        )
    translation = parameters[9:12]
    center = fixed_parameters[:3]
    itk_lps = np.eye(4, dtype=float)
    itk_lps[:3, :3] = linear
    itk_lps[:3, 3] = translation + center - linear @ center
    lps_ras = np.diag([-1.0, -1.0, 1.0, 1.0])
    fixed_to_moving_ras = lps_ras @ itk_lps @ lps_ras
    return np.linalg.inv(fixed_to_moving_ras)


def _write_header_registered_image(
    input_file: Path,
    output_file: Path,
    world_transform: np.ndarray,
) -> Path:
    """Copy voxel data unchanged and compose a rigid transform into qform/sform."""
    source = nib.load(str(input_file))
    new_affine = np.asarray(world_transform, dtype=float) @ source.affine
    output = nib.Nifti1Image(np.asanyarray(source.dataobj), new_affine, source.header.copy())
    qform_code = int(source.header["qform_code"]) or 1
    sform_code = int(source.header["sform_code"]) or 1
    output.set_qform(new_affine, code=qform_code)
    output.set_sform(new_affine, code=sform_code)
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    nib.save(output, str(output_file))
    return Path(output_file)


def _apply_mrtrix_header_transform(
    input_file: Path,
    output_file: Path,
    itk_transform: Path,
    mrtrix_transform: Path,
    nthreads: int,
) -> np.ndarray:
    """Apply a rigid ITK transform to an image header without reslicing data."""
    # mrtransform -linear uses the reverse (output/fixed -> input/moving)
    # scanner-space convention. ANTsPy writes a binary ITK .mat that cannot be
    # consumed by transformconvert's text-only itk_import, so decode it and
    # write the required MRtrix matrix explicitly.
    moving_to_fixed = _ants_affine_to_ras_matrix(itk_transform)
    fixed_to_moving = np.linalg.inv(moving_to_fixed)
    Path(mrtrix_transform).parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(mrtrix_transform, fixed_to_moving, fmt="%.15g")
    mrtrix.mrtransform(
        in_file=input_file,
        out_file=output_file,
        linear_transform=mrtrix_transform,
        template=None,
        interp=None,
        nthreads=nthreads,
        force=True,
    )
    return (
        nib.load(str(output_file)).affine
        @ np.linalg.inv(nib.load(str(input_file)).affine)
    )


def _candidate_freesurfer_subject_ids(context: dict | None, input_image=None, options: dict[str, Any] | None = None):
    options = options or {}
    explicit = options.get("subject_id") or options.get("fs_subject_id") or options.get("freesurfer_subject_id")
    if explicit:
        yield str(explicit)

    if context:
        for key in ("freesurfer_subject_id", "fs_subject_id"):
            if context.get(key):
                yield str(context[key])

    sub = context.get("subject") if context else None
    ses = context.get("session") if context else None
    if not sub and hasattr(input_image, "entities"):
        sub = input_image.entities.get("sub")
    if not ses and hasattr(input_image, "entities"):
        ses = input_image.entities.get("ses")

    if sub:
        sub = str(sub)
        values = []
        if not sub.startswith("sub-"):
            values.append(f"sub-{sub}")
        values.append(sub)
        for value in values:
            if ses and "_ses-" not in value:
                yield f"{value}_ses-{ses}"
            yield value


def _resolve_freesurfer_subject(config, context: dict | None, input_image=None, options: dict[str, Any] | None = None):
    options = options or {}

    if context and context.get("freesurfer_dir"):
        fs_subject_dir = Path(context["freesurfer_dir"])
        return fs_subject_dir.parent, fs_subject_dir.name

    subjects_dir = (
        options.get("subjects_dir")
        or options.get("freesurfer_subjects_dir")
        or _first_config_value(
            config,
            (
                "dmri.preprocessing.coregistration.subjects_dir",
                "dmri.preprocessing.coregistration.options.subjects_dir",
                "dmri.preprocessing.coregistration.freesurfer_subjects_dir",
                "anat.preprocessing.recon_all.subjects_dir",
                "anat.recon_all.subjects_dir",
                "freesurfer.subjects_dir",
            ),
        )
    )
    if subjects_dir:
        subjects_dir = Path(subjects_dir)
    else:
        try:
            subjects_dir = resolve_freesurfer_subjects_dir(config)
        except ValueError:
            subjects_dir = None

    if not subjects_dir:
        return None, None

    seen = set()
    for subject_id in _candidate_freesurfer_subject_ids(context, input_image, options):
        if subject_id in seen:
            continue
        seen.add(subject_id)
        if (subjects_dir / subject_id).exists():
            return subjects_dir, subject_id

    # Return the most specific candidate for a clearer downstream error even if
    # the directory does not exist yet.
    candidates = list(_candidate_freesurfer_subject_ids(context, input_image, options))
    return subjects_dir, candidates[-1] if candidates else None


def _resolve_freesurfer_anatomical_mgz(subject_dir: Path) -> Path | None:
    """Return the best FreeSurfer anatomical MGZ for registration reference."""
    mri_dir = Path(subject_dir) / "mri"
    for name in ("orig.mgz", "native.mgz"):
        candidate = mri_dir / name
        if candidate.exists():
            return candidate
    return None


def _ensure_freesurfer_orig_mgz(subject_dir: Path, logger: logging.Logger) -> Path | None:
    """Ensure bbregister can read mri/orig.mgz for recon-all-clinical subjects."""
    mri_dir = Path(subject_dir) / "mri"
    orig = mri_dir / "orig.mgz"
    native = mri_dir / "native.mgz"
    if orig.exists():
        return orig
    if not native.exists():
        return None

    try:
        orig.symlink_to(native.name)
        logger.info(f"Created FreeSurfer orig.mgz symlink to native.mgz for {subject_dir.name}.")
    except Exception as e:
        logger.warning(
            f"Could not symlink FreeSurfer orig.mgz to native.mgz ({e}); copying native.mgz instead."
        )
        shutil.copy2(native, orig)
    return orig


def _registration_path(directory, entities, source, target, description, extension):
    transform_entities = {key: value for key, value in entities.items() if key != "space"}
    transform_entities.update({"from": source, "to": target, "mode": "image", "desc": description})
    return directory / build_bids_name(transform_entities, suffix="xfm", extension=extension)


def _describe_registration(path, source, target, reference, method, moving=None):
    """Record the image mapping while preserving backend-specific storage conventions."""
    from ...core.utils import get_nifti_stem

    sidecar = path.with_name(get_nifti_stem(path) + ".json")
    if not path.is_file() or sidecar.exists():
        return
    metadata = {
        "Description": f"{method} image-registration transform.",
        "From": source,
        "To": target,
        "ReferenceImage": Path(reference).name,
        "SoftwareName": method,
    }
    if moving is not None:
        metadata["MovingImage"] = Path(moving).name
    with staged_output(sidecar) as staged:
        staged.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


class NonlinearRegistrationStep(BaseProcessingStep):
    """
    Nonlinear registration (SyN) to a template.
    output: warped image and warp field.
    """

    def __init__(
        self,
        config,
        logger=None,
        provenance=None,
        template: Path | None = None,
        method: str = "ants",
        options: dict[str, Any] | None = None,
        save_transforms: bool = True,
        space_entity: str | None = None,
    ):
        super().__init__(config, logger, provenance)
        self.template = template # If None, must be in config or passed in run
        self.method = str(method or "ants").lower()
        self.options = _flatten_registration_options(options)
        self.save_transforms = save_transforms
        self.space_entity = str(space_entity or "Standard")

    def run(self, first_arg, output_dir: Path, template: Path | None=None, **kwargs) -> Any:
        context, input_image = self.unpack_input(first_arg)
        if not input_image:
             raise ValidationError("No input image for nonlinear registration.")

        target = template or self.template or self.config.get("template")
        if not target:
             # Default to MNI?
             # For now require explicit template
             self.logger.warning("No template specified for NonlinearRegistration. Skipping.")
             return context if context else input_image

        target = Path(target)
        if not target.exists():
               raise ValidationError(f"Template not found: {target}")

        output_dir = self.get_step_output_dir(output_dir)
        entities = input_image.entities.copy() if hasattr(input_image, 'entities') else {}

        # New name
        # MNI or template space?
        # Usually 'space-MNI152NLin2009cAsym' etc.
        # Let's assume generic 'space-template' or just update desc.
        # "anat_proc" usually produces '..._space-MNI..._desc-preproc_T1w.nii.gz'

        # We'll rely on config to enforce naming if strict, else generic:
        source_space = entities.get("space") or "orig"
        entities['space'] = kwargs.get("space_entity", self.space_entity)

        output_img = output_dir / build_bids_name({**entities, "desc": "norm"})
        output_transform = output_dir / build_bids_name({**entities, "desc": "norm", "suffix": "transform"})
        method = str(kwargs.get("method", self.method) or "ants").lower()
        options = dict(self.options)
        options.update(_flatten_registration_options(kwargs.get("options", {}) or {}))
        nthreads = kwargs.get("nthreads", getattr(self.config, "n_cpus", 1))

        transform_ref: Path | None = None
        transform_kind = method
        legacy_transform = output_transform
        extension = ".nii.gz"
        if method == "fsl":
            legacy_transform = output_transform.with_suffix("").with_suffix(".mat")
            extension = ".mat"
        elif method == "ants":
            extension = ".h5"
        elif method == "fireants" and options.get("transform_type") in {"rigid", "affine"}:
            extension = ".mat"
        if method in {"fnirt", "mmorf", "mmorph"}:
            legacy_transform = output_dir / (output_transform.name + "_warp.nii.gz")
        expected_transform = _registration_path(
            output_dir, entities, source_space, entities["space"], "norm", extension
        )
        in_p = self._extract_path(input_image)
        latest_input = max(in_p.stat().st_mtime_ns, target.stat().st_mtime_ns)
        can_reuse_image = (
            not kwargs.get("force", False)
            and output_img.is_file()
            and output_img.stat().st_mtime_ns >= latest_input
        )
        if method == "ants" and can_reuse_image and not expected_transform.is_file():
            affine = Path(f"{output_transform}0GenericAffine.mat")
            warp = Path(f"{output_transform}1Warp.nii.gz")
            if all(part.is_file() and part.stat().st_mtime_ns >= latest_input for part in (affine, warp)):
                with staged_output(expected_transform) as staged:
                    ants.collapse_transforms(
                        target, [warp, affine], staged, collapse="composite", nthreads=nthreads
                    )
        if (method != "ants" and can_reuse_image and not expected_transform.is_file()
                and legacy_transform.is_file() and legacy_transform.stat().st_mtime_ns >= latest_input):
            expected_transform = legacy_transform
        transform_ref = expected_transform

        if can_reuse_image and expected_transform.is_file() and expected_transform.stat().st_mtime_ns >= latest_input:
             self.logger.info(f"Skipping nonlinear registration (exists): {output_img}")
        else:
             moving_for_reg = in_p
             fixed_for_reg = target
             moving_for_reg, fixed_for_reg, registration_inputs_stripped = prepare_registration_images(
                 self.config,
                 self.logger,
                 moving_for_reg,
                 fixed_for_reg,
                 output_dir,
                 options,
                 nthreads,
                 force=kwargs.get("force", False),
             )
             if method == "ants":
                 transform_type = str(options.get("transform_type", "SyN"))
                 interpolator = str(options.get("interpolation", "linear"))
                 warped, transforms = ants.registration(
                     fixed_file=fixed_for_reg,
                     moving_file=moving_for_reg,
                     out_prefix=output_transform,
                     transform_type=transform_type,
                     interpolator=interpolator,
                     nthreads=nthreads,
                     **{
                         k: v for k, v in options.items()
                         if k not in {"transform_type", "interpolation"} | _ALL_SKULL_STRIP_OPTION_KEYS
                     }
                 )

                 if registration_inputs_stripped:
                     ants.apply_transforms(
                         fixed_file=fixed_for_reg,
                         moving_file=in_p,
                         out_file=output_img,
                         transforms=transforms,
                         interpolator=interpolator,
                         nthreads=nthreads,
                     )
                 else:
                     publish_file(Path(warped), output_img)
                 with staged_output(expected_transform) as staged:
                     ants.collapse_transforms(
                         fixed_for_reg, [Path(path) for path in transforms], staged,
                         collapse="composite", nthreads=nthreads,
                     )
             elif method in {"fnirt", "mmorf", "mmorph"}:
                 fsl.nonlinear_registration(
                     fixed_for_reg, moving_for_reg, expected_transform,
                     method=method, nthreads=nthreads, force=True,
                     options={k: v for k, v in options.items()
                              if k not in {"interpolation"} | _ALL_SKULL_STRIP_OPTION_KEYS},
                 )
                 fsl.applywarp(in_p, target, output_img, warp=expected_transform,
                               interp=options.get("interpolation", "trilinear"), force=True)
             elif method == "fireants":
                 fireants.registration(
                     fixed_for_reg,
                     moving_for_reg,
                     expected_transform,
                     **{
                         k: v for k, v in options.items()
                         if k not in {"interpolation"} | _ALL_SKULL_STRIP_OPTION_KEYS
                     },
                 )
                 ants.apply_transforms(
                     fixed_file=target,
                     moving_file=in_p,
                     out_file=output_img,
                     transforms=[expected_transform],
                     interpolator=str(options.get("interpolation", "linear")),
                     nthreads=nthreads,
                 )
             elif method == "fsl":
                 output_mat = expected_transform
                 flirt_out = output_img
                 if registration_inputs_stripped:
                     flirt_out = output_dir / f"{output_img.stem}_registration_estimate.nii.gz"
                 flirt_opts: dict[str, Any] = {}
                 if "interpolation" in options:
                     flirt_opts["interp"] = options["interpolation"]
                 for key, value in options.items():
                     if key in {"dof", "cost", "interpolation", "output_resolution"} | _ALL_SKULL_STRIP_OPTION_KEYS:
                         continue
                     flirt_opts[key] = value

                 fsl.flirt(
                     in_file=moving_for_reg,
                     ref_file=fixed_for_reg,
                     out_file=flirt_out,
                     omat=output_mat,
                     dof=int(options.get("dof", 6)),
                     cost=str(options.get("cost", "normmi")),
                     extra_opts=flirt_opts or None,
                     force=True,
                 )
                 if registration_inputs_stripped:
                     fsl.flirt(
                         in_file=in_p,
                         ref_file=fixed_for_reg,
                         out_file=output_img,
                         extra_args=f"-applyxfm -init {quote_arg(output_mat)} -interp {options.get('interpolation', 'trilinear')}",
                         force=True,
                     )
             else:
                 raise ValidationError(f"Unsupported normalization method: {method}")

        if "_xfm." in expected_transform.name:
            _describe_registration(
                expected_transform, source_space, entities["space"], target, method,
                self._extract_path(input_image),
            )

        result = ImageFile(img=output_img, entities=entities)

        if context:
             context["current_image"] = result
             if transform_ref is not None:
                 context["template_transform"] = transform_ref
                 context["template_transform_type"] = transform_kind
             return context
        return result


# Option keys consumed by CoregistrationStep itself. Anything else in the
# coregistration options is passed through to FLIRT (``extra_opts``) or to
# ANTs registration as keyword arguments.
_COREG_KNOWN_OPTION_KEYS = frozenset({
    'dof', 'cost', 'extra_args', 'output_resolution', 'interpolation',
    'enabled', 'reference_image', 'method', 'wm_seg_method',
    'apply_method', 'application_mode', 'transform_type', 'registration_fixed',
    'registration_moving', 'application_fixed', 'registration_fixed_extras',
    'registration_moving_extras', 'multivariate_metric',
    'multivariate_weight', 'multivariate_sampling',
    'supersynth_registration', 'supersynth_input', 'moving_image', 'fixed_image',
    'supersynth_mode', 'supersynth_device',
    'supersynth_sharpen_synths', 'supersynth_b0_threshold', 'force',
    'synthmorph_model', 'synthmorph_register_args',
    'synthmorph_apply_args', 'synthmorph_transform_ext',
}) | _ALL_SKULL_STRIP_OPTION_KEYS


@dataclass
class _CoregRun:
    """Working state of one ``CoregistrationStep.run`` call.

    Fields below ``# set only on some paths`` stay ``None`` unless the branch
    that produces them ran; later phases test them for ``None``.
    """

    context: dict | None
    input_image: Any
    in_path: Path
    is_dwi: bool
    entities: dict[str, Any]
    target: Any
    target_path: Path
    target_modality: str
    options: dict[str, Any]
    kwargs: dict[str, Any]
    new_desc: str = "coreg"

    fs_subjects_dir: Path | None = None
    fs_subject_id: str | None = None
    fs_reference_mgz: Path | None = None
    fs_registration_target: Path | None = None

    output_dir: Path | None = None
    apply_method: str = "native"
    application_mode: str = "resample"
    output_img: Path | None = None
    output_bvec: Path | None = None
    output_bval: Path | None = None
    source_space: str = ""
    target_space: str = ""
    output_transform: Path | None = None
    output_mat: Path | None = None
    mrtrix_transform: Path | None = None
    reg_lta: Path | None = None

    moving_for_reg: Path | None = None
    out_res: Any = "anatomical"
    registration_target: Any = None
    application_fixed: Path | None = None
    registration_moving: Path | None = None
    registration_fixed: Path | None = None
    output_grid_ref: Path | None = None
    mrtrix_native_header_alignment: bool = False

    should_run: bool = True
    nthreads: int = 1
    registration_inputs_stripped: bool = False
    dof: Any = 6
    cost: str = "normmi"
    fsl_opts: dict[str, Any] = field(default_factory=dict)

    # set only on some paths
    transform_file: Path | None = None
    ants_native_affine: Path | None = None
    prefix: list | None = None
    header_mrtrix_transform: Path | None = None
    header_world_transform: np.ndarray | None = None
    output_dat: Path | None = None
    synthmorph_lta: Path | None = None
    estimate_mat: Path | None = None
    itk_transform: Path | None = None
    mrtrix_rotated_bvecs: Path | None = None
    rotated_bvecs: Path | None = None
    chk_img: Any = None

    @property
    def force(self) -> bool:
        return self.kwargs.get("force", False)

    def transform_path(self, description: str, extension: str) -> Path:
        return _registration_path(
            self.output_dir, self.entities, self.source_space, self.target_space, description, extension
        )


def _infer_coregistration_target(context: dict, target_modality: str):
    """First T2w (for a T2w target) or T1w image in the context, else the other."""
    target = None
    if target_modality == "T2w":
        t2w = context.get('t2w_files', [])
        if t2w:
            target = t2w[0].img
        elif context.get('t1w_files'):
            target = context.get('t1w_files')[0].img

    if not target:
        t1w = context.get('t1w_files', [])
        if t1w:
            target = t1w[0].img
        elif context.get('t2w_files'):
            target = context.get('t2w_files')[0].img
    return target


def _dwi_gradient_files(input_image, in_path: Path):
    """b-vector and b-value files for a DWI, falling back to same-stem sidecars."""
    bvec_in = getattr(input_image, 'bvec', None)
    bval_in = getattr(input_image, 'bval', None)
    if not bvec_in or not bval_in:
        base_path = str(in_path).split(".nii")[0]
        candidate_bvec = Path(base_path + ".bvec")
        candidate_bval = Path(base_path + ".bval")
        if candidate_bvec.exists() and candidate_bval.exists():
            bvec_in = candidate_bvec
            bval_in = candidate_bval
    return bvec_in, bval_in


def _strip_nifti_extension(name: str) -> str:
    for ext in ['.nii.gz', '.nii']:
        if name.endswith(ext):
            return name[:-len(ext)]
    return name


def _find_structural_mask_near(target_img_path: Path) -> Path | None:
    """A brain mask stored beside the target, e.g. sub-01_T1w_mask.nii.gz."""
    parent = target_img_path.parent
    t_stem = target_img_path.name.split(".nii")[0]
    potential_masks = [
        parent / (t_stem + "_mask.nii.gz"),
        parent / (t_stem.replace("_T1w", "_desc-brain_mask")),  # sub-01_desc-brain_mask
        parent / (t_stem.replace("_T1w", "_desc-brain_mask.nii.gz")),
        parent / (t_stem + ".mask.nii.gz"),
    ]
    for pm in potential_masks:
        if pm.exists():
            return pm
    return None


class CoregistrationStep(BaseProcessingStep):
    """
    Coregistration step (Moving <-> Fixed).

    Methods:
    - 'ants': Uses ANTs registration (Rigid).
    - 'fsl': Uses FSL FLIRT.
    - 'freesurfer': Uses FreeSurfer bbregister (for B0/T1w scenarios mostly).
    - 'synthmorph': Uses FreeSurfer SynthMorph with a rigid or affine model.
    """

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance = None,
        method: Literal['ants', 'fsl', 'freesurfer', 'synthmorph'] = 'ants',
        options: dict[str, Any] | None = None,
    ):
        super().__init__(config, logger, provenance)
        normalized_method = str(method).strip().lower()
        if normalized_method == "mri_synthmorph":
            normalized_method = "synthmorph"
        self.method = normalized_method
        self.options = _flatten_registration_options(options)
        self.logger.info(f"Initialized CoregistrationStep with method: {self.method}")

    def validate_inputs(self, first_arg, **kwargs) -> None:
        pass

    def validate_outputs(self, result) -> None:
        pass

    def run(self, first_arg, output_dir: Path, target: Path | None=None, options: dict[str, Any] | None=None, target_modality: str = "T1w", **kwargs) -> Any:
        """Estimate a moving -> fixed transform and apply it to the input image.

        The work runs in phases that share one ``_CoregRun`` state object:
        resolve inputs, plan output names, prepare estimation images, decide
        whether outputs are current, register and apply (MRtrix or native
        backend), rotate b-vectors, build the result, verify it, carry the
        brain mask along, describe the transforms, and update the context.
        """
        s = self._resolve_inputs(first_arg, target, options, target_modality, kwargs)
        self._resolve_freesurfer_reference(s)
        self._plan_outputs(s, output_dir)
        self._prepare_estimation_images(s)
        self._plan_output_grid(s)
        s.should_run = self._outputs_need_update(s)

        # Get nthreads from kwargs or config
        s.nthreads = kwargs.get('nthreads', self.config.n_cpus)

        if s.should_run:
            self.logger.info(f"Running {self.method} coregistration with {s.nthreads} threads...")
            self.logger.info(f"Application method: {s.apply_method}")
            self._prepare_registration_inputs(s)
            self._resolve_registration_options(s)
            try:
                if s.apply_method == 'mrtrix' and s.application_mode != "header":
                    self._register_and_apply_with_mrtrix(s)
                else:
                    self._register_and_apply_natively(s)
            except Exception as e:
                 raise ProcessingError(f"Coregistration failed: {e}", step_name="coregistration") from e

            if s.is_dwi:
                self._rotate_bvecs(s)

        result = self._build_result(s)
        self._verify_output(s)
        self._carry_mask(s)
        self._describe_transforms(s)
        return self._update_context(s, result)

    # --- Phase: inputs -------------------------------------------------------

    def _resolve_inputs(self, first_arg, target, options, target_modality, kwargs) -> _CoregRun:
        context, input_image = self.unpack_input(first_arg)

        if input_image is None:
             raise ValidationError("No input image provided for coregistration.")

        if hasattr(input_image, 'img'):
            in_path = input_image.img
            # Check if this is DWIFile (or has bval attribute) to preserve type later
            is_dwi = isinstance(input_image, DWIFile) or (hasattr(input_image, 'bval') and input_image.bval is not None)
            entities = input_image.entities.copy() if hasattr(input_image, 'entities') else {}
        else:
            in_path = self._extract_path(input_image)
            is_dwi = False
            entities = {}

        if not in_path or not in_path.exists():
             raise ValidationError(f"Input image not found: {in_path}")

        # Try to infer target from context if not provided
        if not target and context:
             target = _infer_coregistration_target(context, target_modality)

        if not target:
             raise ProcessingError("CoregistrationStep requires a target image (reference).")

        target_path = self._extract_path(target)
        if not target_path.exists():
            raise ProcessingError(f"Coregistration target (reference) image not found: {target_path}")

        merged_options = dict(self.options)
        merged_options.update(_flatten_registration_options(options))
        return _CoregRun(
            context=context,
            input_image=input_image,
            in_path=in_path,
            is_dwi=is_dwi,
            entities=entities,
            target=target,
            target_path=target_path,
            target_modality=target_modality,
            options=merged_options,
            kwargs=kwargs,
        )

    def _resolve_freesurfer_reference(self, s: _CoregRun) -> None:
        """For bbregister, find the FreeSurfer subject and its anatomical MGZ."""
        uses_arbitrary_registration_pair = bool(
            s.options.get("registration_moving") and s.options.get("registration_fixed")
        )
        if self.method != "freesurfer" or uses_arbitrary_registration_pair:
            return
        s.fs_subjects_dir, s.fs_subject_id = _resolve_freesurfer_subject(
            self.config,
            s.context,
            input_image=s.input_image,
            options=s.options,
        )
        if not s.fs_subjects_dir or not s.fs_subject_id:
            raise ProcessingError(
                "FreeSurfer coregistration requires a resolvable SUBJECTS_DIR and subject ID. "
                "Set dmri.preprocessing.coregistration.options.subjects_dir or run anatomical recon-all first."
            )

        fs_subject_dir = s.fs_subjects_dir / s.fs_subject_id
        s.fs_reference_mgz = _resolve_freesurfer_anatomical_mgz(fs_subject_dir)
        if s.fs_reference_mgz is None:
            self.logger.warning(
                f"FreeSurfer anatomical reference not found under {fs_subject_dir / 'mri'} "
                "(checked orig.mgz, native.mgz). Falling back to target image."
            )
        elif s.fs_reference_mgz.name == "native.mgz":
            self.logger.info(
                f"FreeSurfer orig.mgz not found for {s.fs_subject_id}; using recon-all-clinical native.mgz."
            )
        self.logger.info(f"Using FreeSurfer subject for bbregister: {s.fs_subject_id} (SUBJECTS_DIR={s.fs_subjects_dir})")

    # --- Phase: output names -------------------------------------------------

    def _plan_outputs(self, s: _CoregRun, output_dir: Path) -> None:
        from ...core.utils import get_nifti_stem
        from ...io.bids import get_entities_from_path

        s.output_dir = self.get_step_output_dir(output_dir)
        options = s.options

        s.apply_method = options.get('apply_method', 'native').lower() # 'native' or 'mrtrix'
        s.application_mode = str(options.get("application_mode", "resample")).lower()
        if s.application_mode not in {"resample", "header"}:
            raise ProcessingError(
                f"Unknown coregistration application_mode={s.application_mode!r}; "
                "expected 'resample' or 'header'."
            )

        s.output_img = s.output_dir / build_bids_name({**s.entities, "desc": s.new_desc})
        s.output_bvec = s.output_img.with_suffix("").with_suffix(".bvec")
        s.output_bval = s.output_img.with_suffix("").with_suffix(".bval")

        target_entities = get_entities_from_path(s.target_path)
        s.source_space = s.entities.get("space") or s.entities.get("suffix") or "orig"
        s.target_space = target_entities.get("space") or target_entities.get("suffix") or s.target_modality

        s.output_transform = s.transform_path("coreg", "")
        s.output_mat = s.output_transform.with_suffix(".mat")
        s.mrtrix_transform = s.transform_path("coregMRtrix", ".txt")
        s.reg_lta = s.transform_path("coregFreeSurfer", ".lta")
        # Reuse transforms written under pre-BIDS names by earlier versions.
        legacy_prefix = s.output_dir / get_nifti_stem(
            build_bids_name({**s.entities, "desc": "coreg", "suffix": "transform"})
        )
        if s.output_img.is_file() and not s.force:
            if not s.output_mat.is_file() and legacy_prefix.with_suffix(".mat").is_file():
                s.output_transform = legacy_prefix
                s.output_mat = legacy_prefix.with_suffix(".mat")
            if not s.mrtrix_transform.is_file() and (s.output_dir / "transform_mrtrix.txt").is_file():
                s.mrtrix_transform = s.output_dir / "transform_mrtrix.txt"
            if not s.reg_lta.is_file() and (s.output_dir / "bbregister.lta").is_file():
                s.reg_lta = s.output_dir / "bbregister.lta"

    # --- Phase: estimation images --------------------------------------------

    def _prepare_estimation_images(self, s: _CoregRun) -> None:
        """Pick the moving image used to estimate the transform.

        Runs even when outputs are current: the mask transform may need it.
        """
        nthreads = s.kwargs.get('nthreads', self.config.n_cpus)

        if self.method == "freesurfer" and s.fs_reference_mgz is not None:
            s.fs_registration_target = s.output_dir / f"freesurfer_{s.fs_reference_mgz.stem}.nii.gz"
            if not s.fs_registration_target.exists() or s.force:
                self.logger.info(
                    f"Converting FreeSurfer {s.fs_reference_mgz.name} to NIfTI for registration reference..."
                )
                freesurfer.mri_convert(s.fs_reference_mgz, s.fs_registration_target)

        s.moving_for_reg = s.in_path
        if not s.is_dwi or s.options.get("registration_moving"):
            return
        moving_choice = str(s.options.get("moving_image") or "auto").lower()
        if moving_choice == "supersynth":
            raise ProcessingError(
                "moving_image: supersynth requires the pipeline to prepare the synthetic "
                "image (registration_moving); none was provided."
            )
        if moving_choice == "auto":
            use_mean_dwi = s.target_modality in ["T1w", "T2w"]
        elif moving_choice in {"mean_dwi", "mean_b0"}:
            use_mean_dwi = moving_choice == "mean_dwi"
        else:
            raise ValidationError(
                f"Unknown coregistration moving_image={s.options.get('moving_image')!r}; "
                f"expected one of: auto, {', '.join(MOVING_IMAGE_CHOICES)}."
            )
        # Modality-specific reference extraction
        if use_mean_dwi:
            self.logger.info(f"Moving image: mean of diffusion-weighted volumes (target {s.target_modality})...")
            avg_dwi_path = s.output_dir / "temp_avg_dwi_ref.nii.gz"
            if not avg_dwi_path.exists() or s.force:
                mrtrix.dwiextract(s.input_image, avg_dwi_path, no_bzero=True, nthreads=nthreads, force=True)
                mrtrix.mrmath(avg_dwi_path, "mean", avg_dwi_path, axis=3, nthreads=nthreads, force=True)
            s.moving_for_reg = avg_dwi_path
        else:
            self.logger.info(f"Moving image: mean b0 (target {s.target_modality})...")
            avg_b0_path = s.output_dir / "temp_avg_b0_ref.nii.gz"
            if not avg_b0_path.exists() or s.force:
                try:
                    mrtrix.dwiextract(s.input_image, avg_b0_path, bzero=True, nthreads=nthreads, force=True)
                    mrtrix.mrmath(avg_b0_path, "mean", avg_b0_path, axis=3, nthreads=nthreads, force=True)
                except Exception as e:
                    self.logger.warning(f"MRtrix extraction failed: {e}. Falling back to total series mean via fslmaths.")
                    run_cmd(f"fslmaths {quote_arg(s.in_path)} -Tmean {quote_arg(avg_b0_path)}", label="calculate_total_mean_ref")
            s.moving_for_reg = avg_b0_path

    # --- Phase: output grid --------------------------------------------------

    def _plan_output_grid(self, s: _CoregRun) -> None:
        """Validate the mode/resolution pair and resolve the estimation pair and output grid."""
        options = s.options
        s.out_res = parse_coregistration_resolution(options.get('output_resolution', 'anatomical'))
        if s.application_mode == "header":
            transform_type = str(options.get("transform_type", "Rigid"))
            if self.method != "ants":
                raise ProcessingError("Header-only coregistration currently requires method: ants.")
            if transform_type.lower() != "rigid":
                raise ProcessingError(
                    "Header-only coregistration requires transform_type: Rigid; "
                    f"got {transform_type!r}."
                )
            if s.out_res not in {"dwi", "native"}:
                raise ProcessingError(
                    "Header-only coregistration preserves the DWI grid and therefore "
                    "requires output_resolution: native (or dwi). Use "
                    "application_mode: resample for anatomical-resolution output."
                )
        s.registration_target = s.fs_registration_target or s.target
        s.application_fixed = Path(options["application_fixed"]) if options.get("application_fixed") else None
        if s.application_fixed and not s.application_fixed.exists():
            raise ProcessingError(f"Transform application reference not found: {s.application_fixed}")
        s.registration_moving = Path(options["registration_moving"]) if options.get("registration_moving") else None
        if s.registration_moving:
            if not s.registration_moving.exists():
                raise ProcessingError(f"Registration moving image not found: {s.registration_moving}")
            self.logger.info(f"Using alternate moving image for transform estimation: {s.registration_moving.name}")
            s.moving_for_reg = s.registration_moving

        s.registration_fixed = Path(options["registration_fixed"]) if options.get("registration_fixed") else None
        if s.registration_fixed:
            if not s.registration_fixed.exists():
                raise ProcessingError(f"Registration fixed image not found: {s.registration_fixed}")
            self.logger.info(f"Using alternate fixed image for transform estimation: {s.registration_fixed.name}")
            s.registration_target = s.registration_fixed
            s.target_path = s.registration_fixed
            s.target = s.registration_fixed

        if s.out_res in {'dwi', 'native'}:
             self.logger.info(
                 "Native output mode: estimating registration against the original "
                 f"full-resolution {s.target_modality}; output-grid handling is deferred "
                 "until transform application."
             )

        # The output geometry is distinct from the images used to estimate the
        # transform. Resampling back to the native grid uses the exact input
        # DWI lattice. MRtrix native application instead retains the voxel
        # array and moves that lattice into anatomical space via its header.
        s.output_grid_ref = _coregistration_output_reference(
            s.in_path,
            s.registration_target,
            s.application_fixed,
            s.out_res,
        )
        if isinstance(s.out_res, float) or s.out_res == "dwi-spacing":
            if s.out_res == "dwi-spacing":
                source = nib.load(s.in_path)
                target_grid = nib.load(s.output_grid_ref)
                axes = nib.orientations.ornt_transform(
                    nib.orientations.io_orientation(source.affine),
                    nib.orientations.io_orientation(target_grid.affine),
                )
                order = np.argsort(axes[:, 0])
                spacing = tuple(nib.affines.voxel_sizes(source.affine)[order])
            else:
                spacing = (s.out_res,) * 3
            s.output_grid_ref = _anatomical_spacing_reference(
                s.output_grid_ref, spacing, s.output_dir / "coreg_sampling_grid.nii.gz"
            )
        s.mrtrix_native_header_alignment = (
            s.apply_method == "mrtrix"
            and s.application_mode != "header"
            and s.out_res in {"dwi", "native"}
        )
        if s.out_res in {"dwi", "native"}:
            if s.mrtrix_native_header_alignment:
                self.logger.info(
                    "Native MRtrix mode: retaining the DWI voxel array and applying "
                    "the registration through its image header."
                )
            else:
                self.logger.info(
                    "Native resolution mode: applying the transform on the exact input "
                    f"DWI grid ({s.output_grid_ref.name})."
                )

    # --- Phase: skip check ---------------------------------------------------

    def _outputs_need_update(self, s: _CoregRun) -> bool:
        """Return False only when the existing output is intact and current."""
        output_img = s.output_img
        if not output_img.exists() or s.force:
            return True
        input_image = s.input_image
        # 0. Check Integrity
        if not check_nifti_integrity(output_img):
             self.logger.warning(f"Output file corrupted: {output_img}. Re-running.")
             return True
        if s.is_dwi and getattr(input_image, "bvec", None) and input_image.bvec.exists() and not s.output_bvec.exists():
             self.logger.info(f"Coregistered DWI exists but rotated bvec is missing: {s.output_bvec}. Re-running.")
             return True
        if s.is_dwi and getattr(input_image, "bval", None) and input_image.bval.exists() and not s.output_bval.exists():
             self.logger.info(f"Coregistered DWI exists but bval sidecar is missing: {s.output_bval}. Re-running.")
             return True

        # Check timestamps: if input is newer than output, we MUST re-run
        in_mtime = s.in_path.stat().st_mtime
        out_mtime = output_img.stat().st_mtime

        # Check dimensions consistency (especially for Outlier Removal re-runs)
        dims_consistent = True
        try:
            in_shape = nib.load(s.in_path).shape
            out_shape = nib.load(output_img).shape
            # For 4D DWI, check 4th dim. For 3D, check all?
            # Main issue is num volumes.
            if len(in_shape) != len(out_shape):
                dims_consistent = False
                self.logger.info(f"Dimension mismatch (Rank: {len(in_shape)} vs {len(out_shape)}). Re-running.")
            elif len(in_shape) == 4 and len(out_shape) == 4:
                if in_shape[3] != out_shape[3]:
                    dims_consistent = False
                    self.logger.info(f"Dimension mismatch (In: {in_shape[3]}, Out: {out_shape[3]}). Re-running.")
            expected_image = nib.load(str(s.output_grid_ref))
            expected_spatial_shape = expected_image.shape[:3]
            if s.mrtrix_native_header_alignment:
                grid_matches = (
                    s.mrtrix_transform.exists()
                    and _mrtrix_header_alignment_matches(
                        output_img,
                        s.in_path,
                        s.mrtrix_transform,
                    )
                )
            else:
                grid_matches = (
                    out_shape[:3] == expected_spatial_shape
                    and (
                        s.application_mode == "header"
                        or np.allclose(
                            nib.load(str(output_img)).affine,
                            expected_image.affine,
                            rtol=1e-5,
                            atol=1e-5,
                        )
                    )
                )
            if not grid_matches:
                dims_consistent = False
                self.logger.info(
                    "Coregistration output geometry mismatch "
                    f"(output={out_shape[:3]}, expected={expected_spatial_shape}). Re-running."
                )
        except Exception as e:
            # If read fails, assume incompatible/bad output
            self.logger.warning(f"Could not check dimensions: {e}. Re-running.")
            dims_consistent = False

        if not dims_consistent or in_mtime > out_mtime:
            if in_mtime > out_mtime:
                 self.logger.info(f"Input ({s.in_path.name}) is newer than output. Re-running coregistration.")
                 self.logger.info(f"Debug: Input mtime={in_mtime}, Output mtime={out_mtime}, Diff={in_mtime-out_mtime:.2f}s")
            else:
                 self.logger.info("Dimension mismatch (or read error). Re-running coregistration.")
            return True
        # The transform also depends on the images it was estimated from
        # (e.g. SuperSynth proxies); rerun when any of them changed.
        for source in (s.target_path, s.registration_moving, s.registration_fixed, s.application_fixed):
            if source is not None and Path(source).is_file() and Path(source).stat().st_mtime > out_mtime:
                self.logger.info(f"Registration input ({Path(source).name}) is newer than output. Re-running coregistration.")
                return True
        self.logger.info(f"Skipping coregistration (output exists and is up-to-date): {output_img}")
        self.logger.debug(f"Debug: Input mtime={in_mtime}, Output mtime={out_mtime}, In Shape={in_shape}, Out Shape={out_shape}")
        return False

    # --- Phase: registration inputs and options ------------------------------

    def _prepare_registration_inputs(self, s: _CoregRun) -> None:
        """Optional skull stripping, multivariate channels, and FSL-readable copies."""
        options = s.options
        if self.method in {"ants", "fsl", "synthmorph"}:
            s.moving_for_reg, s.registration_target, s.registration_inputs_stripped = prepare_registration_images(
                self.config,
                self.logger,
                s.moving_for_reg,
                s.registration_target,
                s.output_dir,
                options,
                s.nthreads,
                force=s.force,
            )
            fixed_extras = options.get("registration_fixed_extras") or []
            moving_extras = options.get("registration_moving_extras") or []
            if fixed_extras or moving_extras:
                prepared_fixed_extras, prepared_moving_extras = (
                    prepare_multivariate_registration_images(
                        self.config,
                        self.logger,
                        [Path(path) for path in fixed_extras],
                        [Path(path) for path in moving_extras],
                        s.output_dir,
                        options,
                        s.nthreads,
                        force=s.force,
                    )
                )
                options["registration_fixed_extras"] = prepared_fixed_extras
                options["registration_moving_extras"] = prepared_moving_extras
        if self.method == "fsl":
            s.moving_for_reg = _ensure_fsl_registration_nifti(
                s.moving_for_reg,
                s.output_dir,
                "moving",
                self.logger,
                force=s.force,
            )
            s.registration_target = _ensure_fsl_registration_nifti(
                s.registration_target,
                s.output_dir,
                "fixed",
                self.logger,
                force=s.force,
            )

    def _resolve_registration_options(self, s: _CoregRun) -> None:
        """dof, cost (with optional BBR white-matter segmentation) and backend pass-through options."""
        options = s.options
        s.dof = options.get("dof", 6)
        s.cost = options.get("cost", "normmi")
        s.fsl_opts = {k: v for k, v in options.items() if k not in _COREG_KNOWN_OPTION_KEYS}

        # Setup BBR if requested
        if s.cost == 'bbr':
            try:
                from ..anat.segmentation import generate_wm_segmentation
                use_gpu = getattr(self.config, 'use_gpu', False)
                wm_seg = generate_wm_segmentation(
                    s.target,
                    s.output_dir,
                    method=options.get('wm_seg_method', 'fast'),
                    nthreads=s.nthreads,
                    gpu=use_gpu
                )
                s.fsl_opts['wmseg'] = wm_seg
            except Exception as e:
                self.logger.warning(f"BBR setup failed: {e}. Falling back to default cost function.")
                s.cost = "normmi"

    # --- Phase: register and apply via MRtrix --------------------------------

    def _register_and_apply_with_mrtrix(self, s: _CoregRun) -> None:
        """Estimate an FSL-format transform, then apply it with MRtrix (4D and gradients)."""
        self.logger.info(f"Executing Coregistration via MRtrix (Resolution: {s.out_res})...")

        # 1. Calculate Registration
        estimators = {
            "freesurfer": self._estimate_fsl_matrix_freesurfer,
            "ants": self._estimate_fsl_matrix_ants,
            "synthmorph": self._estimate_fsl_matrix_synthmorph,
        }
        estimate = estimators.get(self.method, self._estimate_fsl_matrix_flirt)
        transform_ref_image, transform_input_image = estimate(s)

        # 2. Apply via MRtrix
        output_dir, nthreads = s.output_dir, s.nthreads
        temp_mif_in = output_dir / "temp_input.mif"

        # Ensure Gradients are embedded in the MIF
        conv_kwargs = {'in_file': s.in_path, 'out_file': temp_mif_in, 'nthreads': nthreads, 'force': True}
        if s.is_dwi:
            bvec_in, bval_in = _dwi_gradient_files(s.input_image, s.in_path)
            if bvec_in and bval_in:
                conv_kwargs['in_bvec'] = bvec_in
                conv_kwargs['in_bval'] = bval_in

        mrtrix.mrconvert(**conv_kwargs)

        s.mrtrix_transform = output_dir / "transform_mrtrix.txt"
        mrtrix.transformconvert(
            in_transform=s.transform_file,
            out_mrtrix_transform=s.mrtrix_transform,
            operation="flirt_import",
            ref_image=transform_ref_image,
            in_image=transform_input_image,
            force=True
        )

        # Apply transform with STRIDES logic
        temp_mif_out = output_dir / "temp_output.mif"
        mt_kwargs = {
            'in_file': temp_mif_in,
            'out_file': temp_mif_out,
            'linear_transform': s.mrtrix_transform,
            'interp': s.options.get("interpolation", "linear").lower(),
            'nthreads': nthreads,
            'force': True
        }

        # Without -template MRtrix retains the voxel array and composes
        # the linear transform into the header. Anatomical output still
        # uses -template and is resliced onto the requested target grid.
        mt_kwargs.update(
            _mrtrix_coregistration_grid_options(s.output_grid_ref, s.out_res)
        )

        mrtrix.mrtransform(**mt_kwargs)

        # Export to NIfTI
        mrtrix.mrconvert(
            in_file=temp_mif_out,
            out_file=s.output_img,
            export_grad_fsl=(s.output_bvec, s.output_bval),
            nthreads=nthreads,
            force=True
        )

        if temp_mif_in.exists(): temp_mif_in.unlink()
        if temp_mif_out.exists(): temp_mif_out.unlink()

        s.mrtrix_rotated_bvecs = s.output_bvec

    def _estimate_fsl_matrix_freesurfer(self, s: _CoregRun):
        s.transform_file = s.output_mat
        if s.registration_moving or s.registration_fixed:
            freesurfer.mri_coreg(
                moving_file=s.moving_for_reg,
                reference_file=s.registration_target,
                out_lta=s.reg_lta,
                dof=int(s.dof),
                nthreads=s.nthreads,
                force=bool(s.force),
            )
            freesurfer.lta_to_fsl(
                s.reg_lta,
                s.transform_file,
                src=s.moving_for_reg,
                trg=s.registration_target,
                force=bool(s.force),
            )
        else:
            if not s.fs_subjects_dir or not s.fs_subject_id:
                raise ProcessingError(
                    "Unable to resolve FreeSurfer subject directory for bbregister."
                )
            fs_subject_dir = s.fs_subjects_dir / s.fs_subject_id
            if not _ensure_freesurfer_orig_mgz(fs_subject_dir, self.logger):
                raise ProcessingError(
                    f"FreeSurfer bbregister requires {fs_subject_dir / 'mri' / 'orig.mgz'} "
                    "or recon-all-clinical native.mgz."
                )

            fs_contrast = _bbregister_contrast(
                s.options,
                is_dwi=s.is_dwi,
                target_modality=s.target_modality,
            )

            freesurfer.bbregister(
                in_file=s.moving_for_reg,
                target_file=s.fs_subject_id,
                out_reg_file=s.reg_lta,
                contrast_type=fs_contrast,
                fsl_mat_out=s.transform_file,
                subjects_dir=s.fs_subjects_dir
            )

            if not s.transform_file.exists():
                 raise ProcessingError(
                      f"FreeSurfer bbregister did not produce FSL matrix transform: {s.transform_file}"
                 )
        return s.registration_target, s.moving_for_reg

    def _estimate_fsl_matrix_ants(self, s: _CoregRun):
        out_prefix = s.transform_path("coregAnts", "")
        s.transform_file = Path(str(out_prefix) + "0GenericAffine.mat")

        ants.registration(
            fixed_file=s.registration_target,
            moving_file=s.moving_for_reg,
            out_prefix=out_prefix,
            transform_type='Rigid',
            nthreads=s.nthreads
        )

        if not s.transform_file.exists():
             raise ProcessingError(f"ANTs registration failed to produce transform: {s.transform_file}")
        s.ants_native_affine = s.transform_file

        # Convert ANTs -> FSL for consistency
        fsl_mat = s.transform_path("coregFSL", ".mat")
        c3d.ants2fsl(s.registration_target, s.moving_for_reg, s.transform_file, fsl_mat)
        s.transform_file = fsl_mat
        return s.registration_target, s.moving_for_reg

    def _estimate_fsl_matrix_synthmorph(self, s: _CoregRun):
        self._run_synthmorph(s)
        s.transform_file = s.output_mat
        freesurfer.lta_to_fsl(
            s.synthmorph_lta,
            s.transform_file,
            src=s.in_path,
            trg=s.output_grid_ref,
            force=bool(s.force),
        )
        return s.output_grid_ref, s.in_path

    def _estimate_fsl_matrix_flirt(self, s: _CoregRun):
        s.transform_file = s.output_mat
        temp_reg_out = s.output_dir / "temp_flirt_calc.nii.gz"
        fsl.flirt(
            in_file=s.moving_for_reg,
            ref_file=s.registration_target,
            out_file=temp_reg_out,
            omat=s.transform_file,
            dof=s.dof,
            cost=s.cost,
            extra_opts=s.fsl_opts
        )
        if temp_reg_out.exists(): temp_reg_out.unlink()
        return s.registration_target, s.moving_for_reg

    def _run_synthmorph(self, s: _CoregRun) -> None:
        """Estimate SynthMorph's linear LTA (shared by both backends)."""
        model = _synthmorph_coregistration_model(s.options)
        s.synthmorph_lta = s.output_transform.with_suffix(".lta")
        freesurfer.mri_synthmorph_register(
            moving=s.moving_for_reg,
            target=s.registration_target,
            transform_out=s.synthmorph_lta,
            model=model,
            extra_args=str(s.options.get("synthmorph_register_args", "") or ""),
            overwrite=bool(s.force),
        )
        if not s.synthmorph_lta.exists():
             raise ProcessingError(
                 "SynthMorph registration did not create its linear LTA transform: "
                 f"{s.synthmorph_lta}"
             )

    # --- Phase: register and apply with each tool's own resampler ------------

    def _register_and_apply_natively(self, s: _CoregRun) -> None:
        appliers = {
            "ants": self._apply_native_ants,
            "fsl": self._apply_native_fsl,
            "freesurfer": self._apply_native_freesurfer,
            "synthmorph": self._apply_native_synthmorph,
        }
        apply = appliers.get(self.method)
        if apply is None:
            raise ValueError(f"Unknown coregistration method: {self.method}")
        apply(s)

    def _flirt_apply(self, s: _CoregRun, reference: Path) -> None:
        """Resample a 3D input onto ``reference`` with the FSL matrix in ``output_mat``."""
        fsl.flirt(
            in_file=s.in_path,
            ref_file=reference,
            out_file=s.output_img,
            extra_args=f"-applyxfm -init {quote_arg(s.output_mat)} -interp {s.options.get('interpolation', 'trilinear')}",
        )

    def _apply_xfm_4d(self, s: _CoregRun, reference: Path) -> None:
        """Resample a 4D input onto ``reference`` with the FSL matrix in ``output_mat``."""
        fsl.apply_xfm_4d(
            in_file=s.in_path,
            ref_file=reference,
            out_file=s.output_img,
            mat=s.output_mat,
            interp=s.options.get("interpolation", "trilinear")
        )

    def _apply_native_ants(self, s: _CoregRun) -> None:
        options = s.options
        transform_type = options.get("transform_type", "Rigid")
        warped, s.prefix = ants.registration(
            fixed_file=s.registration_target,
            moving_file=s.moving_for_reg,
            out_prefix=s.output_transform,
            transform_type=transform_type,
            nthreads=s.nthreads,
            multivariate_extras=_build_multivariate_extras(options),
            **{k:v for k,v in options.items() if k not in _COREG_KNOWN_OPTION_KEYS}
        )

        if s.is_dwi or s.registration_moving or s.registration_inputs_stripped:
             if s.application_mode == "header":
                 affine_transforms = [Path(t) for t in s.prefix if str(t).endswith(".mat")]
                 if len(affine_transforms) != 1:
                     raise ProcessingError(
                         "Header-only coregistration expected exactly one rigid affine transform, "
                         f"got: {s.prefix}"
                     )
                 # Delegate ITK convention conversion and header
                 # composition to MRtrix. With -linear and no
                 # -template, mrtransform changes the image header
                 # transform without reslicing voxel data.
                 s.header_mrtrix_transform = s.transform_path("coregHeaderMRtrix", ".txt")
                 s.header_world_transform = _apply_mrtrix_header_transform(
                     s.in_path,
                     s.output_img,
                     affine_transforms[0],
                     s.header_mrtrix_transform,
                     s.nthreads,
                 )
             else:
                 apply_kwargs = {
                     "fixed_file": s.output_grid_ref,
                     "moving_file": s.in_path,
                     "out_file": s.output_img,
                     "transforms": s.prefix,
                     "interpolator": options.get("interpolation", "linear"),
                     "nthreads": s.nthreads,
                 }
                 if s.is_dwi:
                     apply_kwargs["imagetype"] = 3
                 ants.apply_transforms(**apply_kwargs)
        elif warped and Path(warped).exists():
             shutil.copy(warped, s.output_img)

    def _apply_native_fsl(self, s: _CoregRun) -> None:
        """Estimate with FLIRT, then apply on ``output_grid_ref``.

        A FLIRT matrix only holds for the exact moving/reference images it was
        estimated with (FSL coordinates ignore the header origin). Whenever the
        images used for estimation differ in grid from the input or the output
        grid (native/dwi output, SuperSynth proxies, a resampled reference),
        the matrix is re-expressed through world space before it is applied.
        """
        output_dir, output_img = s.output_dir, s.output_img
        s.output_mat = s.output_transform.with_suffix(".mat")
        apply_ref = s.output_grid_ref
        try:
            same_grids = (
                _spatial_grids_match(s.registration_target, apply_ref)
                and _spatial_grids_match(s.moving_for_reg, s.in_path)
            )
        except Exception:
            same_grids = False
        needs_reexpression = bool(s.registration_moving or s.registration_fixed) or not same_grids
        s.estimate_mat = s.output_mat
        if needs_reexpression:
            label = "coregSyntheticFSL" if s.registration_moving else "coregEstimateFSL"
            s.estimate_mat = s.transform_path(label, ".mat")

        # FLIRT's own resampled output is final only when nothing differs.
        direct = (
            not s.is_dwi
            and not needs_reexpression
            and Path(s.moving_for_reg) == Path(s.in_path)
        )
        if direct:
            flirt_out = output_img
        elif s.registration_moving:
            # Kept for QC: the synthetic moving image resampled onto the proxy target.
            flirt_out = output_dir / f"{s.output_transform.name}_synthetic.nii.gz"
        else:
            flirt_out = output_dir / "temp_flirt_calc.nii.gz"

        # Ensure we clean up before running to force execution
        if output_img.exists(): output_img.unlink()
        if s.output_mat.exists(): s.output_mat.unlink()
        if s.estimate_mat != s.output_mat and s.estimate_mat.exists():
            s.estimate_mat.unlink()

        self.logger.debug(
            "FLIRT estimation: in=%s ref=%s cost=%s dof=%s",
            s.moving_for_reg, s.registration_target, s.cost, s.dof,
        )
        fsl.flirt(
            in_file=s.moving_for_reg,
            ref_file=s.registration_target,
            out_file=flirt_out,
            omat=s.estimate_mat,
            dof=s.dof,
            cost=s.cost,
            extra_opts=s.fsl_opts
        )
        if flirt_out.name == "temp_flirt_calc.nii.gz" and flirt_out.exists():
            flirt_out.unlink()

        if needs_reexpression:
            if s.registration_moving and not s.is_dwi:
                s.itk_transform = output_dir / f"{s.output_transform.name}_synthetic_itk.txt"
            else:
                s.itk_transform = s.transform_path(
                    "coregSyntheticITK" if s.registration_moving else "coregEstimateITK", ".txt"
                )
            self._reexpress_fsl_matrix(s, apply_ref)

        if s.is_dwi:
            self.logger.info(f"Applying 4D transform to full DWI series using FSL (interp={s.options.get('interpolation', 'trilinear')})...")
            self._apply_xfm_4d(s, apply_ref)
        elif not direct:
            self._flirt_apply(s, apply_ref)

    def _reexpress_fsl_matrix(self, s: _CoregRun, apply_ref: Path) -> None:
        """Move an FSL matrix estimated on proxy images onto the input -> ``apply_ref`` pair.

        FSL matrices depend on the voxel grids they were estimated with, so
        the matrix goes through world-space ITK form and back.
        """
        c3d.fsl2ants(
            s.registration_target,
            s.moving_for_reg,
            s.estimate_mat,
            s.itk_transform,
        )
        c3d.ants2fsl(
            apply_ref,
            s.in_path,
            s.itk_transform,
            s.output_mat,
        )

    def _apply_native_freesurfer(self, s: _CoregRun) -> None:
        s.output_dat = s.output_transform.with_suffix(".dat")
        if s.registration_moving or s.registration_fixed:
            freesurfer.mri_coreg(
                moving_file=s.moving_for_reg,
                reference_file=s.registration_target,
                out_lta=s.reg_lta,
                dof=int(s.dof),
                nthreads=s.nthreads,
                force=bool(s.force),
            )
            freesurfer.lta_to_fsl(
                s.reg_lta,
                s.output_mat,
                src=s.in_path,
                trg=s.output_grid_ref,
                force=bool(s.force),
            )
        else:
            fs_contrast = _bbregister_contrast(
                s.options,
                is_dwi=s.is_dwi,
                target_modality=s.target_modality,
            )
            if not s.fs_subjects_dir or not s.fs_subject_id:
                raise ProcessingError(
                    "Unable to resolve FreeSurfer subject directory for bbregister."
                )
            freesurfer.bbregister(
                in_file=s.moving_for_reg,
                target_file=s.fs_subject_id,
                out_reg_file=s.output_dat,
                contrast_type=fs_contrast,
                fsl_mat_out=s.output_mat,
                subjects_dir=s.fs_subjects_dir,
            )
        if s.is_dwi:
            self._apply_xfm_4d(s, s.output_grid_ref)
        else:
            self._flirt_apply(s, s.output_grid_ref)

    def _apply_native_synthmorph(self, s: _CoregRun) -> None:
        self._run_synthmorph(s)
        freesurfer.lta_to_fsl(
            s.synthmorph_lta,
            s.output_mat,
            src=s.in_path,
            trg=s.output_grid_ref,
            force=bool(s.force),
        )
        if s.is_dwi:
            self._apply_xfm_4d(s, s.output_grid_ref)
        else:
            self._flirt_apply(s, s.output_grid_ref)

    # --- Phase: b-vectors -----------------------------------------------------

    def _rotate_bvecs(self, s: _CoregRun) -> None:
        input_image = s.input_image
        s.rotated_bvecs = input_image.bvec

        if s.application_mode == "header":
            self.logger.info(
                "Header-only coregistration leaves voxel data and image-space b-vectors unchanged."
            )
            if input_image.bvec and Path(input_image.bvec).exists():
                s.rotated_bvecs = _preserve_header_only_bvec(
                    Path(input_image.bvec),
                    s.output_dir,
                    s.entities,
                    s.new_desc,
                )
            return
        if s.apply_method == 'mrtrix' and s.mrtrix_rotated_bvecs:
            self.logger.info("Using b-vectors rotated by MRTrix.")
            s.rotated_bvecs = s.mrtrix_rotated_bvecs
            return

        new_bvec_path = s.output_dir / build_bids_name({**s.entities, "desc": s.new_desc}, suffix="bvec", extension=".bvec")
        mat_file = s.output_transform.with_suffix(".mat")
        has_bvec = hasattr(input_image, 'bvec') and input_image.bvec
        if self.method == 'fsl':
            if has_bvec and mat_file.exists():
                try:
                    fsl.rotate_bvecs(input_image.bvec, mat_file, new_bvec_path)
                    s.rotated_bvecs = new_bvec_path
                except Exception as e:
                    raise ProcessingError(f"FSL b-vector rotation failed: {e}") from e

        elif self.method in {'freesurfer', 'synthmorph'}:
            label = {"freesurfer": "FreeSurfer", "synthmorph": "SynthMorph"}[self.method]
            if c3d.is_valid_fsl_affine(mat_file) and has_bvec and input_image.bvec.exists():
                try:
                    fsl.rotate_bvecs(input_image.bvec, mat_file, new_bvec_path)
                    s.rotated_bvecs = new_bvec_path
                except Exception as e:
                    raise ProcessingError(f"{label} b-vector rotation failed: {e}") from e

        elif self.method == 'ants':
            self._rotate_bvecs_ants(s, new_bvec_path)

    def _rotate_bvecs_ants(self, s: _CoregRun, new_bvec_path: Path) -> None:
        # Search for ANTs affine if consistent
        input_image = s.input_image
        ants_affine = None
        for t in (s.prefix if s.prefix is not None else []):
            if str(t).endswith(".mat"):
                ants_affine = Path(t)
                break

        if not ants_affine:
              potential_mat = Path(str(s.output_transform) + "0GenericAffine.mat")
              if potential_mat.exists():
                   ants_affine = potential_mat

        if not (ants_affine and ants_affine.exists()):
            return
        fsl_mat = s.transform_path("coregFSL", ".mat")
        try:
            ref_moving = s.moving_for_reg
            if not ref_moving: ref_moving = s.output_dir / "temp_b0_ref.nii.gz" if s.is_dwi else s.in_path

            if ref_moving.exists():
                if not c3d.is_valid_fsl_affine(fsl_mat):
                    rotation_src = s.in_path if s.is_dwi else ref_moving
                    c3d.ants2fsl(
                        s.output_grid_ref,
                        rotation_src,
                        ants_affine,
                        fsl_mat,
                    )

                if c3d.is_valid_fsl_affine(fsl_mat) and hasattr(input_image, 'bvec') and input_image.bvec and input_image.bvec.exists():
                    fsl.rotate_bvecs(input_image.bvec, fsl_mat, new_bvec_path)
                    s.rotated_bvecs = new_bvec_path

        except Exception as e:
            raise ProcessingError(f"ANTs b-vector rotation failed: {e}") from e

    # --- Phase: result --------------------------------------------------------

    def _build_result(self, s: _CoregRun):
        if not s.is_dwi:
            return ImageFile(img=s.output_img, entities=s.entities)

        input_image, output_dir = s.input_image, s.output_dir
        base_name = _strip_nifti_extension(s.output_img.name)

        final_bvec = s.rotated_bvecs
        if not final_bvec:
            bvec_cand = output_dir / (base_name + ".bvec")
            if bvec_cand.exists(): final_bvec = bvec_cand
            elif input_image.bvec and input_image.bvec.exists():
                 shutil.copy(input_image.bvec, bvec_cand)
                 final_bvec = bvec_cand

        def copied_sidecar(source, extension):
            if not (source and source.exists()):
                return None
            path = output_dir / (base_name + extension)
            if not path.exists(): shutil.copy(source, path)
            return path

        final_bval = copied_sidecar(input_image.bval, ".bval")
        final_Delta = copied_sidecar(getattr(input_image, "Delta", None), ".bigdelta")
        final_delta = copied_sidecar(getattr(input_image, "delta", None), ".delta")

        final_json = None
        if input_image.json and input_image.json.exists():
            json_path = output_dir / (base_name + ".json")
            final_json = copy_json_with_metadata(input_image.json, json_path)

        return DWIFile(
            img=s.output_img,
            bvec=final_bvec,
            bval=final_bval,
            Delta=final_Delta,
            delta=final_delta,
            entities=s.entities,
            json=final_json,
        )

    # --- Phase: verification --------------------------------------------------

    def _verify_output(self, s: _CoregRun) -> None:
        output_img, in_path = s.output_img, s.in_path
        if not output_img.exists():
             raise ProcessingError(f"Coregistration step finished but output not found: {output_img}")

        if not check_nifti_integrity(output_img):
             raise ProcessingError(f"Coregistration step finished but output is corrupt/truncated: {output_img}")

        if s.out_res in {"dwi", "native"} and s.application_mode != "header":
             if s.mrtrix_native_header_alignment:
                 native_geometry_matches = (
                     s.mrtrix_transform.exists()
                     and _mrtrix_header_alignment_matches(
                         output_img,
                         in_path,
                         s.mrtrix_transform,
                     )
                 )
                 failure_detail = (
                     "MRtrix native coregistration did not preserve the input voxel "
                     "array while applying the expected header transform"
                 )
             else:
                 native_geometry_matches = _spatial_grids_match(output_img, in_path)
                 failure_detail = (
                     "Native coregistration output does not preserve the exact input DWI grid"
                 )
             if not native_geometry_matches:
                 raise ProcessingError(
                     f"{failure_detail}: "
                     f"input={nib.load(str(in_path)).shape[:3]}, "
                     f"output={nib.load(str(output_img)).shape[:3]}"
                 )
        if (isinstance(s.out_res, float) or s.out_res == "dwi-spacing") and not _spatial_grids_match(output_img, s.output_grid_ref):
             raise ProcessingError(f"Coregistration did not produce the requested output grid: {s.output_grid_ref}")
        if s.application_mode == "header":
             header_output = nib.load(str(output_img))
             header_input = nib.load(str(in_path))
             if (
                 header_output.shape != header_input.shape
                 or not np.allclose(
                     nib.affines.voxel_sizes(header_output.affine),
                     nib.affines.voxel_sizes(header_input.affine),
                     rtol=1e-5,
                     atol=1e-5,
                 )
             ):
                 raise ProcessingError(
                     "Header-only coregistration changed the DWI matrix or voxel sizes."
                 )
             if s.header_world_transform is None:
                 s.header_world_transform = header_output.affine @ np.linalg.inv(header_input.affine)

        # Dimension Verification
        try:
             s.chk_img = nib.load(output_img)
             self.logger.info(f"Coregistration output dimensions: {s.chk_img.shape}")
             if s.is_dwi and len(s.chk_img.shape) < 4:
                  self.logger.warning("CRITICAL: Coregistration produced a 3D output for a DWI series. DTI/DKI fitting will fail.")
        except Exception as e:
             self.logger.warning(f"Could not verify output dimensions: {e}")

    # --- Phase: brain mask ----------------------------------------------------

    def _carry_mask(self, s: _CoregRun) -> None:
        """Move the context's current mask into the coregistered space."""
        context = s.context
        if context is None or not context.get("current_mask"):
            return
        mask_input = context["current_mask"]
        mask_in_path = self._extract_path(mask_input)

        mask_entities = mask_input.entities.copy() if hasattr(mask_input, 'entities') else {}
        mask_entities['desc'] = s.new_desc
        mask_out_path_str = str(s.output_dir / build_bids_name({**mask_entities, "suffix": "mask"}))

        if not mask_out_path_str.endswith(".nii.gz") and not mask_out_path_str.endswith(".nii"):
            mask_out_path = Path(mask_out_path_str + ".nii.gz")
        else:
            mask_out_path = Path(mask_out_path_str)

        # Optimization: If output resolution is anatomical, try to find/use the structural mask
        # instead of resampling the DWI mask.
        is_anatomical = s.out_res == 'anatomical'
        struct_mask = context.get('structural_mask')

        if is_anatomical and not struct_mask:
            struct_mask = _find_structural_mask_near(Path(s.target_path))
            if struct_mask:
                self.logger.info(f"Automatically identified structural mask for anatomical space: {struct_mask.name}")

        if is_anatomical and struct_mask:
            self.logger.info(f"Using structural mask for anatomical space: {Path(struct_mask).name}")
            shutil.copy(struct_mask, mask_out_path)
            mask_should_run = False
        else:
            mask_should_run = self._mask_needs_update(s, mask_out_path)

        if mask_should_run:
            self.logger.info(f"Applying coregistration transform to mask: {mask_in_path.name}")
            try:
                self._apply_transform_to_mask(s, mask_in_path, mask_out_path, is_anatomical)
            except Exception as e:
                self.logger.warning(f"Failed to apply coregistration to mask: {e}")

        if mask_out_path.exists():
            context["current_mask"] = ImageFile(img=mask_out_path, entities=mask_entities)

    def _mask_needs_update(self, s: _CoregRun, mask_out_path: Path) -> bool:
        if not mask_out_path.exists():
            return True
        try:
            m_img = nib.load(mask_out_path)
            # Use explicit target image for comparison if available, or the output image
            ref_shape = s.chk_img.shape[:3] if s.chk_img is not None else nib.load(s.output_img).shape[:3]

            if m_img.shape != ref_shape:
                self.logger.info(f"Existing mask {mask_out_path.name} shape {m_img.shape} mismatches image {ref_shape}. Re-resampling.")
                return True
        except Exception as e:
            self.logger.warning(f"Could not verify mask dimensions: {e}")
            return True
        return s.should_run

    def _apply_transform_to_mask(self, s: _CoregRun, mask_in_path: Path, mask_out_path: Path, is_anatomical: bool) -> None:
        if s.application_mode == "header":
            if s.header_world_transform is None:
                raise ProcessingError(
                    "Header-only mask update requires the rigid header transform."
                )
            _write_header_registered_image(
                mask_in_path,
                mask_out_path,
                s.header_world_transform,
            )
        # Priority 1: MRTrix transform if applying via MRTrix
        elif s.apply_method == 'mrtrix':
            if not s.mrtrix_transform.exists() and s.output_mat.exists():
                 self.logger.info("Converting existing FSL transform to MRTrix for mask application...")
                 mrtrix.transformconvert(s.output_mat, s.mrtrix_transform, operation="flirt_import", ref_image=s.registration_target, in_image=s.moving_for_reg, force=True)

            if s.mrtrix_transform.exists():
                mask_grid_ref = s.output_img if self.method == "freesurfer" or not is_anatomical else s.registration_target
                mask_kwargs = {
                    "in_file": mask_in_path,
                    "out_file": mask_out_path,
                    "linear_transform": s.mrtrix_transform,
                    "interp": "nearest",
                    "nthreads": s.nthreads,
                    "force": True,
                }
                if self.method != "freesurfer" or not is_anatomical:
                    # Native output omits -template and updates the mask
                    # header without interpolation, just like the DWI.
                    # Anatomical output retains template-based reslicing.
                    mask_kwargs.update(
                        _mrtrix_coregistration_grid_options(
                            mask_grid_ref,
                            s.out_res,
                        )
                    )
                mrtrix.mrtransform(**mask_kwargs)
            else:
                 self.logger.warning("MRTrix transform not found. Falling back to FSL for mask.")
                 if s.output_mat.exists():
                     self._flirt_mask(s, mask_in_path, mask_out_path)

        elif s.output_mat.exists():
            # Default FSL application
            self._flirt_mask(s, mask_in_path, mask_out_path)
        else:
            self.logger.warning("Could not identify transform to apply to mask. Mask might be misaligned.")

    def _flirt_mask(self, s: _CoregRun, mask_in_path: Path, mask_out_path: Path) -> None:
        fsl.flirt(
            in_file=mask_in_path,
            ref_file=s.output_grid_ref,
            out_file=mask_out_path,
            extra_opts={
                "applyxfm": True,
                "init": s.output_mat,
                "interp": "nearestneighbour"
            }
        )

    # --- Phase: transform records --------------------------------------------

    def _describe_transforms(self, s: _CoregRun) -> None:
        """Write JSON sidecars for BIDS-named transforms and publish ANTs components."""
        for name, method in (
            ("output_mat", "FSL format"), ("transform_file", "FSL format"),
            ("mrtrix_transform", "MRtrix"), ("header_mrtrix_transform", "MRtrix"),
            ("reg_lta", "FreeSurfer LTA"), ("output_dat", "FreeSurfer"),
            ("synthmorph_lta", "SynthMorph"), ("estimate_mat", "FSL format"),
            ("itk_transform", "ITK"),
        ):
            path = getattr(s, name)
            if isinstance(path, Path) and "_xfm." in path.name:
                _describe_registration(path, s.source_space, s.target_space, s.target_path, method, s.moving_for_reg)

        ants_components = s.prefix if s.prefix is not None else []
        if s.ants_native_affine:
            ants_components = [s.ants_native_affine]
        for index, component in enumerate(ants_components, start=1):
            component = Path(component)
            if not component.is_file():
                continue
            extension = ".nii.gz" if component.name.endswith(".nii.gz") else component.suffix
            named = s.transform_path(f"coregANTs{index:02d}", extension)
            if s.should_run or not named.is_file():
                publish_file(component, named)
            _describe_registration(named, s.source_space, s.target_space, s.target_path, "ANTs", s.moving_for_reg)

    # --- Phase: context -------------------------------------------------------

    def _update_context(self, s: _CoregRun, result):
        context = s.context
        if context is None:
            return result
        spatial_transform = self._spatial_transform_record(s) if s.is_dwi else None

        context["current_image"] = result
        if spatial_transform is not None:
             context["spatial_transform"] = spatial_transform
             write_transform_chain_to_sidecar(getattr(result, "json", None), [spatial_transform])
             gnl_transforms = context.setdefault("gnl_transform_map", {})
             gnl_transforms[str(s.in_path)] = spatial_transform
        return context

    def _spatial_transform_record(self, s: _CoregRun) -> dict[str, Any] | None:
        """The transform record used to map gradient-nonlinearity fields into this space."""
        transform_list = []
        if s.prefix:
             transform_list = [str(t) for t in s.prefix if Path(t).exists()]
        affine_path = None
        if s.transform_file and Path(s.transform_file).exists():
             affine_path = Path(s.transform_file)
        elif s.output_mat.exists():
             affine_path = s.output_mat

        if not (transform_list or affine_path):
            return None
        return {
            "type": "linear",
            "registration_method": self.method,
            "apply_method": s.apply_method,
            "application_mode": s.application_mode,
            "usable_for_gnl_mapping": True,
            "transforms": transform_list,
            "fsl_affine": str(affine_path) if affine_path else None,
            "moving_reference": str(s.moving_for_reg) if Path(s.moving_for_reg).exists() else None,
            "fixed_reference": str(s.target) if Path(s.target).exists() else None,
        }
