"""EPI distortion correction by registering the mean b0 to a structural image.

``distcorr.method: registration`` (alias ``t2wreg``) is the pipeline's own
version of TORTOISE's T2Wreg, for data without a reverse phase-encoded scan.
It runs after motion/eddy correction:

1. Average the b0 volumes.
2. Align the T2w to the mean b0 (rigid, mutual information).
3. Warp the mean b0 to the T2w (SyN, local cross-correlation), moving voxels
   only along the phase-encoding axis.
4. Resample every volume once with that displacement and scale it by the
   Jacobian, which restores signal that was stretched or piled up.

The target is a T2w unless ``reference_image`` names another structural image.
Other contrasts do not look like a b0 (in a T1w the CSF is as dark as the
background), which misleads the registration. After step 2 such an image is
therefore recoloured: each of its intensities is replaced by the typical b0
intensity found at the same voxels.

The output stays on the input DWI grid. b-vectors do not change, because the
warp follows the susceptibility field and does not rotate the head.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy.ndimage import (
    binary_fill_holes,
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
)

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.caching import outputs_current
from ...core.types import DWIFile, ImageFile
from ...core.utils import get_nifti_stem
from ...interfaces import ants
from ...io.bids import build_bids_name
from ...io.dmri.bids import infer_fsl_phase_encoding_direction
from ..common.json_metadata import copy_json_with_metadata
from ..common.registration import prepare_registration_images
from .t2w_reference import (
    find_structural_reference,
    select_t2w_reference,
    synthesize_t2w,
)

T2W_DISTCORR_METHODS = {"registration", "t2wreg"}
"""``distcorr.method`` values that select this step."""

_B0_THRESHOLD = 50.0
_SPLINE_ORDER = {"linear": 1, "spline": 3, "bspline": 3, "cubic": 3}
_DEFAULT_REGISTRATION_OPTIONS = {
    "syn_metric": "CC",
    "syn_sampling": 3,
    "reg_iterations": (100, 60, 20),
    "flow_sigma": 3,
    "total_sigma": 0.5,
}


def is_t2w_distcorr(method: Any) -> bool:
    """True when ``distcorr.method`` asks for T2w registration."""
    return str(method or "").strip().lower() in T2W_DISTCORR_METHODS


def unwarp_volume(
    volume: np.ndarray,
    displacement: np.ndarray,
    axis: int,
    order: int = 3,
    jacobian: np.ndarray | None = None,
) -> np.ndarray:
    """Sample ``volume`` at ``x + displacement(x)`` voxels along one axis."""
    coordinates = np.indices(volume.shape, dtype=np.float32)
    coordinates[axis] += displacement
    result = map_coordinates(volume, coordinates, output=np.float32, order=order, mode="constant")
    return result if jacobian is None else result * jacobian


def match_contrast(reference: np.ndarray, b0: np.ndarray, bins: int = 64) -> np.ndarray:
    """Give a structural image, already aligned to ``b0``, the contrast of ``b0``.

    Every reference intensity inside the head is replaced by the median b0
    intensity at the voxels that have it. Anatomy stays where the reference has
    it, because only intensities change. The background becomes zero.
    """
    reference = np.nan_to_num(np.asarray(reference, dtype=np.float32))
    head = binary_fill_holes(gaussian_filter(reference, 1) > 0.1 * np.percentile(reference, 98))
    values, targets = reference[head], np.asarray(b0, dtype=np.float32)[head]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1))) if values.size else values
    if edges.size < 3:
        raise ProcessingError("The structural reference has no usable contrast after alignment to the b0")
    index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, edges.size - 2)
    filled = np.unique(index)
    typical = gaussian_filter1d(np.array([np.median(targets[index == i]) for i in filled]), 1)
    centers = ((edges[:-1] + edges[1:]) / 2)[filled]
    matched = np.zeros_like(reference)
    matched[head] = np.interp(values, centers, typical)
    return matched


class T2wDistortionCorrectionStep(BaseProcessingStep):
    """Correct susceptibility distortion of one DWI series using a structural image."""

    def __init__(self, config, logger=None, provenance=None, *, options: dict[str, Any] | None = None):
        super().__init__(config, logger, provenance)
        self.options = dict(options or {})
        self.interpolator = str(self.options.get("interpolator", "spline")).strip().lower()
        if self.interpolator not in _SPLINE_ORDER:
            raise ValidationError(
                f"distcorr.registration.interpolator must be one of {', '.join(sorted(_SPLINE_ORDER))}, "
                f"not {self.interpolator!r}"
            )
        self.reference_image = str(self.options.get("reference_image") or "auto").strip()
        self.jacobian = bool(self.options.get("jacobian", True))
        self.registration_options = {
            **_DEFAULT_REGISTRATION_OPTIONS,
            **(self.options.get("registration_options") or {}),
        }

    def validate_inputs(self, first_arg, **kwargs) -> None:
        _, dwi = self.unpack_input(first_arg)
        if not isinstance(dwi, DWIFile):
            raise ValidationError("T2w distortion correction requires a DWIFile")
        for path in (dwi.img, dwi.bval, dwi.bvec):
            if path is None or not Path(path).exists():
                raise ValidationError(f"Missing T2w distortion correction input: {path}")

    def validate_outputs(self, result) -> None:
        context, current = self.unpack_input(result)
        output = current if context is not None else result
        for path in (output.img, output.bval, output.bvec):
            if path is None or not Path(path).exists():
                raise ProcessingError(f"Missing T2w distortion correction output: {path}")

    def _phase_encoding(self, context: dict, dwi: DWIFile) -> str:
        """The series' single phase-encoding direction, in voxel axes."""
        merged = {
            str(item["phase_encoding_direction"])
            for item in context.get("merge_source_info") or []
            if item.get("phase_encoding_direction")
        }
        if len(merged) > 1:
            raise ProcessingError(
                f"{Path(dwi.img).name} mixes phase-encoding directions ({', '.join(sorted(merged))}), "
                "so one T2w-based warp cannot correct it. Use distcorr.method: topup."
            )
        direction = infer_fsl_phase_encoding_direction(dwi) or next(iter(merged), None)
        if not direction:
            raise ProcessingError(
                f"Cannot determine the phase encoding of {Path(dwi.img).name}. "
                "Add PhaseEncodingDirection to its JSON sidecar."
            )
        return direction

    def check_reference(self, context: dict) -> None:
        """Raise before any processing when the configured image does not exist."""
        fallback = self.options.get("t2w_fallback") or {}
        if self.reference_image.lower() != "auto":
            find_structural_reference(context, self.reference_image)
        elif (
            isinstance(fallback, dict)
            and str(fallback.get("source", "auto")).strip().lower() == "acquired"
            and not context.get("t2w_files")
        ):
            raise ValidationError(
                "distcorr.registration.t2w_fallback.source is acquired, but this subject has no T2w. "
                "Use source: auto to synthesize one, or set distcorr.registration.reference_image "
                "(for example T1w) to register to another structural image."
            )

    def _reference(self, context: dict, step_dir: Path, force: bool) -> tuple[Path, str]:
        """The registration target and its origin or contrast."""
        if self.reference_image.lower() != "auto":
            path, contrast = find_structural_reference(context, self.reference_image)
            return path, "acquired" if contrast == "T2w" else contrast
        fallback = self.options.get("t2w_fallback", {})
        path, source = select_t2w_reference(
            context,
            fallback,
            lambda: synthesize_t2w(context, fallback, step_dir, self.config, self.logger, force=force),
            label="distcorr.registration",
        )
        if path is None:
            raise ProcessingError(
                "distcorr.method: registration needs a T2w, or an anatomical image that "
                "SuperSynth can turn into one (distcorr.registration.t2w_fallback)"
            )
        return path, source

    def run(self, first_arg, output_dir: Path, **kwargs):
        context, dwi = self.unpack_input(first_arg)
        context = context if context is not None else {}
        force = bool(kwargs.get("force", False))
        direction = self._phase_encoding(context, dwi)
        axis = "ijk".index(direction[0])

        step_dir = self.get_step_output_dir(output_dir)
        entities = {**dwi.entities, "desc": "t2wdistcorr"}
        out_img = step_dir / build_bids_name(entities)
        stem = get_nifti_stem(out_img)
        out_bval, out_bvec, out_json = (step_dir / f"{stem}{ext}" for ext in (".bval", ".bvec", ".json"))
        work_dir = step_dir / f"{stem}_work"
        work_dir.mkdir(parents=True, exist_ok=True)
        displacement_path = step_dir / f"{stem}_displacement.nii.gz"
        settings_path = work_dir / "settings.json"

        t2w, t2w_source = self._reference(context, step_dir, force)
        other_contrast = t2w_source not in {"acquired", "mri_super_synth"}
        settings = json.dumps(
            {
                **({"contrast_matched": True} if other_contrast else {}),
                "dwi": str(dwi.img),
                "t2w": str(t2w),
                "phase_encoding": direction,
                "interpolator": self.interpolator,
                "jacobian": self.jacobian,
                "skull_strip": self.options.get("skull_strip"),
                "registration_options": self.registration_options,
            },
            indent=2, sort_keys=True, default=str,
        )
        current = (
            not force
            and settings_path.exists()
            and settings_path.read_text() == settings
            and outputs_current(
                (out_img, out_bval, out_bvec, displacement_path), (dwi.img, dwi.bval, dwi.bvec, t2w)
            )
        )
        if current:
            self.logger.info("Reusing T2w distortion correction output %s", out_img.name)
        else:
            self.logger.info(
                "Registration distortion correction: %s (%s), phase encoding %s", t2w.name, t2w_source, direction
            )
            settings_path.unlink(missing_ok=True)
            self._correct(dwi, t2w, axis, out_img, displacement_path, work_dir, other_contrast)
            # copyfile, not copy2: an old copied timestamp would look out of date.
            shutil.copyfile(dwi.bval, out_bval)
            shutil.copyfile(dwi.bvec, out_bvec)
            settings_path.write_text(settings)

        displacement_mm = nib.load(str(displacement_path)).get_fdata(dtype=np.float32)
        self._write_sidecar(dwi, out_json, t2w, t2w_source, direction, displacement_mm)
        result = DWIFile(
            entities=entities,
            img=out_img,
            json=out_json,
            bval=out_bval,
            bvec=out_bvec,
            Delta=getattr(dwi, "Delta", None),
            delta=getattr(dwi, "delta", None),
        )
        result.spatial_transform = {
            "type": "susceptibility_distortion_correction",
            "method": "t2w_registration",
            "displacement": str(displacement_path),
            "usable_for_gnl_mapping": False,
        }
        context["current_image"] = result
        context["spatial_transform"] = result.spatial_transform
        mask = self._unwarp_mask(context.get("current_mask"), displacement_path, displacement_mm, axis, step_dir, stem)
        if mask is not None:
            context["current_mask"] = mask
        return context

    def _correct(self, dwi, t2w, axis, out_img, displacement_path, work_dir, other_contrast=False) -> None:
        """Estimate the displacement and write the corrected series."""
        source = nib.load(str(dwi.img))
        data = np.asarray(source.dataobj, dtype=np.float32)
        if data.ndim != 4:
            raise ProcessingError(f"{Path(dwi.img).name} is not a 4D DWI")
        np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        b0s = np.atleast_1d(np.loadtxt(dwi.bval)).ravel() < _B0_THRESHOLD
        if b0s.size != data.shape[3] or not b0s.any():
            raise ProcessingError(
                f"T2w distortion correction needs b0 volumes and one b-value per volume in {Path(dwi.img).name}"
            )
        nthreads = self.config.get("n_cpus", 1)

        def save(array, path):
            header = source.header.copy()
            header.set_data_dtype(np.float32)
            header.set_intent("none")
            nib.save(nib.Nifti1Image(array.astype(np.float32), source.affine, header), str(path))

        mean_b0 = data[..., b0s].mean(axis=3)
        before = work_dir / "before_meanb0.nii.gz"
        save(mean_b0, before)

        moving, fixed, _ = prepare_registration_images(
            self.config, self.logger, t2w, before, work_dir,
            {"skull_strip": self.options.get("skull_strip")}, nthreads, force=True,
        )
        aligned_t2w, _ = ants.registration(
            fixed_file=fixed, moving_file=moving, out_prefix=work_dir / "t2w_to_b0_",
            transform_type="Rigid", nthreads=nthreads,
        )
        spacing = source.header.get_zooms()[:3]
        target = nib.load(str(aligned_t2w)).get_fdata(dtype=np.float32)
        b0_for_registration = nib.load(str(fixed)).get_fdata(dtype=np.float32).reshape(mean_b0.shape)
        if other_contrast:
            target = match_contrast(target, b0_for_registration)
            save(target, work_dir / "reference_b0_contrast.nii.gz")
        displacement_mm = ants.phase_encode_displacement(
            target,
            b0_for_registration,
            spacing, axis, work_dir / "b0_to_t2w_", nthreads=nthreads,
            **self.registration_options,
        )
        save(displacement_mm, displacement_path)

        displacement = displacement_mm / float(spacing[axis])
        jacobian = np.maximum(1.0 + np.gradient(displacement, axis=axis), 0.0) if self.jacobian else None
        order = _SPLINE_ORDER[self.interpolator]
        nonnegative = data.min() >= 0
        for index in range(data.shape[3]):
            data[..., index] = unwarp_volume(data[..., index], displacement, axis, order, jacobian)
        if nonnegative:  # splines undershoot next to bright edges
            np.maximum(data, 0.0, out=data)
        save(data, out_img)
        save(data[..., b0s].mean(axis=3), work_dir / "after_meanb0.nii.gz")

    def _write_sidecar(self, dwi, out_json, t2w, t2w_source, direction, displacement_mm) -> None:
        copy_json_with_metadata(dwi.json, out_json)
        try:
            payload = json.loads(out_json.read_text()) if out_json.exists() else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
        is_t2w = t2w_source in {"acquired", "mri_super_synth"}
        payload["SusceptibilityDistortionCorrection"] = (
            f"ANTs SyN registration of the mean b0 to a {'T2w' if is_t2w else 'structural image'}"
        )
        payload["T2wDistortionCorrection"] = {
            **(
                {"T2wImage": Path(t2w).name, "T2wSource": t2w_source}
                if is_t2w
                else {"ReferenceImage": Path(t2w).name, "ReferenceContrast": t2w_source, "ContrastMatchedToB0": True}
            ),
            "PhaseEncodingDirection": direction,
            "Interpolator": self.interpolator,
            "JacobianModulation": self.jacobian,
            "MaxAbsDisplacementMm": round(float(np.abs(displacement_mm).max()), 3),
        }
        out_json.write_text(json.dumps(payload, indent=2) + "\n")

    def _unwarp_mask(self, mask, displacement_path, displacement_mm, axis, step_dir, stem) -> ImageFile | None:
        """Move an existing brain mask with the DWI."""
        if mask is None:
            return None
        source = nib.load(str(self._extract_path(mask)))
        if source.shape[:3] != displacement_mm.shape:
            return None
        out_mask = step_dir / f"{stem}_mask.nii.gz"
        if not outputs_current((out_mask,), (self._extract_path(mask), displacement_path)):
            data = np.asarray(source.dataobj, dtype=np.float32).reshape(displacement_mm.shape)
            displacement = displacement_mm / float(source.header.get_zooms()[axis])
            moved = unwarp_volume(data, displacement, axis, order=0)
            nib.save(nib.Nifti1Image(moved.astype(np.uint8), source.affine), str(out_mask))
        return ImageFile(img=out_mask, entities={**getattr(mask, "entities", {}), "suffix": "mask"})


__all__ = ["T2W_DISTCORR_METHODS", "T2wDistortionCorrectionStep", "is_t2w_distcorr", "match_contrast", "unwarp_volume"]
