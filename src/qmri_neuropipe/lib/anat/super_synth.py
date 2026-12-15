"""
FreeSurfer SuperSynth (mri_super_synth) processing step.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from ...core import BaseProcessingStep, ValidationError
from ...core.caching import outputs_current
from ...core.types import DWIFile, ImageFile, ImageLike
from ...interfaces import freesurfer
from ...io.bids import build_bids_name
from ...io.derivative_tables import write_derivative_table

# SuperSynth output filenames vary across FreeSurfer builds. Prefer the current
# mri_super_synth names first, but keep the older expected names as aliases.
_OUTPUT_CANDIDATES = {
    "seg": ("segmentation.mgz", "seg.nii.gz", "seg.mgz", "segmentation.nii.gz"),
    "synth_t1w": ("SynthT1.mgz", "T1w.nii.gz", "SynthT1.nii.gz", "T1w.mgz"),
    "synth_t2w": ("SynthT2.mgz", "T2w.nii.gz", "SynthT2.nii.gz", "T2w.mgz"),
    "synth_flair": ("SynthFLAIR.mgz", "FLAIR.nii.gz", "SynthFLAIR.nii.gz", "FLAIR.mgz"),
    "ribbon": ("ribbon.mgz", "ribbon.nii.gz"),
    "input_resampled": ("input_resampled.mgz", "input_resampled.nii.gz"),
    "mni_deformation": ("mni_deformation.mgz", "mni_deformation.nii.gz"),
    "mni_affine": ("mni_affine.txt",),
    "qc_csv": ("qc.csv",),
    "volumes_csv": ("volumes.csv",),
}

_log = logging.getLogger(__name__)


def find_supersynth_outputs(out_dir: Path) -> dict[str, Path]:
    """Return recognized SuperSynth outputs for known naming conventions."""
    out_dir = Path(out_dir)
    outputs: dict[str, Path] = {}
    for key, candidates in _OUTPUT_CANDIDATES.items():
        for fname in candidates:
            candidate = out_dir / fname
            if candidate.exists():
                outputs[key] = candidate
                break
    return outputs


def expected_supersynth_output(out_dir: Path, key: str) -> Path:
    """Return the preferred output path for a SuperSynth product."""
    return Path(out_dir) / _OUTPUT_CANDIDATES[key][0]


def extract_mean_b0_for_supersynth(
    input_dwi: DWIFile,
    output_path: Path,
    logger: logging.Logger,
    *,
    b0_threshold: float = 50.0,
    force: bool = False,
) -> Path:
    """Extract a 3D mean b0 image suitable for ``mri_super_synth``."""
    output_path = Path(output_path)
    sources = (input_dwi.img, getattr(input_dwi, "bval", None))
    if not force and outputs_current((output_path,), sources):
        return output_path

    dwi_path = Path(input_dwi.img)
    img = nib.load(str(dwi_path))
    data = np.asarray(img.dataobj)
    if data.ndim < 4:
        mean_b0 = data
    else:
        indices = np.array([0], dtype=int)
        bval_path = getattr(input_dwi, "bval", None)
        if bval_path and Path(bval_path).exists():
            try:
                bvals = np.asarray(np.loadtxt(str(bval_path))).reshape(-1)
                valid = np.where(bvals < b0_threshold)[0]
                valid = valid[valid < data.shape[3]]
                if valid.size:
                    indices = valid
            except Exception as exc:
                logger.warning(
                    f"Could not parse b-values for SuperSynth b0 extraction; "
                    f"using the first volume: {exc}"
                )
        mean_b0 = np.mean(data[..., indices], axis=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    header = img.header.copy()
    header.set_data_shape(mean_b0.shape)
    header.set_data_dtype(np.float32)
    nib.save(
        nib.Nifti1Image(mean_b0.astype(np.float32), img.affine, header),
        str(output_path),
    )
    return output_path


def _load_freesurfer_lut() -> dict[int, str]:
    """Load FreeSurferColorLUT.txt from $FREESURFER_HOME.

    Returns a dict mapping integer label IDs to region name strings.
    Returns an empty dict when the LUT cannot be found.
    """
    fs_home = os.environ.get("FREESURFER_HOME", "")
    if not fs_home:
        return {}
    lut_path = Path(fs_home) / "FreeSurferColorLUT.txt"
    if not lut_path.exists():
        return {}
    lut: dict[int, str] = {}
    with open(lut_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    lut[int(parts[0])] = parts[1]
                except ValueError:
                    pass
    return lut


def _compute_volumes(seg_path: Path) -> dict[int, tuple[str, float, int]]:
    """Compute per-region volumes from a segmentation NIfTI.

    Returns a dict keyed by integer label ID:
        {label_id: (label_name, volume_mm3, n_voxels)}

    Label 0 (background / unknown) is always excluded.
    Region names fall back to ``ROI_{label_id}`` when the FreeSurfer LUT is
    not available.
    """
    img = nib.load(str(seg_path))
    data = np.round(img.get_fdata()).astype(int)
    vox_vol_mm3 = float(np.prod(img.header.get_zooms()[:3]))

    lut = _load_freesurfer_lut()

    result: dict[int, tuple[str, float, int]] = {}
    labels, counts = np.unique(data, return_counts=True)
    for label, count in zip(labels.tolist(), counts.tolist(), strict=True):
        if label == 0:
            continue
        name = lut.get(label, f"ROI_{label}")
        result[label] = (name, float(count) * vox_vol_mm3, int(count))
    return result


class SuperSynthStep(BaseProcessingStep):
    """
    Run FreeSurfer mri_super_synth (SuperSynth) on an anatomical image.

    SuperSynth is a U-Net trained on synthetic data that produces:

    - Brain region segmentation
    - MNI atlas registration
    - Synthetic 1 mm isotropic T1w, T2w, and FLAIR images
    - Dice scores for segmentation QC

    It accepts inputs of any resolution/contrast and supports in vivo, ex vivo,
    single-hemisphere, and cerebrum-only acquisitions.

    Requires a FreeSurfer development build newer than October 2025.

    Configuration (``anat.super_synth``):

    - ``enabled`` (bool): Whether to run this step. Default False.
    - ``mode`` (str): ``invivo``, ``exvivo``, ``cerebrum``, ``left-hemi``,
      or ``right-hemi``. Default ``invivo``.
    - ``sharpen_synths`` (bool): Sharpen synthetic predictions. Default False.
    - ``device`` (str or None): ``cpu`` or ``cuda``. Omit to use the tool default.
    - ``compute_volumes`` (bool): Extract regional volumes from the segmentation.
      Default False.
    """

    def __init__(self, config, logger=None, provenance=None):
        super().__init__(config, logger, provenance)
        ss_cfg = config.get("anat", {}).get("super_synth", {})
        self.enabled = ss_cfg.get("enabled", False)
        self.mode = ss_cfg.get("mode", "invivo")
        self.sharpen_synths = ss_cfg.get("sharpen_synths", False)
        self.device: str | None = ss_cfg.get("device", None)
        self.compute_volumes: bool = bool(ss_cfg.get("compute_volumes", False))

    # ------------------------------------------------------------------
    # BaseProcessingStep interface
    # ------------------------------------------------------------------

    def run(self, first_arg: Any, output_dir: Path, **kwargs) -> Any:
        if not self.enabled and not kwargs.get("force", False):
            self.logger.info("SuperSynthStep disabled — skipping.")
            return first_arg

        context, input_image = self.unpack_input(first_arg)

        # Resolve input image — fall back through context keys when
        # current_image is not set (e.g. called right after preprocessing).
        if input_image is None and context is not None:
            for key in ("preprocessed_t1w", "t1w", "current_t1w"):
                candidate = context.get(key)
                if candidate is not None:
                    input_image = candidate
                    break

        if input_image is None:
            raise ValidationError("SuperSynthStep requires an input image.")

        in_path = (
            input_image.img
            if isinstance(input_image, ImageFile)
            else input_image
        )
        in_path = Path(in_path)
        if not in_path.exists():
            raise ValidationError(f"SuperSynthStep: input not found: {in_path}")

        # Build a subject/session-specific output subdirectory.
        sub = context.get("subject") if context else None
        ses = context.get("session") if context else None
        if not sub and isinstance(input_image, ImageFile):
            sub = getattr(input_image, "entities", {}).get("sub")

        step_dir = output_dir / "super_synth"
        if sub:
            step_dir = step_dir / f"sub-{sub}"
        if ses:
            step_dir = step_dir / f"ses-{ses}"
        step_dir.mkdir(parents=True, exist_ok=True)

        # Resolve runtime overrides
        mode = kwargs.get("mode", self.mode)
        threads = kwargs.get("nthreads", getattr(self.config, "n_cpus", -1))
        if threads is None:
            threads = -1
        device = kwargs.get("device", self.device)
        sharpen = kwargs.get("sharpen_synths", self.sharpen_synths)

        self.logger.info(
            f"Running mri_super_synth (mode={mode}) on {in_path.name} → {step_dir}"
        )

        freesurfer.mri_super_synth(
            in_file=in_path,
            out_dir=step_dir,
            mode=mode,
            threads=threads,
            device=device,
            sharpen_synths=sharpen,
            overwrite=kwargs.get("force", False),
        )

        # Collect recognised output files.
        outputs = find_supersynth_outputs(step_dir)

        if not outputs:
            self.logger.warning(
                f"mri_super_synth finished but no recognised output files were "
                f"found in {step_dir}. Check the FreeSurfer output naming for "
                f"your build version."
            )
        else:
            self.logger.info(f"mri_super_synth outputs: {list(outputs)}")

        # ----------------------------------------------------------------
        # Optional: compute and save anatomical volumes from segmentation
        # ----------------------------------------------------------------
        compute_vols = kwargs.get("compute_volumes", self.compute_volumes)
        volumes_tsv: Path | None = None
        volumes_dict: dict[str, float] = {}

        if compute_vols and "seg" in outputs:
            try:
                vol_data = _compute_volumes(outputs["seg"])

                volumes_tsv = step_dir / build_bids_name(
                    {"sub": sub, "ses": ses, "desc": "supersynth"},
                    suffix="volumes", extension=".tsv",
                )

                rows = [
                    {
                        "label_id": lid,
                        "label_name": name,
                        "n_voxels": n_vox,
                        "volume_mm3": round(vol_mm3, 4),
                    }
                    for lid, (name, vol_mm3, n_vox) in sorted(vol_data.items())
                ]
                write_derivative_table(
                    pd.DataFrame(rows, columns=["label_id", "label_name", "n_voxels", "volume_mm3"]),
                    volumes_tsv, "Volumes estimated from the SuperSynth segmentation.", {
                        "label_id": "Integer segmentation label.",
                        "label_name": "Anatomical region name.",
                        "n_voxels": "Number of voxels assigned to the region.",
                        "volume_mm3": "Regional volume in cubic millimeters.",
                    },
                )

                volumes_dict = {name: vol_mm3 for _, (name, vol_mm3, _) in vol_data.items()}
                self.logger.info(
                    f"Saved SuperSynth volumes ({len(rows)} regions) → {volumes_tsv.name}"
                )
            except Exception as e:
                self.logger.warning(f"SuperSynth volume computation failed: {e}")

        # ----------------------------------------------------------------
        # Update context
        # ----------------------------------------------------------------
        if context is not None:
            context["super_synth_dir"] = step_dir
            context["super_synth_outputs"] = outputs

            if volumes_dict:
                context["super_synth_volumes"] = volumes_dict
            if volumes_tsv and volumes_tsv.exists():
                context["super_synth_volumes_tsv"] = volumes_tsv

            # If a synthetic T1w was produced and no preprocessed T1w is set
            # yet, inject it so downstream steps can use it.
            if "synth_t1w" in outputs and "preprocessed_t1w" not in context:
                entities = {
                    "sub": sub, "ses": ses,
                    "suffix": "T1w", "desc": "synthT1w",
                }
                context["preprocessed_t1w"] = ImageFile(
                    img=outputs["synth_t1w"],
                    entities={k: v for k, v in entities.items() if v},
                )

            return context

        # Standalone (no context) — return the output directory.
        return step_dir


def ensure_supersynth_t1w(
    context: dict,
    output_dir: Path,
    config,
    logger: logging.Logger,
    *,
    input_preference: str = "auto",
    mode: str | None = None,
    device: str | None = None,
    sharpen_synths: bool | None = None,
    b0_threshold: float = 50.0,
    reuse_context_outputs: bool = True,
    force: bool = False,
    subdir: str = "supersynth",
) -> ImageFile | None:
    """
    Generate or reuse a SuperSynth synthetic T1w image for downstream steps.

    ``input_preference`` selects the source used by SuperSynth: ``"T1w"``,
    ``"T2w"``, ``"DWI"`` (mean b0), or ``"auto"`` (T1w first, then T2w).
    """
    outputs = context.get("super_synth_outputs", {}) or {}
    existing = outputs.get("synth_t1w")
    entities = {
        k: v for k, v in {
            "sub": context.get("subject"),
            "ses": context.get("session"),
            "desc": "synthT1w",
            "suffix": "T1w",
        }.items() if v
    }

    if reuse_context_outputs and existing and Path(existing).exists() and not force:
        logger.info(f"Using existing SuperSynth T1w: {existing}")
        return ImageFile(entities=entities, img=Path(existing), json=None)

    t1w_files = [
        img for img in [context.get("preprocessed_t1w"), *(context.get("t1w_files") or [])]
        if img is not None
    ]
    t2w_files = [
        img for img in [
            context.get("preprocessed_t2w_coreg"),
            context.get("preprocessed_t2w"),
            *(context.get("t2w_files") or []),
        ]
        if img is not None
    ]
    preference = str(input_preference or "auto").lower()
    anat_input = None
    if preference in {"dwi", "b0", "diffusion", "mean_b0"}:
        dwi_input = context.get("current_image")
        if not isinstance(dwi_input, DWIFile):
            dwi_candidates = context.get("preprocessed_dwis") or context.get("dwi_files") or []
            dwi_input = dwi_candidates[0] if dwi_candidates else None
        if isinstance(dwi_input, DWIFile):
            mean_b0 = extract_mean_b0_for_supersynth(
                dwi_input,
                Path(output_dir) / subdir / "desc-meanB0_supersynthInput.nii.gz",
                logger,
                b0_threshold=float(b0_threshold),
                force=force,
            )
            anat_input = ImageFile(
                entities={**entities, "desc": "meanB0", "suffix": "dwi"},
                img=mean_b0,
                json=None,
            )
    elif preference == "t2w":
        anat_input = t2w_files[0] if t2w_files else None
    elif preference == "t1w":
        anat_input = t1w_files[0] if t1w_files else None
    else:
        anat_input = t1w_files[0] if t1w_files else (t2w_files[0] if t2w_files else None)

    if anat_input is None:
        logger.warning("SuperSynth T1w requested but no anatomical input was available.")
        return None

    ss_dir = Path(output_dir) / subdir
    ss_dir.mkdir(parents=True, exist_ok=True)
    current_outputs = find_supersynth_outputs(ss_dir)
    synth_path = current_outputs.get("synth_t1w", expected_supersynth_output(ss_dir, "synth_t1w"))

    if not synth_path.exists() or force:
        logger.info(f"Generating SuperSynth T1w from {Path(anat_input.img).name}")
        freesurfer.mri_super_synth(
            in_file=anat_input.img,
            out_dir=ss_dir,
            mode=mode or config.get("anat.super_synth.mode", "invivo"),
            threads=getattr(config, "n_cpus", -1),
            device=device if device is not None else config.get("anat.super_synth.device"),
            sharpen_synths=(
                bool(sharpen_synths)
                if sharpen_synths is not None
                else bool(config.get("anat.super_synth.sharpen_synths", False))
            ),
            overwrite=force,
        )
        current_outputs = find_supersynth_outputs(ss_dir)
        synth_path = current_outputs.get("synth_t1w", synth_path)

    if not synth_path.exists():
        found = sorted(path.name for path in ss_dir.glob("*"))
        logger.warning(
            f"SuperSynth did not produce a recognized T1w output in {ss_dir}. "
            f"Found: {found}"
        )
        return None

    context.setdefault("super_synth_outputs", {}).update(current_outputs or {"synth_t1w": synth_path})
    context["super_synth_dir"] = ss_dir
    return ImageFile(entities=entities, img=synth_path, json=None)


def ensure_supersynth_outputs_for_image(
    input_image: ImageLike,
    output_dir: Path,
    config,
    logger: logging.Logger,
    *,
    mode: str | None = None,
    device: str | None = None,
    sharpen_synths: bool | None = None,
    force: bool = False,
) -> dict[str, Path]:
    """Run SuperSynth for a specific image and return recognized outputs."""
    in_path = Path(input_image.img if hasattr(input_image, "img") else input_image)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = find_supersynth_outputs(out_dir)
    # Rerun when the input changed since the synthetic contrasts were made:
    # a stale pair yields a transform for a different image position.
    stale = not outputs_current(
        [outputs[key] for key in ("synth_t1w", "synth_t2w") if key in outputs],
        (in_path,),
    )
    if force or stale or "synth_t1w" not in outputs or "synth_t2w" not in outputs:
        if stale and not force and outputs:
            logger.info(f"SuperSynth outputs are older than {in_path.name}; regenerating.")
            force = True
        logger.info(f"Generating SuperSynth contrast set from {in_path.name}")
        freesurfer.mri_super_synth(
            in_file=in_path,
            out_dir=out_dir,
            mode=mode or config.get("anat.super_synth.mode", "invivo"),
            threads=getattr(config, "n_cpus", -1),
            device=device if device is not None else config.get("anat.super_synth.device"),
            sharpen_synths=(
                bool(sharpen_synths)
                if sharpen_synths is not None
                else bool(config.get("anat.super_synth.sharpen_synths", False))
            ),
            overwrite=force,
        )
        outputs = find_supersynth_outputs(out_dir)

    return outputs


def ensure_matched_supersynth_registration_inputs(
    fixed_image: ImageLike,
    moving_image: ImageLike,
    output_dir: Path,
    config,
    logger: logging.Logger,
    *,
    required_contrasts: tuple[str, ...] = ("synth_t1w",),
    fixed_subdir: str = "fixed",
    moving_subdir: str = "moving",
    mode: str | None = None,
    device: str | None = None,
    sharpen_synths: bool | None = None,
    force: bool = False,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """
    Create contrast-matched synthetic images for registration estimation.

    Both the fixed and moving source images are passed independently through
    SuperSynth. Callers should estimate the transform from the returned
    synthetic images and apply it to their original fixed/moving images.
    """
    root = Path(output_dir)
    helper_kwargs = {
        "mode": mode,
        "device": device,
        "sharpen_synths": sharpen_synths,
        "force": force,
    }
    fixed_outputs = ensure_supersynth_outputs_for_image(
        fixed_image,
        root / fixed_subdir,
        config,
        logger,
        **helper_kwargs,
    )
    moving_outputs = ensure_supersynth_outputs_for_image(
        moving_image,
        root / moving_subdir,
        config,
        logger,
        **helper_kwargs,
    )

    missing = [
        contrast
        for contrast in required_contrasts
        if contrast not in fixed_outputs or contrast not in moving_outputs
    ]
    if missing:
        raise ValidationError(
            "Matched SuperSynth registration did not produce "
            f"{', '.join(missing)} for both fixed and moving images."
        )

    logger.info(
        "Prepared matched SuperSynth registration inputs (%s) for fixed=%s "
        "and moving=%s",
        ", ".join(required_contrasts),
        Path(fixed_image.img if hasattr(fixed_image, "img") else fixed_image).name,
        Path(moving_image.img if hasattr(moving_image, "img") else moving_image).name,
    )
    return fixed_outputs, moving_outputs
