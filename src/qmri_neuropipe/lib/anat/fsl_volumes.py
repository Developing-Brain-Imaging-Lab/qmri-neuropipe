"""FSL FAST tissue volumes and FSL FIRST subcortical volumes for the anatomical pipeline.

Restores the FAST/FIRST volume options removed in February 2026, on top of the
existing ``interfaces.fsl`` wrappers. Tables are written as ROI stats TSVs
(``desc-fast`` / ``desc-first``) next to the FreeSurfer ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from ...core import BaseProcessingStep, ValidationError
from ...interfaces import fsl
from ...io.derivative_tables import roi_stats_path, write_roi_stats

# FAST -t values.
FAST_IMAGE_TYPES = {"t1": 1, "t1w": 1, "t2": 2, "t2w": 2, "pd": 3, "pdw": 3}


def _path(value: Any) -> Path | None:
    if value is None:
        return None
    return Path(getattr(value, "img", value))


def volumes_table(volumes: dict[str, float]) -> pd.DataFrame:
    """ROI stats rows (one Volume per structure) from ``*_Volume_mm3`` / ``*_mm3`` keys."""
    rows = []
    for name, value in volumes.items():
        roi = name.removesuffix("_Volume_mm3").removesuffix("_mm3")
        rows.append({"roi_name": roi, "model": "Structural", "metric": "Volume",
                     "mean": value, "median": value, "std": 0})
    return pd.DataFrame(rows)


class FSLVolumesStep(BaseProcessingStep):
    """Run FSL FAST and/or FIRST on the preprocessed T1w and write regional volumes.

    FAST runs on the skull-stripped T1w (``preprocessed_t1w_brain``, or the T1w
    masked with ``brain_mask``); FIRST runs on the whole-head T1w, as
    ``run_first_all`` does its own brain extraction.
    """

    def __init__(
        self,
        config,
        logger=None,
        provenance=None,
        fast: bool = True,
        first: bool = True,
        fast_img_type: int | str = 1,
        fast_num_classes: int = 3,
        first_structures: str = "all",
        first_method: str = "auto",
    ):
        super().__init__(config, logger, provenance)
        self.fast = bool(fast)
        self.first = bool(first)
        if isinstance(fast_img_type, str):
            key = fast_img_type.strip().lower()
            if key not in FAST_IMAGE_TYPES:
                raise ValueError(f"anat.fsl_volumes.fast_img_type must be T1, T2 or PD, not {fast_img_type!r}")
            fast_img_type = FAST_IMAGE_TYPES[key]
        self.fast_img_type = int(fast_img_type)
        self.fast_num_classes = int(fast_num_classes)
        self.first_structures = first_structures
        self.first_method = first_method

    # ------------------------------------------------------------------
    def run(self, context: dict, output_dir: Path, force: bool = False, **kwargs) -> dict:
        t1w = _path(context.get("preprocessed_t1w"))
        if t1w is None or not t1w.exists():
            raise ValidationError("FSL volumes need a preprocessed T1w image.")

        output_dir = Path(output_dir)
        work_dir = output_dir / "fsl"
        work_dir.mkdir(parents=True, exist_ok=True)
        entities = {"sub": context.get("subject"), "ses": context.get("session")}
        context.setdefault("roi_stats_files", {})

        if self.fast:
            brain = self._fast_input(context, t1w, work_dir)
            volumes = self._run_fast(brain, work_dir, force)
            context["fast_volumes"] = volumes
            context["roi_stats_files"]["fast"] = self._write(
                volumes, output_dir, entities, "fast", "FSL FAST tissue volumes (partial-volume sums).")

        if self.first:
            volumes = self._run_first(t1w, work_dir, force)
            context["first_volumes"] = volumes
            context["roi_stats_files"]["first"] = self._write(
                volumes, output_dir, entities, "first", "FSL FIRST subcortical structure volumes.")

        return context

    # ------------------------------------------------------------------
    def _fast_input(self, context: dict, t1w: Path, work_dir: Path) -> Path:
        brain = _path(context.get("preprocessed_t1w_brain"))
        if brain is not None and brain.exists():
            return brain
        mask = _path(context.get("brain_mask"))
        if mask is not None and mask.exists():
            out = work_dir / f"{_stem(t1w)}_brain.nii.gz"
            if not out.exists():
                img = nib.load(str(t1w))
                keep = np.asarray(nib.load(str(mask)).dataobj) > 0
                data = np.asarray(img.dataobj) * keep
                nib.save(nib.Nifti1Image(data.astype(img.get_data_dtype()), img.affine, img.header), str(out))
            return out
        self.logger.warning(
            "FSL FAST works best on a skull-stripped image; no brain mask is available, "
            "so it will run on the whole-head T1w. Enable anat.preprocessing.brain_masking."
        )
        return t1w

    def _run_fast(self, brain: Path, work_dir: Path, force: bool) -> dict[str, float]:
        base = work_dir / f"{_stem(brain)}_fast"
        seg = Path(f"{base}_seg.nii.gz")
        if force and seg.exists():
            seg.unlink()
        if not seg.exists():
            self.logger.info(f"Running FSL FAST on {brain.name}")
            fsl.fast(brain, base, img_type=self.fast_img_type, num_classes=self.fast_num_classes)
        pve = {f"pve_{i}": Path(f"{base}_pve_{i}.nii.gz") for i in range(3)}
        missing = [str(p) for p in pve.values() if not p.exists()]
        if missing:
            raise ValidationError(f"FSL FAST did not write: {', '.join(missing)}")
        return fsl.extract_fast_volumes(pve)

    def _run_first(self, t1w: Path, work_dir: Path, force: bool) -> dict[str, float]:
        first_dir = work_dir / "first"
        combined = first_dir / f"{_stem(t1w)}_all_fast_firstseg.nii.gz"
        if force and combined.exists():
            combined.unlink()
        self.logger.info(f"Running FSL FIRST on {t1w.name}")
        outputs = fsl.first(t1w, first_dir, structures=self.first_structures, method=self.first_method)
        combined = outputs.get("combined")
        if not combined or not Path(combined).exists():
            raise ValidationError(f"FSL FIRST did not write a combined segmentation in {first_dir}")
        return fsl.extract_first_volumes(Path(combined))

    @staticmethod
    def _write(volumes, output_dir, entities, label, description) -> Path:
        out = roi_stats_path(output_dir, entities, label)
        write_roi_stats(volumes_table(volumes), out, description)
        return out


def _stem(path: Path) -> str:
    return path.name.removesuffix(".gz").removesuffix(".nii")


__all__ = ["FAST_IMAGE_TYPES", "FSLVolumesStep", "volumes_table"]
