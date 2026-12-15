"""Motion index for relaxometry (SPGR / bSSFP / IR-SPGR) motion correction.

Each volume's rigid/affine registration to the shared SPGR reference is turned
into a 4x4 world-space (RAS, mm) matrix. Displacement is summarized with the
Jenkinson (2002) RMS deviation over a sphere of radius ``radius_mm`` centred on
the reference image. This is the measure FSL MCFLIRT reports as absolute and
relative mean displacement, and is the same idea as eddy's movement RMS used
for the diffusion motion index (``qc_mot_abs`` / ``qc_mot_rel``).

* ``abs_rms_mm``: displacement of volume *i* relative to the SPGR reference.
* ``rel_rms_mm``: displacement of volume *i* relative to volume *i-1* of the
  same modality, in input order (series order, then volume order). This is
  file order, not acquisition time.

The RMS deviation of a rigid transform equals that of its inverse, and is the
same in LPS and RAS, so backend direction conventions (ANTs maps fixed->moving;
FLIRT and LTA map moving->fixed) do not change the rigid result. Each backend is
internally consistent, so relative values are valid too.

Reference: Jenkinson M. Measuring transformation error by RMS deviation.
FMRIB Technical Report TR99MJ1, 2002.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import nibabel as nib
import numpy as np

DEFAULT_RADIUS_MM = 80.0
TSV_COLUMNS = (
    "modality",
    "series",
    "volume",
    "abs_rms_mm",
    "rel_rms_mm",
    "translation_mm",
    "rotation_deg",
)
COLUMN_DESCRIPTIONS = {
    "modality": {"Description": "Relaxometry sequence (SPGR, SSFP, IR-SPGR)."},
    "series": {"Description": "Motion-corrected output series the volume belongs to."},
    "volume": {"Description": "Zero-based volume index within the series."},
    "abs_rms_mm": {
        "Description": "RMS displacement relative to the SPGR reference (Jenkinson 2002).",
        "Units": "mm",
    },
    "rel_rms_mm": {
        "Description": "RMS displacement relative to the previous volume of the same modality; n/a for the first.",
        "Units": "mm",
    },
    "translation_mm": {
        "Description": "Magnitude of the translation relative to the SPGR reference.",
        "Units": "mm",
    },
    "rotation_deg": {
        "Description": "Rotation angle (axis-angle) relative to the SPGR reference.",
        "Units": "degrees",
    },
}

_LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# Displacement measures
# ---------------------------------------------------------------------------
def rms_displacement(
    transform: np.ndarray,
    center: Sequence[float],
    radius_mm: float = DEFAULT_RADIUS_MM,
) -> float:
    """Jenkinson RMS deviation of a 4x4 world transform over a sphere."""
    matrix = np.asarray(transform, dtype=float)
    linear = matrix[:3, :3] - np.eye(3)
    offset = matrix[:3, 3] + linear @ np.asarray(center, dtype=float)
    value = (radius_mm**2 / 5.0) * np.trace(linear.T @ linear) + offset @ offset
    return float(math.sqrt(max(value, 0.0)))


def rotation_angle_deg(transform: np.ndarray) -> float:
    """Axis-angle rotation of the proper-rotation part of a transform."""
    linear = np.asarray(transform, dtype=float)[:3, :3]
    left, _, right_t = np.linalg.svd(linear)
    rotation = left @ right_t
    if np.linalg.det(rotation) < 0:
        left[:, -1] *= -1
        rotation = left @ right_t
    cosine = np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def image_center_ras(image: str | Path) -> np.ndarray:
    """World (RAS, mm) coordinate of the image's voxel-grid centre."""
    nii = nib.load(str(image))
    half = (np.asarray(nii.shape[:3], dtype=float) - 1.0) / 2.0
    return (nii.affine @ np.append(half, 1.0))[:3]


# ---------------------------------------------------------------------------
# Backend transform readers -> 4x4 world (RAS) matrices
# ---------------------------------------------------------------------------
def ants_affine_to_ras(transform_path: str | Path) -> np.ndarray:
    """Read an ANTs/ITK linear ``.mat`` as a RAS 4x4 (fixed -> moving points)."""
    parameters, center = _read_itk_affine(Path(transform_path))
    linear = parameters[:9].reshape(3, 3)
    translation = parameters[9:12]
    lps = np.eye(4)
    lps[:3, :3] = linear
    lps[:3, 3] = translation + center - linear @ center
    return _LPS_TO_RAS @ lps @ _LPS_TO_RAS


def _read_itk_affine(path: Path) -> tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.io import loadmat

        payload = loadmat(str(path))
        center = np.asarray(payload.get("fixed", np.zeros(3)), dtype=float).ravel()
        for key, value in payload.items():
            if key.startswith("__") or key == "fixed":
                continue
            values = np.asarray(value, dtype=float).ravel()
            if values.size == 12:
                return values, center[:3] if center.size >= 3 else np.zeros(3)
    except Exception:
        pass
    import ants

    transform = ants.read_transform(str(path))
    parameters = np.asarray(transform.parameters, dtype=float).ravel()
    if parameters.size < 12:
        raise ValueError(f"Not a 3D linear ANTs transform: {path}")
    center = np.asarray(transform.fixed_parameters, dtype=float).ravel()[:3]
    return parameters[:12], center


def _fsl_scaling(image: str | Path) -> np.ndarray:
    """FSL scaled-voxel matrix (voxel -> FSL mm), with FSL's x flip."""
    nii = nib.load(str(image))
    zooms = np.asarray(nii.header.get_zooms()[:3], dtype=float)
    scaling = np.diag([*zooms, 1.0])
    if np.linalg.det(nii.affine[:3, :3]) > 0:
        flip = np.eye(4)
        flip[0, 0] = -1.0
        flip[0, 3] = nii.shape[0] - 1
        scaling = scaling @ flip
    return scaling


def fsl_affine_to_ras(
    matrix_path: str | Path,
    moving: str | Path,
    reference: str | Path,
) -> np.ndarray:
    """Read a FLIRT ``.mat`` as a RAS 4x4 (moving -> reference points)."""
    flirt = np.loadtxt(str(matrix_path), dtype=float).reshape(4, 4)
    moving_affine = nib.load(str(moving)).affine
    reference_affine = nib.load(str(reference)).affine
    return (
        reference_affine
        @ np.linalg.inv(_fsl_scaling(reference))
        @ flirt
        @ _fsl_scaling(moving)
        @ np.linalg.inv(moving_affine)
    )


def lta_affine_to_ras(
    lta_path: str | Path,
    moving: str | Path,
    reference: str | Path,
) -> np.ndarray:
    """Read a FreeSurfer LTA as a RAS 4x4 (moving -> reference points)."""
    lines = [line.strip() for line in Path(lta_path).read_text().splitlines()]
    lta_type = None
    rows: list[list[float]] = []
    for index, line in enumerate(lines):
        if line.startswith("type") and "=" in line:
            lta_type = int(line.split("=", 1)[1].split()[0])
        if line.split() == ["1", "4", "4"]:
            rows = [
                [float(value) for value in lines[index + offset].split()[:4]]
                for offset in range(1, 5)
            ]
            break
    if lta_type is None or len(rows) != 4:
        raise ValueError(f"Could not parse LTA transform: {lta_path}")
    matrix = np.asarray(rows, dtype=float)
    if lta_type == 1:  # LINEAR_RAS_TO_RAS
        return matrix
    if lta_type == 0:  # LINEAR_VOX_TO_VOX
        return (
            nib.load(str(reference)).affine
            @ matrix
            @ np.linalg.inv(nib.load(str(moving)).affine)
        )
    raise ValueError(f"Unsupported LTA type {lta_type} in {lta_path}")


def backend_transform_to_ras(
    method: str,
    transform,
    moving: str | Path,
    reference: str | Path,
) -> np.ndarray:
    """Convert one backend transform (or ANTs transform list) to RAS 4x4."""
    if method == "ants":
        paths = transform if isinstance(transform, (list, tuple)) else [transform]
        linear = [Path(p) for p in paths if str(p).endswith(".mat")]
        if not linear:
            raise ValueError("ANTs registration produced no linear .mat transform")
        result = np.eye(4)
        for path in linear:
            result = result @ ants_affine_to_ras(path)
        return result
    if method == "fsl":
        return fsl_affine_to_ras(transform, moving, reference)
    if method == "synthmorph":
        return lta_affine_to_ras(transform, moving, reference)
    raise ValueError(f"Unsupported motion-correction method: {method!r}")


def compose_two_stage(method: str, within: np.ndarray, cross: np.ndarray) -> np.ndarray:
    """Total volume<->SPGR transform from within- and cross-stage matrices."""
    if method == "ants":  # fixed -> moving points: SPGR -> SSFPref -> volume
        return within @ cross
    return cross @ within  # moving -> fixed points: volume -> SSFPref -> SPGR


# ---------------------------------------------------------------------------
# Tables and summaries
# ---------------------------------------------------------------------------
def motion_rows(
    transforms: Sequence[np.ndarray | None],
    *,
    center: Sequence[float],
    radius_mm: float = DEFAULT_RADIUS_MM,
    modality: str,
    series: str,
) -> list[dict]:
    """Per-volume motion rows for one series (``rel`` filled in later).

    A ``None`` transform (one that could not be read) gives an ``n/a`` row.
    """
    rows = []
    for index, transform in enumerate(transforms):
        row = {
            "modality": modality,
            "series": series,
            "volume": index,
            "abs_rms_mm": None,
            "rel_rms_mm": None,
            "translation_mm": None,
            "rotation_deg": None,
            "_transform": None,
        }
        if transform is not None:
            matrix = np.asarray(transform, dtype=float)
            row.update(
                abs_rms_mm=rms_displacement(matrix, center, radius_mm),
                translation_mm=float(np.linalg.norm(matrix[:3, 3])),
                rotation_deg=rotation_angle_deg(matrix),
                _transform=matrix,
            )
        rows.append(row)
    return rows


def fill_relative(
    rows: list[dict],
    *,
    center: Sequence[float],
    radius_mm: float = DEFAULT_RADIUS_MM,
    previous: np.ndarray | None = None,
) -> np.ndarray | None:
    """Fill ``rel_rms_mm`` in row order and return the last transform.

    ``previous`` carries the last transform of an earlier series of the same
    modality so relative motion continues across series.
    """
    for row in rows:
        current = row.get("_transform")
        if current is not None and previous is not None:
            row["rel_rms_mm"] = rms_displacement(
                current @ np.linalg.inv(previous), center, radius_mm
            )
        previous = current
    return previous


def _finite(values: Iterable) -> np.ndarray:
    array = np.asarray(
        [float(v) for v in values if v is not None and v != "n/a"], dtype=float
    )
    return array[np.isfinite(array)]


def summarize(rows: Sequence[dict]) -> dict:
    """Mean/max absolute and relative RMS, overall and per modality."""

    def block(subset: Sequence[dict]) -> dict:
        absolute = _finite(r.get("abs_rms_mm") for r in subset)
        relative = _finite(r.get("rel_rms_mm") for r in subset)
        return {
            "NumberOfVolumes": len(subset),
            "MeanAbsoluteRMS_mm": float(absolute.mean()) if absolute.size else None,
            "MaxAbsoluteRMS_mm": float(absolute.max()) if absolute.size else None,
            "MeanRelativeRMS_mm": float(relative.mean()) if relative.size else None,
            "MaxRelativeRMS_mm": float(relative.max()) if relative.size else None,
        }

    modalities = sorted({str(r["modality"]) for r in rows})
    return {
        "Overall": block(rows),
        "ByModality": {m: block([r for r in rows if r["modality"] == m]) for m in modalities},
    }


def write_motion_table(rows: Sequence[dict], path: Path) -> Path:
    """Write rows as a BIDS-style TSV (``n/a`` for missing values)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(TSV_COLUMNS)
        for row in rows:
            out = []
            for column in TSV_COLUMNS:
                value = row.get(column)
                if value is None:
                    out.append("n/a")
                elif isinstance(value, float):
                    out.append(f"{value:.6f}")
                else:
                    out.append(str(value))
            writer.writerow(out)
    return path


def read_motion_table(path: Path) -> list[dict]:
    """Read a motion TSV written by :func:`write_motion_table`."""
    rows = []
    with Path(path).open(newline="") as handle:
        for raw in csv.DictReader(handle, delimiter="\t"):
            row: dict = {}
            for column in TSV_COLUMNS:
                value = raw.get(column)
                if column in {"modality", "series"}:
                    row[column] = value
                elif column == "volume":
                    row[column] = int(value)
                else:
                    row[column] = None if value in (None, "", "n/a") else float(value)
            rows.append(row)
    return rows


def write_motion_sidecar(
    path: Path,
    *,
    summary: dict,
    method: str,
    radius_mm: float,
    reference: str | None,
) -> Path:
    """Write the TSV's JSON sidecar: column descriptions plus summary."""
    payload = {
        **COLUMN_DESCRIPTIONS,
        "MotionIndex": {
            "Measure": "RMS deviation (Jenkinson 2002)",
            "SphereRadius_mm": radius_mm,
            "RegistrationBackend": method,
            "Reference": reference,
            "RelativeOrder": "file and volume order within each modality",
            **summary,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


__all__ = [
    "DEFAULT_RADIUS_MM",
    "ants_affine_to_ras",
    "backend_transform_to_ras",
    "compose_two_stage",
    "fill_relative",
    "fsl_affine_to_ras",
    "image_center_ras",
    "lta_affine_to_ras",
    "motion_rows",
    "read_motion_table",
    "rms_displacement",
    "rotation_angle_deg",
    "summarize",
    "write_motion_sidecar",
    "write_motion_table",
]
