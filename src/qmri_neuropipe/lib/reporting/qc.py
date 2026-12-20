"""
Visual quality-control figures for the per-subject report.

``collect_qc_sections`` scans a subject/session derivative folder (and the
matching models folder) and returns report sections with embedded PNGs:

* Brain masks over the preprocessed T1w and the mean b=0 image.
* Registration: T1w contours over the mean b=0 image (world coordinates,
  so it works whether or not the two share a voxel grid).
* Motion: translations, rotations and framewise displacement from the
  ``*_motion.tsv`` tables, FSL eddy ``.eddy_parameters`` and
  ``.eddy_movement_rms`` files.
* Snapshots of quantitative maps (FA, MD, T1, ...).

The scan only reads files. Every figure is optional: a missing input or a
figure that fails to draw is skipped, so QC can never stop a run or a report.
"""

from __future__ import annotations

import base64
import io
import logging
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Map suffixes (the last BIDS name part) shown as snapshots, in this order.
MAP_SUFFIXES = (
    "FA", "MD", "AD", "RD", "T1", "T1map", "R1map", "T2", "T2map", "PD", "M0",
    "MWF", "VFmyelin", "ICVF", "NDI", "ODI", "ISOVF", "FISO", "MK",
)
MAX_MAPS = 12
_NIFTI = (".nii.gz", ".nii")
_DPI = 90


# --------------------------------------------------------------------------- files


def _stem_suffix(path: Path) -> tuple[str, str]:
    name = path.name
    for extension in _NIFTI:
        if name.endswith(extension):
            name = name[: -len(extension)]
            break
    return name, name.rsplit("_", 1)[-1]


def _niftis(directory: Path, pattern: str = "*") -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        path for path in directory.glob(pattern)
        if path.name.endswith(_NIFTI) and path.is_file()
    )


def _first(paths: Iterable[Path], *preferred: str) -> Path | None:
    paths = list(paths)
    for token in preferred:
        for path in paths:
            if token in path.name:
                return path
    return paths[0] if paths else None


def _walk(roots: Sequence[Path], pattern: str) -> list[Path]:
    found: dict[Path, None] = {}
    for root in roots:
        if root.is_dir():
            for path in sorted(root.rglob(pattern)):
                if path.is_file() and not any(p.startswith(".") or p in {"log", "logs"} for p in path.relative_to(root).parts[:-1]):
                    found[path] = None
    return list(found)


def find_qc_inputs(roots: Sequence[Path]) -> dict[str, Any]:
    """Locate the images and tables the QC figures use."""
    roots = [Path(root) for root in roots if root]
    session = roots[0] if roots else Path()
    anat, dwi = session / "anat", session / "dwi"

    t1w = _first(
        [p for p in _niftis(anat, "*_T1w.nii*") if "space-" not in p.name],
        "desc-preproc_T1w", "desc-brain_T1w",
    )
    anat_mask = _first(
        [p for p in _niftis(anat, "*_mask.nii*") if "space-" not in p.name],
        "desc-brain_mask", "desc-preproc_mask",
    )
    dwi_img = _first(_niftis(dwi, "*_dwi.nii*"), "desc-preproc_dwi")
    dwi_mask = _first(_niftis(dwi, "*_mask.nii*"), "desc-brain_mask", "desc-preproc_mask")

    maps: list[Path] = []
    seen: set[str] = set()
    candidates = [p for p in _walk(roots, "*.nii*") if p.name.endswith(_NIFTI)]
    for suffix in MAP_SUFFIXES:
        for path in candidates:
            stem, last = _stem_suffix(path)
            if last == suffix and "space-" not in stem and stem not in seen:
                maps.append(path)
                seen.add(stem)
    return {
        "t1w": t1w,
        "anat_mask": anat_mask,
        "dwi": dwi_img,
        "dwi_mask": dwi_mask,
        "motion_tables": _walk(roots, "*_motion.tsv"),
        "eddy_parameters": _walk(roots, "*.eddy_parameters"),
        "eddy_rms": _walk(roots, "*.eddy_movement_rms"),
        "maps": maps[:MAX_MAPS],
    }


# --------------------------------------------------------------------------- images


def _load(path: Path):
    import nibabel as nib

    return nib.as_closest_canonical(nib.load(str(path)))


def _volume(img) -> np.ndarray:
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    while data.ndim > 3:
        data = data[..., 0]
    return np.nan_to_num(data)


def mean_b0(dwi_path: Path, threshold: float = 50.0):
    """Mean of the b<=``threshold`` volumes (all volumes if no .bval), as a NIfTI image."""
    import nibabel as nib

    img = _load(dwi_path)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.ndim == 3:
        return nib.Nifti1Image(data, img.affine)
    stem, _ = _stem_suffix(dwi_path)
    bval = dwi_path.with_name(f"{stem}.bval")
    index = slice(None)
    if bval.is_file():
        values = np.loadtxt(bval, ndmin=1)
        if values.size == data.shape[-1] and (values <= threshold).any():
            index = values <= threshold
    return nib.Nifti1Image(np.nan_to_num(data[..., index]).mean(axis=-1), img.affine)


def _window(data: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    values = data[mask > 0] if mask is not None and mask.any() else data[data != 0]
    if values.size == 0:
        return 0.0, 1.0
    low, high = np.percentile(values, [2, 98])
    if high <= low:  # flat image: show it mid-grey rather than black
        low, high = min(float(values.min()), 0.0), float(values.max())
        if high <= low:
            high = low + 1.0
    return float(low), float(high)


def _cuts(shape: Sequence[int], axis: int, count: int, data: np.ndarray | None = None) -> list[int]:
    """Evenly spaced slice indices over the extent of non-zero data."""
    size = shape[axis]
    lo, hi = 0, size - 1
    if data is not None and data.any():
        other = tuple(i for i in range(3) if i != axis)
        nonzero = np.flatnonzero(np.abs(data).sum(axis=other) > 0)
        if nonzero.size:
            lo, hi = int(nonzero[0]), int(nonzero[-1])
    return sorted({int(round(v)) for v in np.linspace(lo, hi, count + 2)[1:-1]})


def _take(data: np.ndarray, axis: int, index: int) -> np.ndarray:
    return np.rot90(np.take(data, index, axis=axis))


def _png(fig) -> str:
    import matplotlib.pyplot as plt

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=_DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _figure(src: str, title: str, caption: str) -> dict[str, str]:
    return {"src": src, "title": title, "caption": caption}


def overlay_mosaic(
    background, *, mask=None, contour_from=None, cuts: int = 6, title: str = "",
) -> str:
    """Three rows (axial, coronal, sagittal) of ``background`` slices with a mask
    outline (red) and/or contours of a second image (yellow) on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nibabel.processing import resample_from_to

    base = _volume(background)
    target = (base.shape, background.affine)
    mask_data = (
        _volume(resample_from_to(mask, target, order=0)) > 0 if mask is not None else None
    )
    edge = None
    if contour_from is not None:
        from scipy.ndimage import gaussian_filter

        edge = gaussian_filter(_volume(resample_from_to(contour_from, target, order=1)), 1.0)
        levels = np.percentile(edge[edge > 0], [55, 80]) if (edge > 0).any() else None
    low, high = _window(base, mask_data)
    fig, axes = plt.subplots(3, cuts, figsize=(cuts * 1.9, 6.0), facecolor="black")
    for row, axis in enumerate((2, 1, 0)):
        indices = _cuts(base.shape, axis, cuts, mask_data if mask_data is not None else base)
        for column in range(cuts):
            ax = axes[row, column]
            ax.axis("off")
            if column >= len(indices):
                continue
            index = indices[column]
            ax.imshow(_take(base, axis, index), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
            if mask_data is not None:
                piece = _take(mask_data.astype(np.float32), axis, index)
                if piece.any():
                    ax.contour(piece, levels=[0.5], colors="#ff3b30", linewidths=0.8)
            if edge is not None and levels is not None:
                piece = _take(edge, axis, index)
                if np.ptp(piece) > 0:
                    ax.contour(piece, levels=sorted(set(levels)), colors="#ffd60a", linewidths=0.6)
    if title:
        fig.suptitle(title, color="white", fontsize=10)
    fig.subplots_adjust(wspace=0.02, hspace=0.02)
    return _png(fig)


def map_snapshot(img, title: str) -> str:
    """Axial, coronal and sagittal mid-slices of a quantitative map with a colorbar."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = _volume(img)
    low, high = _window(data)
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), facecolor="white")
    image = None
    for ax, axis in zip(axes, (2, 1, 0), strict=True):
        cuts = _cuts(data.shape, axis, 1, data)
        index = cuts[0] if cuts else data.shape[axis] // 2
        image = ax.imshow(_take(data, axis, index), cmap="gray", vmin=low, vmax=high, interpolation="nearest")
        ax.axis("off")
    fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02)
    fig.suptitle(title, fontsize=10)
    return _png(fig)


# --------------------------------------------------------------------------- motion


def _read_motion_tsv(path: Path) -> dict[str, np.ndarray]:
    import pandas as pd

    frame = pd.read_csv(path, sep="\t")
    series = {}
    for key, columns in (
        ("translation (mm)", ["trans_x", "trans_y", "trans_z"]),
        ("rotation (rad)", ["rot_x", "rot_y", "rot_z"]),
        ("framewise displacement (mm)", ["framewise_displacement"]),
    ):
        present = [c for c in columns if c in frame]
        if present:
            series[key] = frame[present].to_numpy(dtype=float)
    return series


def _read_eddy(parameters: Path | None, rms: Path | None) -> dict[str, np.ndarray]:
    series = {}
    if parameters is not None:
        values = np.loadtxt(parameters, ndmin=2)
        if values.shape[1] >= 6:
            series["translation (mm)"] = values[:, 0:3]
            series["rotation (rad)"] = values[:, 3:6]
    if rms is not None:
        values = np.loadtxt(rms, ndmin=2)
        if values.shape[1] >= 2:
            series["displacement RMS (mm): absolute, relative"] = values[:, 0:2]
    return series


def motion_plot(series: dict[str, np.ndarray], title: str) -> str:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {3: ("x", "y", "z"), 2: ("absolute", "relative"), 1: ("",)}
    fig, axes = plt.subplots(len(series), 1, figsize=(8.4, 1.8 * len(series)), sharex=True, squeeze=False)
    for ax, (name, values) in zip(axes[:, 0], series.items(), strict=True):
        for column, label in zip(values.T, labels.get(values.shape[1], [""] * values.shape[1]), strict=False):
            ax.plot(column, linewidth=1.0, label=label or None)
        ax.set_ylabel(name, fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
        if values.shape[1] > 1:
            ax.legend(fontsize=7, loc="upper right", ncols=values.shape[1], frameon=False)
    axes[-1, 0].set_xlabel("volume", fontsize=8)
    fig.suptitle(title, fontsize=10)
    return _png(fig)


def _motion_summary(series: dict[str, np.ndarray]) -> dict[str, str]:
    summary = {}
    fd = series.get("framewise displacement (mm)")
    if fd is not None and fd.size > 1:
        summary["Mean FD (mm)"] = f"{np.mean(fd[1:]):.3f}"
        summary["Max FD (mm)"] = f"{np.max(fd):.3f}"
    rms = series.get("displacement RMS (mm): absolute, relative")
    if rms is not None and rms.size:
        summary["Mean relative RMS (mm)"] = f"{np.mean(rms[1:, 1]) if len(rms) > 1 else 0:.3f}"
    translation = series.get("translation (mm)")
    if translation is not None and translation.size:
        summary["Max |translation| (mm)"] = f"{np.max(np.abs(translation)):.3f}"
    return summary


# --------------------------------------------------------------------------- sections


def _safe(label: str, build):
    try:
        return build()
    except Exception as exc:  # QC must never stop a run or a report
        logger.warning("QC figure '%s' skipped: %s", label, exc)
        return None


def collect_qc_sections(roots: Sequence[Path]) -> list[dict[str, Any]]:
    """
    Build the report's QC sections from a subject/session folder.

    ``roots[0]`` is the subject (or session) derivative folder; later roots
    (for example the models folder) are searched for motion tables and maps.
    Each section is ``{"title", "description", "figures", "details"}``.
    """
    found = find_qc_inputs(roots)
    sections: list[dict[str, Any]] = []

    figures = []
    b0 = _safe("mean b0", lambda: mean_b0(found["dwi"])) if found["dwi"] else None
    t1w = _safe("T1w", lambda: _load(found["t1w"])) if found["t1w"] else None
    if t1w is not None and found["anat_mask"]:
        src = _safe("T1w mask", lambda: overlay_mosaic(t1w, mask=_load(found["anat_mask"])))
        if src:
            figures.append(_figure(src, "T1w brain mask", f"{found['anat_mask'].name} (red) over {found['t1w'].name}."))
    if b0 is not None and found["dwi_mask"]:
        src = _safe("DWI mask", lambda: overlay_mosaic(b0, mask=_load(found["dwi_mask"])))
        if src:
            figures.append(_figure(src, "DWI brain mask", f"{found['dwi_mask'].name} (red) over the mean b=0 image."))
    if figures:
        sections.append({
            "title": "Brain masks",
            "description": "The red outline should follow the brain edge without cutting cortex or including skull.",
            "figures": figures, "details": {},
        })

    if b0 is not None and t1w is not None:
        src = _safe("registration", lambda: overlay_mosaic(b0, contour_from=t1w))
        if src:
            sections.append({
                "title": "Registration",
                "description": "Yellow contours of the T1w drawn over the mean b=0 image, in world coordinates. "
                               "They should follow the ventricles and the brain edge.",
                "figures": [_figure(src, "T1w to DWI", f"{found['t1w'].name} contours over {found['dwi'].name}.")],
                "details": {},
            })

    motion_figures, motion_details = [], {}
    for table in found["motion_tables"]:
        series = _safe(table.name, lambda table=table: _read_motion_tsv(table))
        if series:
            src = _safe(table.name, lambda series=series, table=table: motion_plot(series, table.name))
            if src:
                motion_figures.append(_figure(src, "Motion", table.name))
                motion_details.update({f"{k} · {table.name}": v for k, v in _motion_summary(series).items()})
    rms_by_stem = {path.name.removesuffix(".eddy_movement_rms"): path for path in found["eddy_rms"]}
    stems = {path.name.removesuffix(".eddy_parameters"): path for path in found["eddy_parameters"]}
    for stem in sorted(set(stems) | set(rms_by_stem)):
        series = _safe(stem, lambda stem=stem: _read_eddy(stems.get(stem), rms_by_stem.get(stem)))
        if series:
            src = _safe(stem, lambda series=series, stem=stem: motion_plot(series, f"eddy: {Path(stem).name}"))
            if src:
                motion_figures.append(_figure(src, "Eddy motion", Path(stem).name))
                motion_details.update({f"{k} · eddy": v for k, v in _motion_summary(series).items()})
    if motion_figures:
        sections.append({
            "title": "Head motion",
            "description": "Per-volume motion estimates. Spikes mark volumes to check for artifacts.",
            "figures": motion_figures, "details": motion_details,
        })

    map_figures = []
    for path in found["maps"]:
        stem, suffix = _stem_suffix(path)
        src = _safe(path.name, lambda path=path, stem=stem: map_snapshot(_load(path), stem))
        if src:
            map_figures.append(_figure(src, suffix, path.name))
    if map_figures:
        sections.append({
            "title": "Quantitative maps",
            "description": "Mid-slice snapshots, windowed to the 2nd-98th percentile of non-zero voxels.",
            "figures": map_figures, "details": {},
        })
    return sections
