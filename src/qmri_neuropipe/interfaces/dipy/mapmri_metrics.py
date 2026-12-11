"""MAP-MRI metric names, output suffixes and fODF peak extraction (shared by the plain and GNL fits)."""

from __future__ import annotations

import logging

import numpy as np

# One logger name for the whole package, as before the split.
logger = logging.getLogger("qmri_neuropipe.interfaces.dipy")


_MAPMRI_METRIC_ALIASES = {
    'rtop': 'rtop',
    'rtap': 'rtap',
    'rtpp': 'rtpp',
    'qiv': 'qiv',
    'msd': 'msd',
    'ng': 'ng',
    'peak': 'peaks',
    'peaks': 'peaks',
    'ng_par': 'ng_par',
    'ng_parallel': 'ng_par',
    'parng': 'ng_par',
    'ng_perp': 'ng_perp',
    'ng_perpendicular': 'ng_perp',
    'perng': 'ng_perp',
}


def _normalize_mapmri_metrics(metrics):
    normalized = []
    seen = set()
    for metric in metrics:
        canonical = _MAPMRI_METRIC_ALIASES.get(str(metric).strip().lower())
        if canonical and canonical not in seen:
            normalized.append(canonical)
            seen.add(canonical)
    return normalized


def _mapmri_metric_suffix(metric: str) -> str:
    canonical = _MAPMRI_METRIC_ALIASES.get(str(metric).strip().lower(), str(metric).strip().lower())
    if canonical == 'peaks':
        return 'PEAKS'
    if canonical == 'ng_par':
        return 'NG_PAR'
    if canonical == 'ng_perp':
        return 'NG_PERP'
    return canonical.upper()


def _mapmri_peaks_from_fit(
    fit,
    *,
    n_peaks: int = 3,
    relative_peak_threshold: float = 0.5,
    min_separation_angle: float = 25.0,
):
    from dipy.data import default_sphere
    from dipy.direction import peak_directions

    # DIPY's Cython peak_directions implementation requires a double buffer.
    odf = np.asarray(fit.odf(default_sphere), dtype=np.float64)
    odf_flat = odf.reshape((-1, odf.shape[-1]))
    peaks = np.zeros((odf_flat.shape[0], n_peaks * 3), dtype=np.float32)

    for idx, voxel_odf in enumerate(odf_flat):
        directions, _, _ = peak_directions(
            voxel_odf,
            default_sphere,
            relative_peak_threshold=relative_peak_threshold,
            min_separation_angle=min_separation_angle,
            is_symmetric=True,
        )
        if directions is None or len(directions) == 0:
            continue
        directions = np.asarray(directions[:n_peaks], dtype=np.float32)
        peaks[idx, : directions.shape[0] * 3] = directions.reshape(-1)

    return peaks.reshape(odf.shape[:-1] + (n_peaks * 3,))
