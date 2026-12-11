"""Live time series (FSLeyes "Time series" panel) for 4D base images and overlays."""

from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np

from .viewer_volumes import (
    VOLUME_SUFFIXES,
    file_geometry,
    open_volume,
    volume_signature,
)

SCALES = {"raw": "Raw", "percent": "% of mean", "normalised": "Normalised (z)"}
TRACE_COLORS = ("#70d9ca", "#f2a65a", "#b49cff", "#ff7f9f", "#9be36a", "#6aa8ff")


@lru_cache(maxsize=2)
def _series_array(path, version):
    """The whole 4D array, read once. Compressed files cannot be read one voxel at a time."""
    image = open_volume(path)
    if image.ndim != 4 or image.shape[-1] < 2:
        return None
    return np.asanyarray(image.dataobj)


def series_array(path):
    return _series_array(*volume_signature(path))


def series_at_world(path, world):
    """A voxel's signal across volumes, at the nearest voxel of the image's own grid (``None`` outside)."""
    data = series_array(path)
    if data is None:
        return None
    native = nib.affines.apply_affine(np.linalg.inv(file_geometry(path).native_affine), world)
    voxel = tuple(int(i) for i in np.rint(native))
    if not all(0 <= i < size for i, size in zip(voxel, data.shape[:3], strict=True)):
        return None
    values = np.asarray(data[voxel], dtype=float)
    return np.where(np.isfinite(values), values, np.nan)


def sidecar_bvalues(path, frames):
    """b-values from a BIDS/FSL ``.bval`` next to a diffusion image, when their count matches."""
    name = Path(path).name
    stem = next((name[:-len(suffix)] for suffix in VOLUME_SUFFIXES if name.lower().endswith(suffix)), name)
    bval = Path(path).with_name(f"{stem}.bval")
    try:
        values = np.loadtxt(bval, ndmin=1)
    except (OSError, ValueError):
        return None
    return values if values.size == frames else None


def scaled(values, scale):
    if scale == "percent":
        mean = np.nanmean(values)
        return 100 * values / mean if mean else values
    if scale == "normalised":
        spread = np.nanstd(values)
        return (values - np.nanmean(values)) / spread if spread else values - np.nanmean(values)
    return values


def timeseries_figure(series, frame, scale):
    """Plot ``series``: a list of ``(path, label, values, bvalues)``. The first trace may set the volume."""
    from plotly import graph_objects as go

    figure = go.Figure()
    for index, (path, label, values, bvalues) in enumerate(series):
        color = TRACE_COLORS[index % len(TRACE_COLORS)]
        marker = dict(size=5, color=color)
        hover = "Volume %{x}<br>%{y:.5g}<extra>" + label + "</extra>"
        if bvalues is not None:
            # Colour diffusion volumes by shell so b=0 and each shell are easy to tell apart.
            marker = dict(size=6, color=np.asarray(bvalues, dtype=float).tolist(), colorscale="Viridis", showscale=index == 0,
                          colorbar=dict(title="b", thickness=8, len=.8))
            hover = "Volume %{x} · b=%{marker.color:.0f}<br>%{y:.5g}<extra>" + label + "</extra>"
        y = [None if not np.isfinite(value) else float(value) for value in scaled(values, scale)]
        figure.add_trace(go.Scatter(x=list(range(len(values))), y=y, name=label,
                                    mode="lines+markers", line=dict(color=color, width=1.5), marker=marker,
                                    customdata=[path] * len(values), hovertemplate=hover))
    figure.add_vline(x=frame or 0, line_color="#e6edf3", line_width=1, line_dash="dot")
    figure.update_layout(template="plotly_dark", paper_bgcolor="#171b21", plot_bgcolor="#101317",
                         margin=dict(l=48, r=12, t=8, b=34), showlegend=len(series) > 1,
                         legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom", font=dict(size=11)),
                         xaxis_title="Volume (0-based)", yaxis_title=SCALES.get(scale, "Raw"),
                         uirevision="timeseries", font=dict(size=11))
    return figure
