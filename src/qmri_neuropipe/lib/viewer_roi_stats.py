"""Live statistics inside a region of interest (FSLeyes "Cluster/ROI statistics", Freeview "Show ROI stats").

The ROI is either the drawing on the GPU canvas or a mask overlay. Every
statistic is computed on the base image's displayed voxel grid, so overlays on
other grids use the same resampled values that the viewer shows.

Data flow:
  1. ``assets/qneuro_canvas.js`` posts the drawing (gzip NIfTI, base orientation)
     to ``/viewer/roi-mask`` after each stroke. The route keeps the latest mask
     in memory and the script sets ``roi-drawn`` with its token.
  2. ``roi_stats`` (callback) reads the mask, the base frame and the overlay
     layers from ``display_layers`` and renders one row per ROI label and layer.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass
from secrets import token_urlsafe
from threading import Lock

import nibabel as nib
import numpy as np

from .viewer_panels import overlay_name
from .viewer_volumes import file_geometry, open_volume

DRAWN = "drawn"
MAX_MASKS = 4
COLUMNS = ("ROI", "Layer", "Voxels", "Volume (mm³)", "Mean", "SD", "Median", "Min", "Max")


@dataclass(frozen=True)
class RoiRow:
    roi: str
    layer: str
    voxels: int
    volume: float
    mean: float
    sd: float
    median: float
    minimum: float
    maximum: float

    def cells(self):
        return (self.roi, self.layer, self.voxels, self.volume, self.mean, self.sd, self.median,
                self.minimum, self.maximum)


def drawing_mask(data, base, *, compressed=False):
    """Decode a canvas drawing and return it on the base image's displayed grid (uint8 labels)."""
    raw = bytes(data)
    if compressed:
        raw = gzip.decompress(raw)
    drawing = nib.Nifti1Image.from_bytes(raw)
    reference = open_volume(base)
    labels = np.asanyarray(drawing.dataobj)
    if labels.size != int(np.prod(reference.shape[:3])):
        raise ValueError("The ROI grid does not match the base image.")
    labels = np.rint(labels).astype(np.uint8).reshape(reference.shape[:3])
    return nib.orientations.apply_orientation(labels, file_geometry(base).orientation).astype(np.uint8)


class MaskStore:
    """The few most recent drawings, by token. One local user, so a short list is enough."""

    def __init__(self, limit=MAX_MASKS):
        self._lock = Lock()
        self._limit = limit
        self._masks: dict[str, tuple[str, np.ndarray]] = {}

    def put(self, base, mask):
        token = token_urlsafe(8)
        with self._lock:
            self._masks[token] = (str(base), mask)
            while len(self._masks) > self._limit:
                self._masks.pop(next(iter(self._masks)))
        return token

    def get(self, token, base):
        with self._lock:
            entry = self._masks.get(token or "")
        if entry is None or entry[0] != str(base):
            return None
        return entry[1]


def _summary(values):
    values = values[np.isfinite(values)]
    if not values.size:
        return (np.nan,) * 6
    values = values.astype(np.float64, copy=False)
    return (float(values.mean()), float(values.std(ddof=1)) if values.size > 1 else 0.0, float(np.median(values)),
            float(values.min()), float(values.max()), values.size)


def roi_rows(regions, layers, voxel_volume):
    """One row per (region, layer). ``regions``: ``[(name, bool mask)]``; ``layers``: ``[(name, data)]``."""
    rows = []
    for region, mask in regions:
        count = int(np.count_nonzero(mask))
        for layer, data in layers:
            mean, sd, median, low, high, _ = _summary(np.asarray(data)[mask]) if count else (np.nan,) * 6
            rows.append(RoiRow(region, layer, count, count * voxel_volume, mean, sd, median, low, high))
    return rows


def label_regions(labels, prefix="ROI"):
    """Split a label mask into one region per nonzero value (one region when only one value is drawn)."""
    values = [int(value) for value in np.unique(labels) if value]
    if len(values) <= 1:
        return [(prefix, labels != 0)]
    return [(f"{prefix} {value}", labels == value) for value in values]


def rows_tsv(rows):
    def text(value):
        return f"{value:.6g}" if isinstance(value, float) else str(value)

    lines = ["\t".join(COLUMNS)] + ["\t".join(text(value) for value in row.cells()) for row in rows]
    return "\n".join(lines) + "\n"


def source_options(overlays, settings):
    options = [{"label": "Drawn ROI (GPU canvas)", "value": DRAWN}]
    for path in reversed(overlays or []):
        layer = (settings or {}).get(path, {})
        if layer.get("display") == "vector":
            continue
        options.append({"label": f"Mask · {layer.get('label') or overlay_name(path)}", "value": path, "title": path})
    return options


def roi_stats_layout():
    from dash import dcc, html

    return html.Div([
        html.Div([
            html.Div(dcc.Dropdown(id="roi-stats-source", value=DRAWN, clearable=False,
                                  options=[{"label": "Drawn ROI (GPU canvas)", "value": DRAWN}]),
                     className="fsl-wide", title="Region: the drawing, or the nonzero voxels of an overlay"),
            html.Button("Save table…", id="roi-stats-export", type="button", title="Download the table as TSV"),
            html.Span(id="roi-stats-status", role="status", className="fsl-status"),
        ], className="fsl-goto"),
        html.Div(id="roi-stats-table", className="fsl-roi-stats"),
        dcc.Store(id="roi-drawn"), dcc.Download(id="roi-stats-file"),
    ], id="bottom-roi", hidden=True)


def register_roi_stats(app, display_layers):
    """``display_layers(base, overlays, frame, settings)`` -> ``(base_data, affine, [(source, Overlay)], warnings)``."""
    from urllib.parse import unquote

    from dash import Input, Output, State, dcc, html, no_update
    from flask import request

    masks = MaskStore()

    @app.server.post("/viewer/roi-mask")
    def receive_drawing():
        base = unquote(request.headers.get("X-Qneuro-Base", ""))
        try:
            mask = drawing_mask(request.get_data(), base, compressed=request.headers.get("X-Qneuro-Gzip") == "1")
        except (OSError, ValueError, EOFError, nib.filebasedimages.ImageFileError,
                nib.spatialimages.HeaderDataError) as exc:
            return {"error": str(exc)}, 400
        return {"token": masks.put(base, mask), "voxels": int(np.count_nonzero(mask))}

    @app.callback(Output("roi-stats-source", "options"), Output("roi-stats-source", "value"),
                  Input("overlay", "value"), Input("overlay-settings", "data"), State("roi-stats-source", "value"))
    def list_sources(overlays, settings, current):
        options = source_options(overlays, settings)
        values = [option["value"] for option in options]
        return options, current if current in values else DRAWN

    def compute(drawn, source, base, frame, overlays, settings):
        if not base:
            raise ValueError("Open a base image first.")
        all_visible = {path: {**layer, "visible": True} for path, layer in (settings or {}).items()}
        base_data, affine, layers, warnings = display_layers(base, overlays or [], frame or 0, all_visible)
        if source == DRAWN:
            labels = masks.get((drawn or {}).get("token"), base)
            if labels is None or labels.shape != base_data.shape:
                raise ValueError("Draw on the GPU canvas (D) or choose a mask overlay.")
            regions = label_regions(labels)
        else:
            match = next((layer for path, layer in layers if path == source), None)
            if match is None:
                raise ValueError("That overlay cannot be used as an ROI here. " + " ".join(warnings))
            values = np.where(np.isfinite(match.data), match.data, 0)
            # Segmentations give one region per label; masks and continuous maps use their nonzero voxels.
            labels = np.rint(values).astype(np.int64) if match.categories and not match.mask else values != 0
            regions = label_regions(labels, prefix=match.label)
        if not any(mask.any() for _, mask in regions):
            raise ValueError("The ROI is empty.")
        named = [(f"Base · frame {frame or 0}", base_data)]
        named += [(layer.label, layer.data) for path, layer in layers if path != source]
        voxel_volume = float(np.prod(nib.affines.voxel_sizes(affine)))
        return roi_rows(regions, named, voxel_volume), warnings

    @app.callback(Output("roi-stats-table", "children"), Output("roi-stats-status", "children"),
                  Input("roi-drawn", "data"), Input("roi-stats-source", "value"), Input("base", "value"),
                  Input("volume", "value"), Input("overlay", "value"), Input("overlay-settings", "data"),
                  Input("bottom-tab", "value"))
    def roi_stats(drawn, source, base, frame, overlays, settings, tab):
        if tab != "roi":
            return no_update, no_update
        try:
            rows, warnings = compute(drawn, source, base, frame, overlays, settings)
        except (OSError, ValueError, IndexError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            return [], str(exc)

        def number(value):
            return "—" if not np.isfinite(value) else f"{value:.5g}"

        table = html.Table([
            html.Thead(html.Tr([html.Th(name) for name in COLUMNS])),
            html.Tbody([html.Tr([
                html.Td(row.roi, className="fsl-cell-name"), html.Td(row.layer, className="fsl-cell-name"),
                html.Td(f"{row.voxels:,}", className="fsl-mono"), html.Td(f"{row.volume:.1f}", className="fsl-mono"),
                *(html.Td(number(value), className="fsl-mono")
                  for value in (row.mean, row.sd, row.median, row.minimum, row.maximum)),
            ]) for row in rows]),
        ], className="fsl-table")
        status = "Updates after each stroke and when layers change." + (" " + " ".join(warnings) if warnings else "")
        return table, status

    @app.callback(Output("roi-stats-file", "data"), Output("roi-stats-status", "children", allow_duplicate=True),
                  Input("roi-stats-export", "n_clicks"), State("roi-drawn", "data"), State("roi-stats-source", "value"),
                  State("base", "value"), State("volume", "value"), State("overlay", "value"),
                  State("overlay-settings", "data"), prevent_initial_call=True)
    def export_stats(_click, drawn, source, base, frame, overlays, settings):
        try:
            rows, _ = compute(drawn, source, base, frame, overlays, settings)
        except (OSError, ValueError, IndexError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return dcc.send_string(rows_tsv(rows), "qneuro-roi-stats.tsv"), "Table saved."
