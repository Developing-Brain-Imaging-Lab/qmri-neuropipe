"""Local file browsing and per-overlay controls for the Workbench viewer."""

import os
import re
from pathlib import Path, PureWindowsPath
from shutil import rmtree
from tempfile import TemporaryDirectory, mkdtemp

import nibabel as nib
import numpy as np

from .viewer_labels import checked_color, parse_label_selection, read_label_table
from .viewer_panels import COLORMAPS, overlay_name, palette_colors, position_to_voxel
from .viewer_volumes import VOLUME_SUFFIXES, file_geometry, is_viewer_image, open_volume

# Cool hues for the negative half of statistical maps (FSLeyes "negative colour map").
NEGATIVE_PALETTES = {"Cool": "Cool", "Winter": "Winter", **{name: name for name in COLORMAPS}}
_VECTOR_NAME = re.compile(r"(^|[_-])v1($|_)")


def palette_options(palettes):
    """Use the same ramp as the canvas and export, with accessible option names."""
    from dash import html

    return [{
        "value": name, "search": label, "label": html.Span([
            html.Span(className="viewer-palette-ramp",
                      style={"background": f"linear-gradient(to right, {', '.join(palette_colors(name))})"},
                      **{"aria-hidden": "true"}),
            html.Span(label),
        ], className="viewer-palette-option"),
    } for name, label in palettes.items()]


def jump_to_location(shape, affine, coordinates, units):
    """Resolve a location in the displayed grid or RAS world space."""
    point = np.asarray(coordinates, dtype=float)
    if not np.isfinite(point).all():
        raise ValueError("Enter all three coordinates.")
    if units == "world":
        point = nib.affines.apply_affine(np.linalg.inv(affine), point)
    elif not np.equal(point, np.rint(point)).all():
        raise ValueError("Enter whole voxel indices.")
    indices = np.rint(point)
    if np.any(indices < 0) or np.any(indices >= shape):
        raise ValueError("That location is outside the base image.")
    return tuple(100 * index / max(1, size - 1) for index, size in zip(indices, shape, strict=True))


def voxel_series(path, positions):
    """Read a single voxel across frames in a 4D base image."""
    image = open_volume(path)
    if image.ndim != 4 or image.shape[-1] < 2:
        raise ValueError("Open a 4D base image with multiple frames.")
    geometry = file_geometry(path)
    voxel = position_to_voxel(geometry.display_shape, positions)
    native_voxel = tuple(np.rint(nib.affines.apply_affine(geometry.display_to_native, voxel)).astype(int))
    from .viewer_timeseries import series_array

    values = np.asarray(series_array(path)[native_voxel], dtype=float)  # Cached: one read per file.
    return voxel, np.where(np.isfinite(values), values, np.nan)


def volume_histogram(data, bins, *, ignore_zero=True):
    """Summarize all selected finite voxels, independently of display clipping."""
    include = np.isfinite(data)
    if ignore_zero:
        include &= data != 0
    values = np.asarray(data[include], dtype=float)
    if not values.size:
        raise ValueError("No finite voxels match the histogram settings.")
    low, median, high = np.percentile(values, [2, 50, 98])
    if values.min() == values.max():
        centers, widths, counts = [median], [max(abs(median) * .01, 1e-6)], [values.size]
    else:
        counts, edges = np.histogram(values, bins=bins)
        widths = np.diff(edges)
        centers = edges[:-1] + widths / 2
    return centers, widths, np.asarray(counts), (low, median, high)


def list_volume_folder(folder):
    """Resolve ``folder`` and list its subfolders and volume files as dropdown options.

    Hidden entries are skipped; names sort case-insensitively.
    """
    folder = Path(folder).expanduser().resolve()
    folders, images = [], []
    for path in sorted(folder.iterdir(), key=lambda item: item.name.casefold()):
        if path.name.startswith("."):
            continue
        if path.is_dir():
            folders.append({"label": path.name, "value": str(path)})
        elif is_viewer_image(path) and path.is_file():
            images.append({"label": path.name, "value": str(path)})
    return folder, folders, images


def image_picker_layout(initial_path=None):
    from dash import dcc, html

    location = Path(initial_path).parent if initial_path else Path.home()
    return html.Div([
        html.Button("Open images…", id="viewer-native-open", className="primary", type="button"),
        html.Button("Add overlays…", id="viewer-native-overlays", type="button"),
        html.Div(id="viewer-native-status", role="status"),
        html.Details([
            html.Summary("Browse by folder"),
            html.Div([
                html.Div([
                    html.Label("Folder", htmlFor="viewer-folder"),
                    dcc.Input(id="viewer-folder", value=str(location), debounce=True),
                    html.Button("Go", id="viewer-folder-go"),
                    html.Button("Up", id="viewer-folder-up"),
                    html.Button("Home", id="viewer-folder-home"),
                    html.Label("Subfolders", htmlFor="viewer-subfolder"),
                    dcc.Dropdown(id="viewer-subfolder", placeholder="Open a subfolder"),
                ]),
                html.Div([
                    html.Label("Volume files", htmlFor="viewer-browser-files"),
                    html.Div(dcc.Checklist(id="viewer-browser-files", value=[]), className="viewer-file-list"),
                    html.Div(id="viewer-folder-status", role="status", className="note"),
                ]),
            ], className="viewer-picker-grid"),
            html.Button("Open selected images", id="viewer-pick-base", disabled=True, className="primary"),
            html.Button("Add selected as overlays", id="viewer-pick-overlays", disabled=True),
            dcc.Store(id="viewer-folder-current"),
        ], id="viewer-browser"),
    ])


def register_image_picker(app, open_images):
    from dash import Input, Output, State, ctx, no_update
    from flask import request

    # Browsers give us file contents, while the desktop bridge supplies paths.
    selected_files = TemporaryDirectory(prefix="qneuro-viewer-")

    @app.server.post("/viewer/open-files")
    def open_browser_files():
        files = request.files.getlist("images")
        if not files:
            return {"error": "Select at least one NIfTI, FreeSurfer, or MRtrix volume."}, 400
        # Keep original names (including BIDS entities) and allow multiple files
        # with the same basename. Each selection lives for the viewer session.
        batch = Path(mkdtemp(dir=selected_files.name))
        paths = []
        try:
            for index, file in enumerate(files):
                name = PureWindowsPath(file.filename or "").name
                if not is_viewer_image(Path(name)):
                    raise ValueError(f"Choose a volume with one of these extensions: {', '.join(VOLUME_SUFFIXES)}. Got {name}.")
                folder = batch / str(index)
                folder.mkdir()
                path = folder / name
                file.save(path)
                paths.append(str(path))
            return {"paths": open_images(paths)}
        except (OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
            rmtree(batch, ignore_errors=True)
            return {"error": str(exc)}, 400

    @app.callback(
        Output("viewer-folder", "value"), Output("viewer-subfolder", "options"), Output("viewer-subfolder", "value"),
        Output("viewer-browser-files", "options"), Output("viewer-browser-files", "value"),
        Output("viewer-folder-status", "children"), Output("viewer-folder-current", "data"),
        Input("viewer-folder-go", "n_clicks"), Input("viewer-folder-up", "n_clicks"),
        Input("viewer-folder", "n_submit"), Input("viewer-subfolder", "value"), Input("viewer-folder-home", "n_clicks"),
        State("viewer-folder", "value"), State("viewer-folder-current", "data"),
    )
    def browse_folder(_go, _up, _enter, subfolder, _home, typed, current):
        action = ctx.triggered_id
        if action == "viewer-subfolder" and not subfolder:
            return (no_update,) * 7
        folder = Path(typed or Path.home()).expanduser()
        if action == "viewer-subfolder":
            folder = Path(subfolder)
        elif action == "viewer-folder-up":
            folder = Path(current or folder).parent
        elif action == "viewer-folder-home":
            folder = Path.home()
        try:
            folder, folders, images = list_volume_folder(folder)
        except (OSError, RuntimeError, ValueError) as exc:
            return no_update, no_update, None, no_update, no_update, str(exc), no_update
        status = "" if images else "No NIfTI, FreeSurfer, or MRtrix volumes in this folder."
        return str(folder), folders, None, images, [], status, str(folder)

    @app.callback(Output("viewer-pick-base", "disabled"), Output("viewer-pick-overlays", "disabled"),
                  Input("viewer-browser-files", "value"))
    def selection_buttons(paths):
        return not paths, not paths

    @app.callback(Output("viewer-picked", "data"), Input("viewer-pick-base", "n_clicks"),
                  Input("viewer-pick-overlays", "n_clicks"), State("viewer-browser-files", "value"),
                  prevent_initial_call=True)
    def select_files(base_clicks, overlay_clicks, paths):
        if not paths:
            return no_update
        target = "paths" if ctx.triggered_id == "viewer-pick-base" else "overlays"
        return {"paths": paths, "target": target, "event": [base_clicks, overlay_clicks]}


def layer_list_layout():
    """Overlay list (FSLeyes bottom-left panel): the stack, top layer first, with the base pinned last.

    ``overlay.value`` stays the bottom-to-top source of truth; ``overlay-focus``
    (hidden) holds the selected overlay for every other callback.
    """
    from dash import dcc, html

    def action(text, key, title):
        return html.Button(text, id=key, type="button", disabled=True, title=title, **{"aria-label": title})

    return html.Div([
        html.Div([
            html.H3("Overlay list", id="layer-inspector-title"),
            html.Div([
                action("▲", "overlay-up", "Move the selected layer up"),
                action("▼", "overlay-down", "Move the selected layer down"),
                action("Hide", "layer-toggle", "Hide or show the selected layer (O)"),
                action("✕", "overlay-remove", "Remove the selected layer"),
            ], className="layer-actions", role="toolbar", **{"aria-label": "Selected layer actions"}),
        ], className="fsl-panel-header"),
        html.Div(id="mesh-list", className="layer-list mesh-list", role="listbox",
                 **{"aria-label": "Surfaces and streamlines"}),
        html.Div(id="layer-list", className="layer-list", role="listbox",
                 **{"aria-labelledby": "layer-inspector-title"}),
        html.Button(id="layer-base-row", className="layer-row layer-base", type="button", disabled=True,
                    title="Select the base image"),
        dcc.Store(id="layer-eye-click"),
        dcc.Store(id="layer-row-click"),
        html.Div(dcc.Dropdown(id="overlay-focus", clearable=False), hidden=True),
    ], className="layer-inspector")


def layer_quick_controls():
    """FSLeyes overlay display toolbar: the settings changed most often, for the selected overlay."""
    from dash import dcc, html

    return html.Div([
        html.Div([html.Span("Opacity", className="fsl-mini-label"),
                  html.Div(dcc.Slider(0, 100, 1, id="layer-opacity", marks=None, tooltip={"placement": "bottom"},
                                      updatemode="mouseup"), className="fsl-slider")],
                 className="fsl-field", title="Opacity (%)"),
        html.Div([
            html.Div([html.Span("Min", className="fsl-mini-label"),
                      dcc.Input(id="layer-min", debounce=True, type="number", placeholder="Auto",
                                className="fsl-number")], className="fsl-field", title="Display minimum"),
            html.Div([html.Span("Max", className="fsl-mini-label"),
                      dcc.Input(id="layer-max", debounce=True, type="number", placeholder="Auto",
                                className="fsl-number")], className="fsl-field", title="Display maximum"),
            html.Div(dcc.Dropdown(palette_options({name: name for name in COLORMAPS}), id="layer-palette",
                                  clearable=False), className="fsl-palette", title="Colour map"),
            html.Div(dcc.Dropdown(palette_options(NEGATIVE_PALETTES), id="layer-negative",
                                  placeholder="− map off"), className="fsl-palette",
                     title="Negative colour map (GPU canvas): mirrored range for statistics"),
        ], id="layer-continuous-options", className="fsl-group"),
    ], id="layer-quick", className="fsl-group")


def layer_form_layout(paths=()):
    """Full settings for the selected overlay (FSLeyes "Overlay display settings")."""
    from dash import dcc, html

    return html.Div([
        html.Div([
            html.Label("Display as", htmlFor="layer-display"),
            dcc.Dropdown({"continuous": "Continuous volume", "labels": "Segmentation labels", "mask": "Binary mask",
                          "vector": "Vector (RGB direction)"}, id="layer-display", clearable=False),
            dcc.Checklist({"colorbar": "Show colour bar", "show_zero": "Show zero values",
                           "invert": "Invert colour map"}, id="layer-flags", className="choices"),
            html.Div([
                html.Div([html.Label("Hide below", htmlFor="layer-threshold"),
                          dcc.Input(id="layer-threshold", debounce=True, type="number", placeholder="None")]),
                html.Div([html.Label("Hide above", htmlFor="layer-clip-above"),
                          dcc.Input(id="layer-clip-above", debounce=True, type="number", placeholder="None")]),
            ], className="pair"),
            html.Div([
                html.Label("Lookup table", htmlFor="layer-lut"),
                dcc.Input(id="layer-lut", debounce=True, placeholder="Path to a .lut, .txt or .tsv file"),
                html.Label("Visible label IDs", htmlFor="layer-label-ids"),
                dcc.Input(id="layer-label-ids", debounce=True, placeholder="All labels, or e.g. 2, 17, 53"),
                html.Details([
                    html.Summary("Region colours and IDs"),
                    html.Div(id="layer-region-key", className="viewer-region-key"),
                ]),
            ], id="layer-label-options", hidden=True),
            html.Div([
                html.Label("Mask colour", htmlFor="layer-mask-color"),
                dcc.Input(id="layer-mask-color", debounce=True, placeholder="#42cbb7"),
                html.P("Clipping bounds refine which nonzero values enter the mask before inversion.", className="note"),
            ], id="layer-mask-options", hidden=True),
            html.Div([
                dcc.Checklist({"lines": "Show as lines"}, id="layer-vector-flags", className="choices"),
                html.Label("Modulate brightness by", htmlFor="layer-modulate"),
                dcc.Dropdown(id="layer-modulate", placeholder="None (e.g. choose FA)"),
                html.P("Vector layers use the GPU canvas. The image needs three frames (x, y, z).", className="note"),
            ], id="layer-vector-options", hidden=True),
            dcc.Checklist({"outline": "Outline only"}, id="layer-outline", className="choices", style={"display": "none"}),
            dcc.Checklist({"invert": "Invert mask"}, id="layer-invert", className="choices", style={"display": "none"}),
            html.Label("Colour bar label", htmlFor="layer-label"),
            dcc.Input(id="layer-label", debounce=True, placeholder="Metric and units"),
            html.Div([
                html.Div([html.Label("Volume (0-based)", htmlFor="layer-volume"),
                          dcc.Input(id="layer-volume", debounce=True, type="number", min=0, step=1)]),
                html.Div([
                    html.Label("Interpolation", htmlFor="layer-interpolation"),
                    dcc.Dropdown({"nearest": "Nearest", "linear": "Linear"}, id="layer-interpolation", clearable=False),
                ], id="layer-interpolation-options"),
            ], className="pair"),
            html.Label("Different voxel grids", htmlFor="layer-grid"),
            dcc.Dropdown({"strict": "Require matching grids", "nearest": "Resample · nearest (labels)",
                          "linear": "Resample · linear (continuous maps)"}, id="layer-grid", clearable=False),
            html.Div(id="layer-file-info", className="note"),
            html.Button("Reset layer display", id="layer-reset"),
        ], id="layer-controls", className="layer-form", hidden=True),
        html.P("Select an overlay in the overlay list.", id="layer-empty", className="note"),
        dcc.Store(id="overlay-settings", data={path: layer_defaults(path, index) for index, path in enumerate(paths)}),
        html.Div(id="layer-status", role="status", className="note"),
    ])


def layer_list_items(paths, selected, settings):
    """Rows for the layer stack, top layer first. Pattern IDs index into ``paths`` (bottom-to-top)."""
    from dash import html

    settings = settings or {}
    rows = []
    for index in reversed(range(len(paths))):
        path = paths[index]
        layer = {**layer_defaults(path, index), **settings.get(path, {})}
        visible = layer.get("visible", True)
        name = layer.get("label") or overlay_name(path)
        display = layer.get("display", "continuous")
        if display == "labels":
            badge = html.Span("LUT", className="layer-badge", title="Segmentation labels")
        elif display == "vector":
            badge = html.Span("RGB", className="layer-badge layer-badge-rgb", title="Vector (RGB direction)")
        elif display == "mask":
            badge = html.Span(className="layer-badge", title="Binary mask",
                              style={"background": layer.get("mask_color") or "#42cbb7"})
        else:
            palette = layer.get("palette") or layer_palette(index)
            badge = html.Span(className="layer-badge", title=palette, style={
                "background": f"linear-gradient(to right, {', '.join(palette_colors(palette, 8))})"})
        is_selected = path == selected
        rows.append(html.Div([
            html.Button("◉" if visible else "○", id={"type": "layer-eye", "index": index}, type="button",
                        className="layer-eye", title=f"{'Hide' if visible else 'Show'} {name}",
                        **{"aria-pressed": "true" if visible else "false",
                           "aria-label": f"{'Hide' if visible else 'Show'} {name}"}),
            html.Button([
                html.Span(str(index + 1), className="layer-z"),
                html.Span(name, className="layer-name"),
                html.Span(Path(path).name, className="layer-file"),
            ], id={"type": "layer-row", "index": index}, type="button", className="layer-select", title=path),
            badge,
            html.Span(f"{round(layer.get('opacity', 60))}%", className="layer-opacity"),
        ], className="layer-row" + (" is-selected" if is_selected else "") + ("" if visible else " is-hidden"),
            role="option", **{"aria-selected": "true" if is_selected else "false"}))
    return rows


def layer_palette(index):
    return COLORMAPS[index % len(COLORMAPS)]


def layer_defaults(path, index):
    filename = Path(path).name.lower()
    for suffix in VOLUME_SUFFIXES:
        if filename.endswith(suffix):
            filename = filename[:-len(suffix)]
            break
    if filename.endswith("_dseg") or filename in {"aseg", "aparc+aseg", "wmparc", "aparc.a2009s+aseg",
                                                    "aparc.dktatlas+aseg"}:
        display = "labels"
    elif filename.endswith("_mask"):
        display = "mask"
    elif _VECTOR_NAME.search(filename):
        display = "vector"
    else:
        display = "continuous"
    defaults = {"palette": layer_palette(index), "display": display}
    if display == "labels" and (table := default_label_table(path, filename)):
        defaults["lut"] = table
    return defaults


def default_label_table(path, stem):
    """A lookup table that belongs with a segmentation: BIDS ``*_dseg.tsv`` beside it, else FreeSurfer's LUT."""
    sidecar = Path(path).with_name(f"{Path(path).name[:len(stem)]}.tsv")
    if stem.endswith("_dseg") and sidecar.is_file():
        return str(sidecar)
    freesurfer = os.environ.get("FREESURFER_HOME")
    if freesurfer and stem in {"aseg", "aparc+aseg", "wmparc", "aparc.a2009s+aseg", "aparc.dktatlas+aseg"}:
        table = Path(freesurfer) / "FreeSurferColorLUT.txt"
        if table.is_file():
            return str(table)
    return None


def register_overlay_controls(app):
    from time import time_ns

    from dash import ALL, Input, Output, State, ctx, html, no_update

    fields = {
        "layer-flags": "flags", "layer-palette": "palette", "layer-opacity": "opacity",
        "layer-min": "lower", "layer-max": "upper", "layer-threshold": "threshold",
        "layer-clip-above": "clip_above", "layer-label": "label", "layer-volume": "volume",
        "layer-grid": "grid", "layer-interpolation": "interpolation",
        "layer-display": "display", "layer-lut": "lut", "layer-label-ids": "label_ids",
        "layer-mask-color": "mask_color", "layer-outline": "outline", "layer-invert": "invert_mask",
        "layer-negative": "negative", "layer-vector-flags": "vector_flags", "layer-modulate": "modulate",
    }

    @app.callback(Output("layer-continuous-options", "hidden"), Output("layer-label-options", "hidden"),
                  Output("layer-mask-options", "hidden"), Output("layer-interpolation-options", "hidden"),
                  Output("layer-outline", "style"), Output("layer-invert", "style"),
                  Output("layer-vector-options", "hidden"),
                  Input("layer-display", "value"))
    def show_display_options(display):
        categorical = display in {"labels", "mask"}
        vector = display == "vector"
        return (categorical or vector, display != "labels", display != "mask", categorical or vector,
                {} if categorical else {"display": "none"}, {} if display == "mask" else {"display": "none"},
                not vector)

    @app.callback(Output("layer-modulate", "options"), Input("overlay", "value"), Input("base", "value"))
    def modulation_sources(paths, base):
        sources = [path for path in [base, *(paths or [])] if path]
        return [{"label": Path(path).name, "value": path, "title": path} for path in dict.fromkeys(sources)]

    @app.callback(Output("overlay-focus", "options"), Output("overlay-focus", "value"),
                  Input("overlay", "value"), Input("layer-row-click", "data"), Input("viewer-scene", "data"),
                  State("overlay-focus", "value"))
    def layer_selection(paths, row_click, scene, selected):
        paths = paths or []
        if scene and "viewer-scene.data" in ctx.triggered_prop_ids and scene.get("focus") in paths:
            selected = scene["focus"]
        if ctx.triggered_id == "layer-row-click":
            path = (row_click or {}).get("path")
            return no_update, path if path in paths else no_update
        entries = [{"label": f"{index + 1}. {Path(path).name}", "value": path, "title": path}
                   for index, path in enumerate(paths)]
        return entries, selected if selected in paths else (paths[-1] if paths else None)

    def relay_click(paths):
        # Re-rendered rows report n_clicks=None; only a real click is relayed.
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict) or not any(item["value"] for item in ctx.triggered):
            return no_update
        index = trigger["index"]
        paths = paths or []
        return {"path": paths[index], "event": time_ns()} if 0 <= index < len(paths) else no_update

    @app.callback(Output("layer-eye-click", "data"), Input({"type": "layer-eye", "index": ALL}, "n_clicks"),
                  State("overlay", "value"), prevent_initial_call=True)
    def relay_eye(_clicks, paths):
        return relay_click(paths)

    @app.callback(Output("layer-row-click", "data"), Input({"type": "layer-row", "index": ALL}, "n_clicks"),
                  State("overlay", "value"), prevent_initial_call=True)
    def relay_row(_clicks, paths):
        return relay_click(paths)

    @app.callback(Output("layer-list", "children"), Output("layer-base-row", "children"),
                  Output("layer-base-row", "disabled"), Output("layer-base-row", "className"),
                  Input("overlay", "value"), Input("overlay-focus", "value"), Input("overlay-settings", "data"),
                  Input("base", "value"), Input("layer-kind", "data"))
    def render_layer_list(paths, selected, settings, base, kind):
        base_selected = kind == "base" or (kind != "mesh" and not paths)
        selected = None if base_selected or kind == "mesh" else selected
        base_row = [html.Span("B", className="layer-z"),
                    html.Span(Path(base).name if base else "No base image", className="layer-file", title=base or ""),
                    html.Span("base", className="layer-opacity")]
        row_class = "layer-row layer-base" + (" is-selected" if base_selected and base else "")
        return layer_list_items(paths or [], selected, settings), base_row, not base, row_class

    @app.callback(Output("layer-controls", "hidden"), Output("overlay-down", "disabled"),
                  Output("overlay-up", "disabled"), Output("overlay-remove", "disabled"),
                  Output("layer-toggle", "disabled"), Output("layer-volume", "max"),
                  Output("layer-file-info", "children"), Output("layer-empty", "hidden"),
                  Input("overlay-focus", "value"), Input("overlay", "value"))
    def layer_form(selected, paths):
        paths = paths or []
        if selected not in paths:
            return True, True, True, True, True, 0, "", False
        index = paths.index(selected)
        try:
            image = open_volume(selected)
            maximum = image.shape[3] - 1 if image.ndim == 4 else 0
            dimensions = " × ".join(map(str, image.shape))
            spacing = " × ".join(f"{size:.3g}" for size in image.header.get_zooms()[:3])
            units = "mm" if isinstance(image, nib.MGHImage) else image.header.get_xyzt_units()[0]
            info = f"{dimensions} voxels · {spacing} {units} · {image.get_data_dtype()}"
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            maximum, info = 0, str(exc)
        return False, index == 0, index == len(paths) - 1, False, False, maximum, info, True

    @app.callback(Output("layer-toggle", "children"), Input("overlay-focus", "value"), Input("overlay-settings", "data"))
    def visibility_label(selected, settings):
        return "Hide" if (settings or {}).get(selected, {}).get("visible", True) else "Show"

    @app.callback(Output("overlay-settings", "data"), Output("layer-status", "children"),
                  *(Output(key, "value") for key in fields),
                  Input("layer-toggle", "n_clicks"), Input("layer-reset", "n_clicks"), Input("layer-eye-click", "data"),
                  Input("viewer-scene", "data"), Input("overlay", "value"), Input("overlay-focus", "value"),
                  *(Input(key, "value") for key in fields),
                  State("overlay-settings", "data"), State("layer-volume", "max"))
    def edit_layer(_toggle, _reset, eye_click, scene, paths, selected, *args):
        values = args[:len(fields)]
        settings, max_frame = args[-2:]
        settings = settings or {}
        paths = paths or []
        untouched = (no_update,) * len(fields)
        additions = {path: layer_defaults(path, index) for index, path in enumerate(paths)
                     if path not in settings}
        settings = {**settings, **additions} if additions else settings
        initial_settings = settings if additions else no_update
        # A loaded viewer scene brings its own layer settings (see viewer_scenes.py).
        scene_loaded = bool(scene) and "viewer-scene.data" in ctx.triggered_prop_ids
        if scene_loaded:
            settings = {**settings, **(scene.get("overlay_settings") or {})}
            initial_settings = settings
        if not scene_loaded and ctx.triggered_id == "layer-eye-click":
            # Eye toggles act on their own row without changing the selected layer.
            target = (eye_click or {}).get("path")
            if target not in paths:
                return initial_settings, "", *untouched
            layer = settings.get(target, {})
            return {**settings, target: {**layer, "visible": not layer.get("visible", True)}}, "", *untouched
        if selected not in paths:
            return initial_settings, "", *untouched

        action = "overlay" if scene_loaded else ctx.triggered_id
        layer = settings[selected]
        if action in (None, "overlay-focus", "overlay", "layer-reset"):
            defaults = dict(layer_defaults(selected, paths.index(selected)), opacity=60, volume=0, grid="strict",
                            interpolation="nearest", mask_color="#42cbb7")
            if action == "layer-reset":
                layer = {"visible": layer.get("visible", True), **defaults}
                initial_settings = {**settings, selected: layer}
            flags = [flag for flag in ("colorbar", "show_zero", "invert") if layer.get(flag, flag == "colorbar")]
            values = [flags if name == "flags" else layer.get(name, defaults.get(name)) for name in fields.values()]
            for field, flag in (("layer-outline", "outline"), ("layer-invert", "invert")):
                index = list(fields).index(field)
                values[index] = [flag] if values[index] else []
            return initial_settings, "", *values
        if action == "layer-toggle":
            visible = not layer.get("visible", True)
            return {**settings, selected: {**layer, "visible": visible}}, "", *untouched

        # Apply the fields that actually changed. Invalid ranges leave the
        # last valid image in view while the user finishes the edit.
        updated = dict(layer)
        names = []
        for key, value in zip(fields, values, strict=True):
            if f"{key}.value" not in ctx.triggered_prop_ids:
                continue
            name = fields[key]
            names.append(name)
            if name == "flags":
                updated.update(colorbar="colorbar" in (value or ()), show_zero="show_zero" in (value or ()),
                               invert="invert" in (value or ()))
            elif name in {"outline", "invert_mask"}:
                updated[name] = bool(value)
            elif name in {"mask_color", "label_ids"}:
                try:
                    if name == "mask_color":
                        updated[name] = checked_color(value or "#42cbb7")
                    else:
                        parse_label_selection(value)
                        updated[name] = value
                except ValueError as exc:
                    return no_update, str(exc), *untouched
            elif name == "lut":
                try:
                    path = (value or "").strip()
                    if path:
                        read_label_table(path)
                    updated[name] = path
                except (OSError, RuntimeError, ValueError) as exc:
                    return no_update, str(exc), *untouched
            elif name == "label":
                updated[name] = (value or "").strip()
            elif name == "volume":
                if value is not None and (not np.isfinite(value) or not 0 <= value <= (max_frame or 0) or value != int(value)):
                    return no_update, f"Enter a whole frame number from 0 to {max_frame or 0}.", *untouched
                updated[name] = int(value or 0)
            elif name == "opacity":
                if value is None or not 0 <= value <= 100:
                    return no_update, "Enter an opacity between 0 and 100.", *untouched
                updated[name] = value
            else:
                updated[name] = value
        # Read both endpoints from the form when either one changes, so a
        # second edit can recover from a temporarily reversed range.
        for first, last, message in (
            ("lower", "upper", "Display minimum must be below the maximum."),
            ("threshold", "clip_above", "Upper clipping must be at or above lower clipping."),
        ):
            if first not in names and last not in names:
                continue
            form = dict(zip(fields.values(), values, strict=True))
            low, high = form[first], form[last]
            if any(bound is not None and not np.isfinite(bound) for bound in (low, high)):
                return no_update, "Enter finite display bounds.", *untouched
            if low is not None and high is not None and (low > high or first == "lower" and low == high):
                return no_update, message, *untouched
            updated.update({first: low, last: high})
        if updated == layer:
            return initial_settings, "", *untouched
        return {**settings, selected: updated}, "", *untouched
