"""Workbench "Synthetic MRI" tab: live synthetic images from T1/T2/M0/ADC maps."""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

import nibabel as nib
import numpy as np

from ..core.utils import staged_output
from .synthetic_mri import (
    DEFAULT_PARAMETERS,
    MAP_NAMES,
    PARAMETER_NAMES,
    SEQUENCES,
    output_name,
    preview_slices,
    synthesize,
)

_MAP_SHORT = {"t1": "T1", "t2": "T2", "m0": "M0", "adc": "ADC"}
# Filename hints for suggesting which map a file is (checked in this order).
_MAP_HINTS = (
    ("adc", ("adc", "_md", "-md", "md.", "meandiff")),
    ("m0", ("m0", "pd", "protondensity", "s0")),
    ("t2", ("t2",)),
    ("t1", ("t1",)),
)
_MAP_LABELS = {"t1": "T1 map", "t2": "T2 map", "m0": "M0 (proton density) map — optional", "adc": "ADC / MD map"}
_PARAMETER_LABELS = {
    "tr": "TR (ms)", "te": "TE (ms)", "ti": "TI (ms)", "fa": "Flip (°)",
    "esp": "Echo sp. (ms)", "nread": "Pulses", "bval": "b (s/mm²)",
}
_PARAMETER_TITLES = {
    "tr": "Repetition time", "te": "Echo time", "ti": "Inversion time", "fa": "Flip angle in degrees",
    "esp": "Echo spacing: time between readout pulses", "nread": "Readout pulses per inversion",
    "bval": "Diffusion weighting",
}
# Slider range and step per parameter; the number box accepts any value.
_PARAMETER_RANGES = {
    "tr": (1, 10000, 1), "te": (1, 300, 1), "ti": (10, 5000, 10), "fa": (1, 180, 1),
    "esp": (2, 20, 0.1), "nread": (16, 512, 1), "bval": (0, 5000, 50),
}
_PLANES = {0: "Sagittal", 1: "Coronal", 2: "Axial"}
_VIEWS = {"ortho": "Three planes", "2": "Axial", "1": "Coronal", "0": "Sagittal"}
_LAYOUTS = {"row": "Row", "column": "Column", "grid": "Grid"}
_PARAMETER_HELP = {
    "mprage": "TR: time between inversions. TI: inversion to the centre of k-space. "
              "Readout: pulses per inversion at the echo spacing.",
    "ir": "T2 map optional: without it T2 decay is ignored.",
}


def suggest_map(filename):
    """Guess which map a file holds from its name ("t1", "t2", "m0", "adc"), or ``None``."""
    name = Path(filename).name.lower()
    for key, hints in _MAP_HINTS:
        if any(hint in name for hint in hints):
            return key
    return None


def _browse_layout(start):
    from dash import dcc, html

    return html.Details([
        html.Summary("Browse for maps"),
        html.Label("Folder", htmlFor="synthetic-folder"),
        dcc.Input(id="synthetic-folder", value=str(start), debounce=True),
        html.Button("Go", id="synthetic-folder-go"),
        html.Button("Up", id="synthetic-folder-up"),
        html.Button("Home", id="synthetic-folder-home"),
        html.Label("Subfolders", htmlFor="synthetic-subfolder"),
        dcc.Dropdown(id="synthetic-subfolder", placeholder="Open a subfolder"),
        html.Label("Volume files", htmlFor="synthetic-browser-files"),
        html.Div(dcc.RadioItems(id="synthetic-browser-files", options=[]), className="viewer-file-list"),
        html.Div(id="synthetic-folder-status", role="status", className="note"),
        html.P("Load the selected file as:", className="note"),
        html.Div([html.Button(f"{_MAP_SHORT[name]} map", id=f"synthetic-use-{name}", disabled=True)
                  for name in MAP_NAMES], className="choices"),
        dcc.Store(id="synthetic-folder-current"),
    ], id="synthetic-browser", open=False)


def _parameter_field(name):
    from dash import dcc, html

    low, high, step = _PARAMETER_RANGES[name]
    value = SEQUENCES["se"].defaults.get(name, DEFAULT_PARAMETERS[name])
    return html.Div([
        html.Label(_PARAMETER_LABELS[name], htmlFor=f"synthetic-{name}", title=_PARAMETER_TITLES[name]),
        html.Div(dcc.Slider(low, high, step, value=value, id=f"synthetic-{name}-slider", marks=None,
                            updatemode="drag", tooltip={"placement": "bottom"})),
        dcc.Input(id=f"synthetic-{name}", type="number", value=value, debounce=True, className="synthetic-number"),
    ], id=f"synthetic-{name}-field", className="synthetic-parameter")


def _image_controls():
    """Sidebar image controls, with the Viewer's icon buttons."""
    from dash import dcc, html

    from .viewer_icons import icon_options

    planes = [{"label": name[0], "value": axis, "title": name} for axis, name in _PLANES.items()]
    return html.Div([
        html.H3("Display"),
        html.Div([
            dcc.RadioItems(icon_options([("ortho", "ortho", "Three planes", None),
                                         ("single", "single", "One plane", None)]),
                           "ortho", id="synthetic-view-mode", inline=True, className="fsl-segment"),
            html.Div(dcc.RadioItems(planes, 2, id="synthetic-plane", inline=True, className="fsl-segment"),
                     id="synthetic-plane-field", hidden=True, title="Plane"),
            html.Div(dcc.RadioItems(icon_options([("row", "row", "1×3 row", None),
                                                  ("column", "column", "3×1 column", None),
                                                  ("grid", "grid", "2×2 grid", None)]),
                                    "row", id="synthetic-layout", inline=True, className="fsl-segment"),
                     id="synthetic-layout-field", title="Layout"),
            dcc.Checklist(icon_options([("crosshairs", "crosshair", "Crosshairs", None),
                                        ("orientation", "labels", "Orientation labels", None)]),
                          ["crosshairs", "orientation"], id="synthetic-display", inline=True,
                          className="fsl-segment"),
        ], className="synthetic-tools", role="toolbar", **{"aria-label": "Image display"}),
        *[html.Div([
            html.Label(_PLANES[axis], htmlFor=f"synthetic-position-{axis}"),
            dcc.Slider(0, 1, 0.005, value=0.5, id=f"synthetic-position-{axis}", marks=None, updatemode="drag"),
        ], className="synthetic-slice") for axis in (0, 1, 2)],
    ], className="synthetic-section")


def synthetic_layout(maps=None):
    from dash import dcc, html

    maps = maps or {}
    first = next((Path(path) for path in maps.values() if path), None)
    start = first.parent if first else Path.home()
    return [
        html.Aside([
            html.H2("Synthetic MRI"),
            _image_controls(),
            html.Details([
                html.Summary("Maps"),
                *[item for name in MAP_NAMES for item in (
                    html.Label(_MAP_LABELS[name], htmlFor=f"synthetic-{name}"),
                    dcc.Input(id=f"synthetic-{name}", value=str(maps[name]) if maps.get(name) else None,
                              placeholder=f"/path/to/{name}.nii.gz", debounce=True),
                )],
                html.Label("T1/T2 map unit", htmlFor="synthetic-units"),
                dcc.RadioItems({"auto": "Detect", "ms": "ms", "s": "s"}, "auto", id="synthetic-units",
                               inline=True, className="fsl-segment"),
                _browse_layout(start),
            ], id="synthetic-maps", open=not any(maps.values()), className="synthetic-section"),
            html.Details([
                html.Summary("Open or save"),
                html.Div([html.Button("Open in Viewer", id="synthetic-generate")], className="synthetic-actions"),
                html.Label("Save as", htmlFor="synthetic-save-path"),
                dcc.Input(id="synthetic-save-path", placeholder="/path/to/synthetic.nii.gz", debounce=True),
                dcc.Checklist({"overwrite": "Overwrite"}, [], id="synthetic-overwrite", inline=True,
                              className="choices"),
                html.Button("Save image", id="synthetic-save", className="primary"),
                html.Div(id="synthetic-save-message", role="status", className="note"),
            ], open=True, className="synthetic-section"),
        ], className="synthetic-sidebar"),
        html.Section([
            html.Div([
                html.Div([
                    html.Label("Sequence", htmlFor="synthetic-sequence"),
                    dcc.Dropdown({key: spec.label for key, spec in SEQUENCES.items()}, "se",
                                 id="synthetic-sequence", clearable=False),
                ], className="synthetic-sequence"),
                *[_parameter_field(name) for name in PARAMETER_NAMES],
                html.Div(id="synthetic-sequence-help", className="note synthetic-help"),
            ], className="synthetic-bar"),
            dcc.Graph(id="synthetic-preview", className="synthetic-graph", responsive=True,
                      style={"flex": "1 1 0", "minHeight": "360px"},
                      config={"displaylogo": False, "displayModeBar": "hover",
                              "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "autoScale2d",
                                                         "toggleSpikelines",
                                                         "hoverClosestCartesian", "hoverCompareCartesian"],
                              "toImageButtonOptions": {"filename": "synthetic_mri", "scale": 2}}),
            dcc.Store(id="synthetic-nav"),
            html.Div(id="synthetic-message", role="status", className="note"),
        ], className="synthetic-main"),
    ]


def _figure(preview, view, layout, display, title):
    """Viewer-style figure: same panels, orientation letters and crosshairs as the Viewer."""
    from .viewer_panels import Sheet, plotly_sheet, slice_panel

    panels = [slice_panel(item.image, item.axis, item.index, preview.indices, preview.spacings, preview.aligned)
              for item in preview.slices]
    for panel, item in zip(panels, preview.slices, strict=True):
        panel.title = f"{_PLANES[item.axis]} · {item.index + 1}/{item.count}"
    values = np.concatenate([item.image[np.isfinite(item.image)].ravel() for item in preview.slices])
    values = values[values > 0]
    high = float(np.percentile(values, 99.5)) if values.size else 1.0
    total = len(panels)
    columns = 1 if view != "ortho" else {"column": 1, "grid": min(2, total)}.get(layout, total)
    rows = (total + columns - 1) // columns
    sheet = Sheet(panels, [], rows, columns, (0.0, high if high > 0 else 1.0))
    figure = plotly_sheet(sheet, opacity=.6, colorbars=("base",), crosshairs="crosshairs" in (display or ()),
                          base_label="Signal", show_orientation="orientation" in (display or ()))
    # Dragging on a slice moves the crosshairs (viewer_interaction.py); the wheel steps slices.
    figure.update_layout(height=None, autosize=True, uirevision="synthetic", dragmode=False,
                         margin={"l": 6, "r": 10, "t": 26, "b": 6},
                         meta={"navigation": {"store": "synthetic-nav", "mode": view,
                                              "voxel": list(preview.indices), "shape": list(preview.shape),
                                              "spacing": list(preview.spacings),
                                              "crosshairs": "crosshairs" in (display or ())}})
    figure.update_annotations(font_size=11)
    return figure


def _empty_figure(message=""):
    from plotly import graph_objects as go

    figure = go.Figure()
    figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#080a0f", height=360,
                         annotations=[{"text": message, "showarrow": False, "font": {"size": 14}}] if message else [])
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    return figure


def register_synthetic(app):
    from dash import Input, Output, State, ctx, no_update

    from .workbench_viewer import list_volume_folder

    session_dir = Path(mkdtemp(prefix="qneuro-synthetic-"))
    parameter_inputs = [Input(f"synthetic-{name}", "value") for name in PARAMETER_NAMES]
    parameter_states = [State(f"synthetic-{name}", "value") for name in PARAMETER_NAMES]
    map_inputs = [Input(f"synthetic-{name}", "value") for name in MAP_NAMES]
    map_states = [State(f"synthetic-{name}", "value") for name in MAP_NAMES]

    def request(values):
        maps = dict(zip(MAP_NAMES, values[:len(MAP_NAMES)], strict=False))
        parameters = dict(zip(PARAMETER_NAMES, values[len(MAP_NAMES):len(MAP_NAMES) + len(PARAMETER_NAMES)], strict=False))
        return maps, parameters

    @app.callback(Output("synthetic-view", "style"), Input("workspace-view", "value"))
    def show_page(view):
        return {} if view == "synthetic" else {"display": "none"}

    @app.callback(
        Output("synthetic-folder", "value"), Output("synthetic-subfolder", "options"),
        Output("synthetic-subfolder", "value"), Output("synthetic-browser-files", "options"),
        Output("synthetic-browser-files", "value"), Output("synthetic-folder-status", "children"),
        Output("synthetic-folder-current", "data"),
        Input("synthetic-folder-go", "n_clicks"), Input("synthetic-folder-up", "n_clicks"),
        Input("synthetic-folder", "n_submit"), Input("synthetic-subfolder", "value"),
        Input("synthetic-folder-home", "n_clicks"),
        State("synthetic-folder", "value"), State("synthetic-folder-current", "data"),
    )
    def browse_folder(_go, _up, _enter, subfolder, _home, typed, current):
        action = ctx.triggered_id
        if action == "synthetic-subfolder" and not subfolder:
            return (no_update,) * 7
        folder = Path(typed or Path.home()).expanduser()
        if action == "synthetic-subfolder":
            folder = Path(subfolder)
        elif action == "synthetic-folder-up":
            folder = Path(current or folder).parent
        elif action == "synthetic-folder-home":
            folder = Path.home()
        try:
            folder, folders, images = list_volume_folder(folder)
        except (OSError, RuntimeError, ValueError) as exc:
            return no_update, no_update, None, no_update, no_update, str(exc), no_update
        status = "" if images else "No NIfTI, FreeSurfer, or MRtrix volumes in this folder."
        return str(folder), folders, None, images, None, status, str(folder)

    @app.callback(*(Output(f"synthetic-use-{name}", "disabled") for name in MAP_NAMES),
                  *(Output(f"synthetic-use-{name}", "className") for name in MAP_NAMES),
                  Input("synthetic-browser-files", "value"))
    def mark_suggestion(selected):
        suggested = suggest_map(selected) if selected else None
        return (*(not selected for _ in MAP_NAMES),
                *("primary" if name == suggested else "" for name in MAP_NAMES))

    @app.callback(*(Output(f"synthetic-{name}", "value", allow_duplicate=True) for name in MAP_NAMES),
                  Output("synthetic-folder-status", "children", allow_duplicate=True),
                  *(Input(f"synthetic-use-{name}", "n_clicks") for name in MAP_NAMES),
                  State("synthetic-browser-files", "value"), prevent_initial_call=True)
    def use_file(*args):
        selected = args[-1]
        target = str(ctx.triggered_id or "").removeprefix("synthetic-use-")
        if not selected or target not in MAP_NAMES:
            return (no_update,) * (len(MAP_NAMES) + 1)
        values = tuple(selected if name == target else no_update for name in MAP_NAMES)
        return (*values, f"{Path(selected).name} → {_MAP_SHORT[target]} map.")

    for name in PARAMETER_NAMES:
        @app.callback(Output(f"synthetic-{name}-slider", "value"), Output(f"synthetic-{name}", "value"),
                      Input(f"synthetic-{name}-slider", "value"), Input(f"synthetic-{name}", "value"),
                      prevent_initial_call=True)
        def sync(slider, typed, _name=name):
            # Slider and number box show one value; typing may go past the slider's range.
            low, high, _step = _PARAMETER_RANGES[_name]
            if ctx.triggered_id == f"synthetic-{_name}-slider":
                if typed is not None and typed != slider and min(max(typed, low), high) == slider:
                    return no_update, no_update  # keep a typed value beyond the slider's range
                return no_update, slider
            if typed is None:
                return no_update, no_update
            return min(max(typed, low), high), no_update

    @app.callback(*(Output(f"synthetic-{name}-field", "hidden") for name in PARAMETER_NAMES),
                  Output("synthetic-sequence-help", "children"),
                  Input("synthetic-sequence", "value"))
    def show_parameters(sequence):
        used = SEQUENCES[sequence].parameters if sequence in SEQUENCES else ()
        return (*(name not in used for name in PARAMETER_NAMES), _PARAMETER_HELP.get(sequence, ""))

    @app.callback(*(Output(f"synthetic-{name}", "value", allow_duplicate=True) for name in PARAMETER_NAMES),
                  Input("synthetic-sequence", "value"), prevent_initial_call=True)
    def typical_parameters(sequence):
        # Choosing a sequence fills in typical 3 T settings; change them afterwards.
        defaults = SEQUENCES[sequence].defaults if sequence in SEQUENCES else {}
        return tuple(defaults.get(name, no_update) for name in PARAMETER_NAMES)

    @app.callback(Output("synthetic-layout-field", "hidden"), Output("synthetic-plane-field", "hidden"),
                  Input("synthetic-view-mode", "value"))
    def show_layout(view):
        return view != "ortho", view == "ortho"

    # Crosshair drag or wheel on the preview -> slice sliders (voxel -> 0–1 position).
    app.clientside_callback(
        """function(nav) {
            if (!nav?.voxel || !nav?.shape) return Array(3).fill(window.dash_clientside.no_update);
            return nav.voxel.map((v, i) => nav.shape[i] > 1 ? v / (nav.shape[i] - 1) : 0.5);
        }""",
        *(Output(f"synthetic-position-{axis}", "value") for axis in (0, 1, 2)),
        Input("synthetic-nav", "data"), prevent_initial_call=True)

    @app.callback(Output("synthetic-preview", "figure"), Output("synthetic-message", "children"),
                  Input("synthetic-sequence", "value"), Input("synthetic-units", "value"),
                  *map_inputs, *parameter_inputs,
                  Input("synthetic-view-mode", "value"), Input("synthetic-plane", "value"),
                  Input("synthetic-layout", "value"), Input("synthetic-display", "value"),
                  *(Input(f"synthetic-position-{axis}", "value") for axis in (0, 1, 2)))
    def preview(sequence, units, *values):
        maps, parameters = request(values)
        view, plane, layout, display = values[-7:-3]
        if view != "ortho":
            view = str(plane if plane is not None else 2)
        positions = tuple(0.5 if value is None else value for value in values[-3:])
        if not any(maps.values()):
            return _empty_figure("Choose the maps to start."), "Choose the maps to start."
        planes = (0, 1, 2) if view == "ortho" else (int(view),)
        try:
            preview_data = preview_slices(sequence, maps, parameters, units=units or "auto",
                                          positions=positions, planes=planes)
        except (OSError, ValueError, TypeError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return (_figure(preview_data, view, layout, display, SEQUENCES[sequence].label),
                " ".join(preview_data.notes))

    @app.callback(Output("synthetic-message", "children", allow_duplicate=True),
                  Output("viewer-files", "data", allow_duplicate=True),
                  Output("workspace-view", "value", allow_duplicate=True),
                  Input("synthetic-generate", "n_clicks"), State("synthetic-sequence", "value"),
                  State("synthetic-units", "value"),
                  *map_states, *parameter_states, State("viewer-files", "data"),
                  prevent_initial_call=True)
    def open_in_viewer(_click, sequence, units, *values):
        maps, parameters = request(values)
        previous = values[-1]
        try:
            image = synthesize(sequence, maps, parameters, units=units or "auto")
            target = session_dir / output_name(sequence, parameters)
            with staged_output(target) as staged:
                nib.save(image, staged)
        except (OSError, ValueError, TypeError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc), no_update, no_update
        path = str(target.resolve())
        paths = list(dict.fromkeys([path, *((previous or {}).get("paths", []))]))
        return (f"Opened {target.name} in the Viewer.",
                {"paths": paths, "opened": [path], "target": "base"}, "viewer")

    @app.callback(Output("synthetic-save-message", "children"), Input("synthetic-save", "n_clicks"),
                  State("synthetic-save-path", "value"), State("synthetic-overwrite", "value"),
                  State("synthetic-sequence", "value"), State("synthetic-units", "value"),
                  *map_states, *parameter_states, prevent_initial_call=True)
    def save(_click, target, overwrite, sequence, units, *values):
        if not target or not str(target).endswith((".nii", ".nii.gz")):
            return "Enter a file name ending in .nii or .nii.gz."
        target = Path(target).expanduser()
        if not target.parent.is_dir():
            return f"The folder {target.parent} does not exist."
        if target.exists() and "overwrite" not in (overwrite or []):
            return f"{target.name} exists. Tick Overwrite to replace it."
        maps, parameters = request(values)
        try:
            image = synthesize(sequence, maps, parameters, units=units or "auto")
            with staged_output(target) as staged:
                nib.save(image, staged)
        except (OSError, ValueError, TypeError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc)
        return f"Saved {target.resolve()}."
