"""Workbench "Synthetic MRI" tab: images from T1/T2/M0/ADC maps, shown in the viewer."""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

import nibabel as nib

from ..core.utils import staged_output
from .synthetic_mri import DEFAULT_PARAMETERS, MAP_NAMES, PARAMETER_NAMES, SEQUENCES, output_name, synthesize

_MAP_SHORT = {"t1": "T1", "t2": "T2", "m0": "M0", "adc": "ADC"}
# Filename hints for suggesting which map a file is (checked in this order).
_MAP_HINTS = (
    ("adc", ("adc", "_md", "-md", "md.", "meandiff")),
    ("m0", ("m0", "pd", "protondensity", "s0")),
    ("t2", ("t2",)),
    ("t1", ("t1",)),
)
_MAP_LABELS = {"t1": "T1 map", "t2": "T2 map", "m0": "M0 (proton density) map — optional", "adc": "ADC / MD map"}
_PARAMETER_LABELS = {"tr": "TR", "te": "TE", "ti": "TI", "fa": "Flip angle (deg)", "bval": "b-value (s/mm²)"}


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
    ], id="synthetic-browser", open=True)


def synthetic_layout(maps=None):
    from dash import dcc, html

    maps = maps or {}
    first = next((Path(path) for path in maps.values() if path), None)
    start = first.parent if first else Path.home()
    return [
        html.Aside([
            html.H2("Synthetic MRI"),
            html.P("Compute an image from quantitative maps. Times use the maps' unit (normally ms).",
                   className="note"),
            _browse_layout(start),
            *[item for name in MAP_NAMES for item in (
                html.Label(_MAP_LABELS[name], htmlFor=f"synthetic-{name}"),
                dcc.Input(id=f"synthetic-{name}", value=str(maps[name]) if maps.get(name) else None,
                          placeholder=f"/path/to/{name}.nii.gz", debounce=True),
            )],
            html.Label("Sequence", htmlFor="synthetic-sequence"),
            dcc.Dropdown({key: spec.label for key, spec in SEQUENCES.items()}, "se",
                         id="synthetic-sequence", clearable=False),
            html.Div(className="pair", children=[
                html.Div([html.Label(_PARAMETER_LABELS[name], htmlFor=f"synthetic-{name}"),
                          dcc.Input(id=f"synthetic-{name}", type="number", value=DEFAULT_PARAMETERS[name])],
                         id=f"synthetic-{name}-field")
                for name in PARAMETER_NAMES
            ]),
            html.Button("Generate and view", id="synthetic-generate", className="primary"),
            html.Div(id="synthetic-message", role="status", className="note"),
            dcc.Store(id="synthetic-last"),
            html.H3("Save"),
            html.Label("Save as", htmlFor="synthetic-save-path"),
            dcc.Input(id="synthetic-save-path", placeholder="/path/to/synthetic.nii.gz", debounce=True),
            dcc.Checklist({"overwrite": "Overwrite"}, [], id="synthetic-overwrite", inline=True, className="choices"),
            html.Button("Save image", id="synthetic-save"),
            html.Div(id="synthetic-save-message", role="status", className="note"),
        ]),
    ]


def register_synthetic(app):
    from dash import Input, Output, State, ctx, no_update

    from .workbench_viewer import list_volume_folder

    session_dir = Path(mkdtemp(prefix="qneuro-synthetic-"))
    parameter_states = [State(f"synthetic-{name}", "value") for name in PARAMETER_NAMES]
    map_states = [State(f"synthetic-{name}", "value") for name in MAP_NAMES]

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

    @app.callback(*(Output(f"synthetic-{name}-field", "hidden") for name in PARAMETER_NAMES),
                  Input("synthetic-sequence", "value"))
    def show_parameters(sequence):
        used = SEQUENCES[sequence].parameters if sequence in SEQUENCES else ()
        return tuple(name not in used for name in PARAMETER_NAMES)

    @app.callback(Output("synthetic-message", "children"), Output("synthetic-last", "data"),
                  Output("viewer-files", "data", allow_duplicate=True),
                  Output("workspace-view", "value", allow_duplicate=True),
                  Input("synthetic-generate", "n_clicks"), State("synthetic-sequence", "value"),
                  *map_states, *parameter_states, State("viewer-files", "data"),
                  prevent_initial_call=True)
    def generate(_click, sequence, *values):
        maps = dict(zip(MAP_NAMES, values[:len(MAP_NAMES)]))
        parameters = dict(zip(PARAMETER_NAMES, values[len(MAP_NAMES):-1]))
        previous = values[-1]
        try:
            image = synthesize(sequence, maps, parameters)
            target = session_dir / output_name(sequence, parameters)
            with staged_output(target) as staged:
                nib.save(image, staged)
        except (OSError, ValueError, TypeError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc), no_update, no_update, no_update
        path = str(target.resolve())
        paths = list(dict.fromkeys([path, *((previous or {}).get("paths", []))]))
        return (f"Generated {SEQUENCES[sequence].label}; shown in the Viewer.", path,
                {"paths": paths, "opened": [path], "target": "base"}, "viewer")

    @app.callback(Output("synthetic-save-message", "children"), Input("synthetic-save", "n_clicks"),
                  State("synthetic-last", "data"), State("synthetic-save-path", "value"),
                  State("synthetic-overwrite", "value"), prevent_initial_call=True)
    def save(_click, last, target, overwrite):
        if not last or not Path(last).is_file():
            return "Generate an image first."
        if not target:
            return "Enter a file name ending in .nii or .nii.gz."
        target = Path(target).expanduser()
        if not target.name.endswith((".nii", ".nii.gz")):
            return "Enter a file name ending in .nii or .nii.gz."
        if not target.parent.is_dir():
            return f"The folder {target.parent} does not exist."
        if target.exists() and "overwrite" not in (overwrite or []):
            return f"{target.name} exists. Tick Overwrite to replace it."
        try:
            with staged_output(target) as staged:
                nib.save(nib.load(last), staged)
        except (OSError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc)
        return f"Saved {target.resolve()}."
