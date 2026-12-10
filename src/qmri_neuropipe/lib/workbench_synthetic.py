"""Workbench "Synthetic MRI" tab: images from T1/T2/M0/ADC maps, shown in the viewer."""

from __future__ import annotations

from pathlib import Path
from tempfile import mkdtemp

import nibabel as nib

from ..core.utils import staged_output
from .synthetic_mri import DEFAULT_PARAMETERS, MAP_NAMES, PARAMETER_NAMES, SEQUENCES, output_name, synthesize

_MAP_LABELS = {"t1": "T1 map", "t2": "T2 map", "m0": "M0 (proton density) map — optional", "adc": "ADC / MD map"}
_PARAMETER_LABELS = {"tr": "TR", "te": "TE", "ti": "TI", "fa": "Flip angle (deg)", "bval": "b-value (s/mm²)"}


def synthetic_layout(maps=None):
    from dash import dcc, html

    maps = maps or {}
    return [
        html.Aside([
            html.H2("Synthetic MRI"),
            html.P("Compute an image from quantitative maps. Times use the maps' unit (normally ms).",
                   className="note"),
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
    from dash import Input, Output, State, no_update

    session_dir = Path(mkdtemp(prefix="qneuro-synthetic-"))
    parameter_states = [State(f"synthetic-{name}", "value") for name in PARAMETER_NAMES]
    map_states = [State(f"synthetic-{name}", "value") for name in MAP_NAMES]

    @app.callback(Output("synthetic-view", "style"), Input("workspace-view", "value"))
    def show_page(view):
        return {} if view == "synthetic" else {"display": "none"}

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
