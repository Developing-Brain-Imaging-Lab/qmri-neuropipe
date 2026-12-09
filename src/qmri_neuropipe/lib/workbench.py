"""Local browser interface for running NeuroPipe and reviewing NIfTI derivatives."""

from functools import lru_cache
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryFile
from time import monotonic_ns
from urllib.parse import urlsplit
from threading import Lock, Thread

import nibabel as nib
import numpy as np

from qmri_neuropipe.io.bids import get_entities_from_path, select_participants_sessions
from .roi_figures import (
    STATISTICS, build_roi_chart, find_roi_tables, plotly_roi, read_roi_tables, series_options,
)
from .viewer_panels import (
    COLORMAPS, PLANES, Overlay, export_sheet, intensity_limits, make_sheet, overlay_name, plotly_sheet,
)
from .workbench_analysis import analysis_layout, register_analysis
from .workbench_config import builder_layout, register_builder
from .workbench_group import group_layout, register_group
from .workbench_study import register_study, study_layout
from .workbench_print import print_layout, register_print_view
from .workbench_qc import qc_layout, register_qc
from .dmri.qc_review import save_review
from .workbench_tractometry import register_tractometry, tractometry_layout


_PIPELINES = {"dmri": "Diffusion", "anat": "Anatomical", "relaxometry": "Relaxometry"}


def _selection(value):
    if not value:
        raise ValueError("Select a participant and session.")
    subject, _, session = value.partition("/")
    if not subject.isascii() or not subject.isalnum() or (
        session and (not session.isascii() or not session.isalnum())
    ):
        raise ValueError("Participant and session labels must be alphanumeric.")
    return subject, session or None


def _command(bids, config, output, work, models, selection, pipeline, execution, image):
    subject, session = _selection(selection)
    if not bids or not Path(bids).expanduser().is_dir():
        raise ValueError("Enter an existing BIDS directory.")
    participant_dir = Path(bids).expanduser() / f"sub-{subject}"
    if session:
        participant_dir /= f"ses-{session}"
    if not participant_dir.is_dir():
        raise ValueError("The selected participant/session is absent from the BIDS directory.")
    if not config or not Path(config).expanduser().is_file():
        raise ValueError("Enter an existing NeuroPipe configuration file.")
    if not output:
        raise ValueError("Enter a derivatives output directory.")
    if pipeline not in _PIPELINES and pipeline != "config":
        raise ValueError("Select a pipeline.")
    if execution == "container":
        if not image or not image.strip():
            raise ValueError("Enter a container image path or URI.")
        image = image.strip()
        if "://" not in image:
            image = str(Path(image).expanduser().resolve())
            if not Path(image).is_file():
                raise ValueError("The container image file does not exist.")
        command = [sys.executable, "-m", "qmri_neuropipe.container_runner", "--container-image", image]
    else:
        command = [sys.executable, "-m", "qmri_neuropipe.qneuro", "run"]
    for flag, value in (
        ("--config", config), ("--bids-dir", bids), ("--output-dir", output),
        ("--work-dir", work), ("--models-dir", models),
    ):
        if value:
            command.extend([flag, str(Path(value).expanduser().resolve())])
    if pipeline != "config":
        command.extend(["--pipeline", pipeline])
    command.extend(["--participant-label", subject])
    if session:
        command.extend(["--session-label", session])
    return command


class _RunMonitor:
    """Manage one local process and retain its output independently of UI polling."""

    def __init__(self):
        self.lock = Lock()
        self.process = None
        self.log = None
        self.dry_run = False

    def start(self, command, *, dry_run=False):
        with self.lock:
            if self.process is not None and self.process.poll() is None:
                raise ValueError("A NeuroPipe command is already running.")
            log = TemporaryFile()
            try:
                args = command + (["--dry-run"] if dry_run else [])
                log.write(f"{shlex.join(args)}\n\n".encode())
                process = subprocess.Popen(
                    args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                )
            except BaseException:
                log.close()
                raise
            if self.log is not None:
                self.log.close()
            self.process, self.log, self.dry_run = process, log, dry_run
            Thread(target=self._capture, args=(process, log), daemon=True).start()

    def _capture(self, process, log):
        with process.stdout as stream:
            while chunk := stream.read1(65536):
                with self.lock:
                    if log.closed:
                        return
                    log.seek(0, 2)
                    log.write(chunk)

    def snapshot(self):
        with self.lock:
            if self.process is None:
                return "Ready", ""
            code = self.process.poll()
            mode = "Dry run" if self.dry_run else "Run"
            status = f"{mode} running" if code is None else f"{mode} exited with code {code}"
            size = self.log.seek(0, 2)
            self.log.seek(max(0, size - 64_000))
            return status, self.log.read().decode("utf-8", errors="replace")


def _study_images(selection, *roots):
    subject, session = _selection(selection)
    images = {}
    for field, root in roots:
        if not root:
            continue
        directory = Path(root).expanduser().resolve() / f"sub-{subject}"
        if session:
            directory /= f"ses-{session}"
        for path in sorted(directory.rglob("*.nii*")):
            if not path.is_file() or not path.name.endswith((".nii", ".nii.gz")):
                continue
            relative = path.relative_to(directory)
            if any(part.startswith(".") for part in relative.parts):
                continue
            images.setdefault(str(path), f"{field} · {relative}")
    return [{"label": label, "value": path} for path, label in images.items()]


@lru_cache(maxsize=2)
def _volume(path, volume, version):
    image = nib.load(path)
    if len(image.shape) not in (3, 4):
        raise ValueError("The viewer supports 3D and 4D NIfTI images.")
    index = min(max(int(volume or 0), 0), image.shape[3] - 1) if len(image.shape) == 4 else 0
    data = image.dataobj[..., index] if len(image.shape) == 4 else np.asanyarray(image.dataobj)
    canonical = nib.as_closest_canonical(nib.Nifti1Image(data, image.affine, dtype=data.dtype))
    return np.asanyarray(canonical.dataobj), canonical.affine


def _load_volume(path, volume):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _volume(str(resolved), volume, (stat.st_mtime_ns, stat.st_size))


def _overlay_issue(base_path, overlay_path, base, overlay, base_affine, overlay_affine):
    base_space = get_entities_from_path(base_path).get("space")
    overlay_space = get_entities_from_path(overlay_path).get("space")
    if base_space != overlay_space:
        return "Image space labels differ. Select an overlay in the same space."
    if base.shape != overlay.shape or not np.allclose(base_affine, overlay_affine, atol=1e-4, rtol=0):
        return "Image grids differ. Register or resample the overlay before displaying it."
    return ""


def _review(base_path, overlay_paths, volume, positions, mode, plane, count, colormap, lower, upper, label,
            coverage=(15, 85)):
    base, affine = _load_volume(base_path, volume)
    warnings, layers = [], []
    sources = [overlay_paths] if isinstance(overlay_paths, str) else overlay_paths or []
    if len(sources) > 3:
        warnings.append("Displaying the first three overlays.")
    for index, path in enumerate(sources[:3]):
        try:
            if len(nib.load(path).shape) != 3:
                raise ValueError("Select a 3D overlay.")
            data, overlay_affine = _load_volume(path, 0)
            issue = _overlay_issue(base_path, path, base, data, affine, overlay_affine)
            if issue:
                raise ValueError(issue)
            options = dict(lower=lower, upper=upper) if index == 0 else {}
            layer_range = intensity_limits(data, exclude_zero=True, **options)
            palette = (colormap or "Viridis", "Magma", "Cividis")[index]
            layers.append(Overlay(data, (label or overlay_name(path)) if index == 0 else overlay_name(path),
                                  palette, layer_range))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            warnings.append(f"{Path(path).name}: {exc}")
    sheet, indices = make_sheet(base, affine, layers, positions, mode, plane, count, coverage)
    world = nib.affines.apply_affine(affine, indices)
    space = get_entities_from_path(base_path).get("space") or "Unspecified"
    location = "RAS coordinates: " + ", ".join(f"{value:.1f}" for value in world)
    info = [f"Space: {space}", location]
    if np.any(nib.affines.obliquity(affine) > 1e-3):
        info.append("Oblique acquisition shown in voxel planes")
    return sheet, " · ".join([*info, *warnings]), warnings


def create_workbench(images=None, print_meshes=()):
    from dash import Dash, Input, Output, State, ctx, dcc, html, no_update
    from flask import abort, request
    from plotly import graph_objects as go

    app = Dash(__name__, title="qMRI Workbench")
    monitor = _RunMonitor()

    @app.server.before_request
    def require_local_browser():
        if urlsplit(f"//{request.host}").hostname not in {"127.0.0.1", "localhost", "::1"}:
            abort(403)
        if request.method == "POST" and request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            abort(403)

    app.index_string = """<!doctype html>
<html lang="en"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:14px system-ui,sans-serif}
main{max-width:1560px;margin:auto;padding:25px 32px}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #293342;padding-bottom:18px;margin-bottom:22px}
header h1{font-size:24px;margin:0;letter-spacing:-.035em}header h1 span{color:#7ee3d1}
h2{margin:0 0 15px;font-size:18px}h3{font-size:13px;margin:0 0 10px;color:#e3edf4}p{line-height:1.4}
label{display:block;color:#a5b6c8;margin:11px 0 5px;font-size:12px;font-weight:600}
.workspace{display:grid;grid-template-columns:minmax(225px,290px) minmax(0,1fr);gap:18px}
section,aside,.panel{background:#151c26;border:1px solid #2a3545;border-radius:11px;padding:17px;min-width:0}
.viewer{min-width:0;background:#10141b;border:1px solid #2a3545;border-radius:10px;overflow:hidden}
input:not([type=radio]):not([type=checkbox]){width:100%;background:#0d131d;color:#eef4f7;border:1px solid #344459;border-radius:6px;padding:8px}
button{margin:10px 8px 0 0;padding:8px 13px;border:1px solid #3e5460;border-radius:6px;background:#1d313a;color:#a6f0e3;font-weight:650;cursor:pointer}
button.primary{background:#87e6d4;color:#09251f;border-color:#87e6d4} button:hover{filter:brightness(1.12)}
button:disabled{opacity:.5;cursor:default;filter:none}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d131d;color:#b9cbd6;padding:12px;border-radius:6px;max-height:240px;overflow:auto}
.yaml-source{width:100%;min-height:410px;background:#0d131d;color:#e6edf3;border:1px solid #344459;
border-radius:7px;padding:12px;font:14px/1.5 ui-monospace,monospace;resize:vertical}
.analysis-columns{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:18px}
.analysis-image{width:100%;height:auto}.analysis-preview{overflow:auto;margin-top:12px}
.analysis-preview td,.analysis-preview th{padding:5px;border-bottom:1px solid #304353;text-align:left}
@media(max-width:950px){.analysis-columns{grid-template-columns:1fr}}
.yaml-diff{max-height:340px}.diff-add{color:#9ee7b8}.diff-remove{color:#ffb3ac}
.sliders,.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.note{color:#a5b6c8;overflow-wrap:anywhere;font-size:12px;padding:8px 12px;min-height:32px}
.controls{display:grid;gap:10px}.choices{display:flex;gap:10px;flex-wrap:wrap}.choices label{margin:4px 0;color:#d8e6ee}
.nav{display:flex;gap:14px}.nav label{margin:0;font-size:14px}.nav input,.choices input{accent-color:#84e1d0;margin-right:4px}
.nav label,.layout-choices label{border:1px solid #304353;padding:7px 10px;border-radius:7px;cursor:pointer}
.nav label:has(input:checked),.layout-choices label:has(input:checked){background:#234441;color:#a1f3e4}
.nav input,.layout-choices input{position:absolute;opacity:0}.nav label:focus-within,.layout-choices label:focus-within{outline:2px solid #84e1d0}
summary{color:#c8dce5;cursor:pointer;margin-top:12px}.divider{height:1px;background:#2a3545;margin:15px 0}
.Select-control,.Select-menu-outer,.dash-dropdown [role=combobox]{background-color:#111924!important;color:#e5edf7!important;border-color:#344459!important}
.Select-value-label,.Select-option,.Select-input input{color:#e5edf7!important}
.Select-option{background-color:#182333!important}
@media(max-width:760px){.workspace{grid-template-columns:1fr}main{padding:12px}
header{align-items:flex-start;flex-wrap:wrap;gap:12px}.nav{flex-wrap:wrap}}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""

    def field(label, key, placeholder):
        return [html.Label(label, htmlFor=key), dcc.Input(id=key, placeholder=placeholder, debounce=True)]

    def slider(label, key, maximum, value):
        return html.Div([html.Label(label, htmlFor=key), dcc.Slider(0, maximum, 1, value=value, id=key, marks=None)])

    standalone = images is not None
    print_paths = tuple(dict.fromkeys(str(Path(path).expanduser().resolve()) for path in print_meshes))
    options = [{"label": Path(path).name, "value": str(Path(path).resolve())} for path in (images or [])]
    app.layout = html.Main([
        html.Header([
            html.H1([html.Span("qNeuro"), " Viewer" if standalone else " Workbench"]),
            html.Div(dcc.RadioItems(
                {"run": "Pipeline", "builder": "YAML Builder", "viewer": "Viewer", "qc": "QC",
                 "tract": "Tractometry", "print": "3D Print", "analysis": "Analysis", "study": "Study", "group": "Group analysis"},
                "viewer" if standalone else "print" if print_paths else "run",
                id="workspace-view", inline=True, className="nav",
            ), style={"display": "none"} if standalone else {}),
        ]),
        html.Div(id="run-view", className="workspace",
                 style={"display": "none"} if standalone or print_paths else {}, children=[
            html.Section([
                html.H2("Run configuration"),
                *field("BIDS directory", "bids", "/path/to/study"),
                html.Button("Find sessions", id="find"),
                html.Label("Participant / session", htmlFor="selection"),
                dcc.Dropdown(id="selection"),
                *field("Configuration file", "config", "/path/to/config.yaml"),
                *field("Derivatives directory", "output", "/path/to/derivatives"),
                html.Label("Pipeline", htmlFor="pipeline"),
                dcc.Dropdown({"config": "From YAML", **_PIPELINES}, "dmri", id="pipeline", clearable=False),
                html.Details([
                    html.Summary("Execution and paths"),
                    html.Label("Execution", htmlFor="execution"),
                    dcc.Dropdown({"local": "Local", "container": "Apptainer / Singularity"}, "local",
                                 id="execution", clearable=False),
                    *field("Work directory", "work", "/path/to/work"),
                    *field("Separate models directory", "models", "/path/to/models"),
                    *field("Container image", "image", "Required for container execution"),
                ]),
                html.Button("Dry run", id="dry-run"),
                html.Button("Run pipeline", id="run", className="primary"),
                html.Div(id="run-message", role="status"),
            ]),
            html.Section([
                html.H2("Execution"),
                html.H3("Command"),
                html.Pre(id="command"),
                html.H3("Job log"),
                html.Strong(id="status"), html.Pre(id="log"),
                dcc.Interval(id="poll", interval=1000, disabled=standalone),
            ]),
        ]),
        html.Div(id="builder-view", className="workspace", style={"display": "none"}, children=builder_layout()),
        html.Div(id="qc-view", className="workspace", style={"display": "none"}, children=qc_layout()),
        html.Div(id="tract-view", className="workspace", style={"display": "none"}, children=tractometry_layout()),
        html.Div(id="print-view", className="workspace", style={} if print_paths and not standalone else {"display": "none"},
                 children=print_layout(print_paths)),
        html.Div(id="group-view", className="workspace", style={"display": "none"}, children=group_layout()),
        html.Div(id="study-view", className="workspace", style={"display": "none"}, children=study_layout()),
        html.Div(id="analysis-view", className="workspace", style={"display": "none"}, children=analysis_layout()),
        html.Div(id="viewer-view", className="workspace", style={} if standalone else {"display": "none"}, children=[
            html.Aside([
                html.H2("Images"),
                html.Label("Base image", htmlFor="base"),
                dcc.Dropdown(id="base", options=options, value=options[0]["value"] if options else None,
                             placeholder="Select a raw scan or derivative"),
                html.Label("Overlays", htmlFor="overlay"),
                dcc.Dropdown(id="overlay", options=options, multi=True, placeholder="Add aligned maps"),
                html.Div(html.Button("Refresh images", id="refresh"), style={"display": "none"} if standalone else {}),
                html.Div(className="divider"),
                html.H3("View"),
                dcc.RadioItems({"single": "Single", "ortho": "Ortho", "lightbox": "Lightbox"},
                               "ortho", inline=True, id="view-mode", className="choices layout-choices"),
                html.Div(className="pair", children=[
                    html.Div([html.Label("Plane", htmlFor="view-plane"),
                              dcc.Dropdown([{"label": name, "value": index} for index, name in enumerate(PLANES)],
                                           2, id="view-plane", clearable=False)]),
                    html.Div([html.Label("Lightbox slices", htmlFor="view-count"),
                              dcc.Dropdown([6, 9, 12, 16], 9, id="view-count", clearable=False)]),
                ]),
                html.Div(id="lightbox-range", children=[
                    html.Label("Lightbox coverage (%)", htmlFor="view-coverage"),
                    dcc.RangeSlider(0, 100, 1, value=[15, 85], id="view-coverage", marks=None, allowCross=False),
                ], style={"display": "none"}),
                html.Div(className="sliders", children=[
                    slider("Sagittal", "slice-x", 100, 50),
                    slider("Coronal", "slice-y", 100, 50),
                    slider("Axial", "slice-z", 100, 50),
                    slider("Volume", "volume", 0, 0),
                ]),
                html.Div(className="divider"),
                html.H3("Overlay display"),
                slider("Opacity (%)", "opacity", 100, 60),
                html.Label("First overlay palette", htmlFor="colormap"),
                dcc.Dropdown(list(COLORMAPS), "Viridis", id="colormap", clearable=False),
                html.Div(className="pair", children=[
                    html.Div([html.Label("Minimum", htmlFor="range-min"), dcc.Input(id="range-min", type="number", placeholder="Auto")]),
                    html.Div([html.Label("Maximum", htmlFor="range-max"), dcc.Input(id="range-max", type="number", placeholder="Auto")]),
                ]),
                *field("First colorbar label", "overlay-label", "Metric and units"),
                dcc.Checklist({"overlay": "Overlay colorbars", "base": "Base scale", "cursor": "Crosshairs"},
                              ["overlay", "cursor"], id="view-toggles", className="choices"),
            ]),
            html.Div([
                html.Div(className="viewer", children=[
                    dcc.Graph(id="slices", config={"displaylogo": False}),
                    html.Div(id="volume-origin", role="status"),
                    html.Div(className="note", id="image-info", role="status"),
                ]),
                html.Section([
                    html.Details([
                        html.Summary("ROI plots and longitudinal trajectories"),
                        *field("ROI file or directory", "roi-location", "Defaults to the Workbench derivatives directories"),
                        html.Button("Load ROI data", id="load-roi"),
                        dcc.Store(id="roi-tables", data=[]),
                        html.Div(className="note", id="roi-load-info", role="status"),
                        html.Label("Measurement", htmlFor="roi-series"),
                        dcc.Dropdown(id="roi-series", placeholder="Select an atlas, region, model, and metric"),
                        html.Div(className="pair", children=[
                            html.Div([html.Label("Plot", htmlFor="roi-mode"),
                                      dcc.Dropdown({"visit": "By session", "longitudinal": "Longitudinal"},
                                                   "visit", id="roi-mode", clearable=False)]),
                            html.Div([html.Label("Statistic", htmlFor="roi-statistic"),
                                      dcc.Dropdown(STATISTICS, "mean", id="roi-statistic", clearable=False)]),
                        ]),
                        html.Div(id="roi-age-settings", style={"display": "none"}, children=[
                            *field("Visit table", "roi-visit-table", "/path/to/visits.tsv"),
                            html.Div("Required columns: participant_id, session_id, age. Select the unit used in the table.",
                                     className="note"),
                            html.Label("Age unit", htmlFor="roi-age-unit"),
                            dcc.Dropdown(["days", "weeks", "months", "years"], "months",
                                         id="roi-age-unit", clearable=False),
                        ]),
                        *field("Measurement unit", "roi-units", "Optional label for values as stored"),
                        dcc.Graph(id="roi-plot", config={"displaylogo": False}, style={"display": "none"}),
                        html.Div(className="note", id="roi-info", role="status"),
                    ]),
                ], style={"marginTop": "14px"}),
                html.Section([
                    html.H2("Export figure"),
                    html.Div(className="pair", children=[
                        html.Div(field("Figure title", "figure-title", "Optional")),
                        html.Div([html.Label("Format and resolution"), html.Div(className="pair", children=[
                            dcc.Dropdown(["png", "svg", "pdf"], "png", id="figure-format", clearable=False),
                            dcc.Dropdown([{"label": f"{dpi} dpi", "value": dpi} for dpi in (300, 600)],
                                         300, id="figure-dpi", clearable=False),
                        ])]),
                    ]),
                    html.Label("Include in export", htmlFor="figure-content"),
                    dcc.RadioItems({"slices": "MRI slices", "roi": "ROI plot", "combined": "Slices and ROI plot"},
                                   "slices", inline=True, id="figure-content", className="choices"),
                    html.Button("Download figure", id="save-figure", className="primary"),
                    html.Div(id="export-message", role="status"), dcc.Download(id="figure-file"),
                ], style={"marginTop": "14px"}),
            ]),
        ]),
    ])

    register_builder(app, _selection)
    register_qc(app, _selection, _load_volume)
    register_tractometry(app, _selection)
    register_print_view(app, _selection, print_paths)
    if not standalone:
        register_analysis(app)
        register_study(app)
        register_group(app)

    @app.callback(Output("run-view", "style"), Output("viewer-view", "style"), Output("builder-view", "style"),
                  Output("qc-view", "style"), Output("tract-view", "style"), Output("print-view", "style"), Output("analysis-view", "style"),
                  Output("study-view", "style"), Output("group-view", "style"),
                  Input("workspace-view", "value"))
    def switch_page(view):
        return tuple({} if view == page else {"display": "none"}
                     for page in ("run", "viewer", "builder", "qc", "tract", "print", "analysis", "study", "group"))

    @app.callback(Output("config", "value"), Output("bids", "value"), Output("output", "value"),
                  Output("work", "value"), Output("models", "value"), Output("pipeline", "value"),
                  Output("workspace-view", "value"), Output("overlay", "value"),
                  Input("yaml-saved-run", "data"), Input("qc-volume-target", "data"),
                  Input("qc-review-job", "data"), Input("tract-analysis", "data"), Input("study-analysis", "data"),
                  Input("group-analysis", "data"), Input("group-viewer", "data"), prevent_initial_call=True)
    def open_workspace(saved, target, review_job, analysis, study, group, group_viewer):
        if ctx.triggered_id == "group-viewer" and group_viewer and not standalone:
            return (*([no_update] * 6), "viewer", [group_viewer["overlay"]])
        if ctx.triggered_id == "group-analysis" and group and not standalone:
            return (*([no_update] * 6), "analysis", no_update)
        if ctx.triggered_id == "study-analysis" and study and not standalone:
            return (*([no_update] * 6), "analysis", no_update)
        if ctx.triggered_id == "tract-analysis" and analysis and not standalone:
            return (*([no_update] * 6), "analysis", no_update)
        if ctx.triggered_id == "qc-review-job" and review_job:
            return (*([no_update] * 6), "run", no_update)
        if ctx.triggered_id == "qc-volume-target" and target:
            return (*([no_update] * 6), "viewer", [])
        if not saved:
            return (no_update,) * 8
        return (saved["path"], saved["bids_dir"], saved["output_dir"], saved["work_dir"], saved["models_dir"],
                "config", "run", no_update)

    @app.callback(Output("lightbox-range", "style"), Input("view-mode", "value"))
    def show_coverage(mode):
        return {} if mode == "lightbox" else {"display": "none"}

    @app.callback(Output("selection", "options"), Output("selection", "value"),
                  Input("find", "n_clicks"), Input("bids", "value"), State("selection", "value"),
                  prevent_initial_call=True)
    def sessions(_, bids, current):
        directory = Path(bids).expanduser() if bids else None
        pairs = select_participants_sessions(directory, None, None) if directory and directory.is_dir() else []
        options = [
            {"label": f"sub-{sub}" + (f" / ses-{ses}" if ses else ""), "value": f"{sub}/{ses or ''}"}
            for sub, ses in pairs
        ]
        values = [option["value"] for option in options]
        return options, current if current in values else next(iter(values), None)

    fields = ("bids", "config", "output", "work", "models", "selection", "pipeline", "execution", "image")

    @app.callback(Output("command", "children"), *(Input(key, "value") for key in fields))
    def preview(*values):
        try:
            return shlex.join(_command(*values))
        except (ValueError, OSError) as exc:
            return str(exc)

    @app.callback(Output("run-message", "children"), Input("run", "n_clicks"),
                  Input("dry-run", "n_clicks"), *(State(key, "value") for key in fields),
                  prevent_initial_call=True)
    def launch(_run, _dry_run, *values):
        try:
            monitor.start(_command(*values), dry_run=ctx.triggered_id == "dry-run")
        except (ValueError, OSError) as exc:
            return str(exc)
        return "Command started."

    @app.callback(Output("qc-review-message", "children"), Output("qc-review-job", "data"),
                  Input("qc-dry-run", "n_clicks"), Input("qc-run", "n_clicks"), Input("qc-save-review", "n_clicks"),
                  State("qc-decisions", "data"), *(State(key, "value") for key in fields),
                  prevent_initial_call=True)
    def launch_review(_dry, _run, _save, draft, bids, config, output, work, models, selection,
                      _pipeline, execution, image):
        if not (draft or {}).get("decisions"):
            return "Record a QC decision first.", no_update
        save_only = ctx.triggered_id == "qc-save-review"
        if not save_only and execution != "local":
            return "Select Local execution in the Pipeline tab to apply QC decisions.", no_update
        try:
            subject, session = _selection(selection)
            signature = draft["signature"]
            path = save_review(signature[0], subject, session, draft["decisions"], expected_report=signature)
            if save_only:
                return f"Decisions saved to {path}.", no_update
            command = _command(bids, config, output, work, models, selection, "dmri", execution, image)
            monitor.start([*command, "--infqc-review", str(path)], dry_run=ctx.triggered_id == "qc-dry-run")
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            return str(exc), no_update
        return f"Decisions saved to {path}. See the Pipeline tab for the job log.", monotonic_ns()

    @app.callback(Output("status", "children"), Output("log", "children"),
                  Input("poll", "n_intervals"), State("status", "children"), State("log", "children"))
    def update_log(_, previous_status, previous_log):
        status, log = monitor.snapshot()
        return no_update if status == previous_status else status, no_update if log == previous_log else log

    @app.callback(Output("run", "disabled"), Output("dry-run", "disabled"),
                  Output("qc-run", "disabled"), Output("qc-dry-run", "disabled"), Input("status", "children"))
    def update_run_controls(status):
        running = status in {"Dry run running", "Run running"}
        return (running,) * 4

    @app.callback(Output("base", "options"), Output("overlay", "options"), Output("base", "value"),
                  Input("refresh", "n_clicks"),
                  Input("selection", "value"), Input("output", "value"), Input("models", "value"),
                  Input("status", "children"), Input("qc-volume-target", "data"), Input("group-viewer", "data"),
                  State("bids", "value"))
    def browse(_refresh, selection, output, models, _status, target, group_viewer, bids):
        if standalone:
            return options, options, no_update
        try:
            images = _study_images(selection, ("Raw", bids), ("Derivatives", output), ("Models", models)) if selection else []
        except (OSError, ValueError):
            images = []
        if target and all(item["value"] != target["path"] for item in images):
            images = [{"label": f"QC source · {Path(target['path']).name}", "value": target["path"]}, *images]
        chosen = target["path"] if target and ctx.triggered_id == "qc-volume-target" else no_update
        if group_viewer:
            paths = [group_viewer["path"], group_viewer["overlay"]]
            existing = {item["value"] for item in images}
            images = [{"label": f"Group · {Path(path).name}", "value": path}
                      for path in paths if path not in existing] + images
            if ctx.triggered_id == "group-viewer":
                chosen = group_viewer["path"]
        return images, images, chosen

    @app.callback(Output("volume", "max"), Output("volume", "value"), Input("base", "value"),
                  Input("qc-volume-target", "data"))
    def volume_range(path, target):
        try:
            shape = nib.load(path).shape if path else ()
            last = max(0, shape[3] - 1) if len(shape) == 4 else 0
            index = target["index"] if target and target["path"] == path else 0
            return last, min(index, last)
        except (OSError, nib.filebasedimages.ImageFileError):
            return 0, 0

    @app.callback(Output("volume-origin", "children"), Input("base", "value"),
                  Input("volume", "value"), Input("qc-volume-target", "data"))
    def identify_qc_volume(path, index, target):
        if not target or path != target["path"] or index is None:
            return ""
        label = f"Original acquired volume {index} (zero-based)"
        removed = target.get("removed")
        if removed is not None:
            if index in removed:
                label += " · Excluded by the recorded infQC run"
            else:
                retained_index = index - sum(volume < index for volume in removed)
                label += f" · Volume {retained_index} immediately after infQC exclusion"
        return html.Div(label, className="note")

    review_fields = (
        "base", "overlay", "volume", "slice-x", "slice-y", "slice-z",
        "view-mode", "view-plane", "view-count", "colormap", "range-min", "range-max",
        "overlay-label", "opacity", "view-toggles", "view-coverage",
    )

    def read_review(base, overlays, volume, x, y, z, mode, plane, count, palette, lower, upper, label, opacity,
                    toggles, coverage):
        sheet, info, warnings = _review(base, overlays, volume, (x, y, z), mode, plane, count,
                                        palette, lower, upper, label, coverage or (15, 85))
        display = dict(opacity=(opacity if opacity is not None else 60) / 100,
                       colorbars=toggles or (), crosshairs="cursor" in (toggles or ()) and mode != "lightbox")
        return sheet, info, warnings, display

    @app.callback(Output("slices", "figure"), Output("image-info", "children"),
                  *(Input(key, "value") for key in review_fields))
    def render(*values):
        empty = go.Figure().update_layout(template="plotly_dark", paper_bgcolor="#10141b", height=500,
                                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        if not values[0]:
            return empty, "Choose an image to inspect."
        try:
            sheet, info, _, display = read_review(*values)
            return plotly_sheet(sheet, **display), info
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return empty, str(exc)

    @app.callback(
        Output("roi-tables", "data"), Output("roi-series", "options"),
        Output("roi-series", "value"), Output("roi-load-info", "children"),
        Input("load-roi", "n_clicks"), State("roi-location", "value"),
        State("output", "value"), State("models", "value"), prevent_initial_call=True,
    )
    def load_roi(_click, location, output, models):
        try:
            paths = find_roi_tables(location, output, models)
            options = series_options(read_roi_tables(paths))
            if not options:
                return [], [], None, "No ROI measurements found. Select a qNeuro ROI table or derivatives directory."
            return paths, options, options[0]["value"] if len(options) == 1 else None, f"Loaded {len(paths)} ROI table(s)."
        except (OSError, ValueError) as exc:
            return [], [], None, str(exc)

    @app.callback(Output("roi-age-settings", "style"), Input("roi-mode", "value"))
    def show_visit_fields(mode):
        return {} if mode == "longitudinal" else {"display": "none"}

    roi_fields = (
        ("roi-tables", "data"), ("roi-series", "value"), ("roi-statistic", "value"),
        ("roi-mode", "value"), ("roi-visit-table", "value"), ("roi-age-unit", "value"), ("roi-units", "value"),
    )

    def read_chart(paths, *options):
        return build_roi_chart(read_roi_tables(paths or []), *options)

    @app.callback(
        Output("roi-plot", "figure"), Output("roi-info", "children"), Output("roi-plot", "style"),
        *(Input(key, prop) for key, prop in roi_fields),
    )
    def render_roi(*values):
        if not values[1]:
            return go.Figure(), "", {"display": "none"}
        try:
            chart = read_chart(*values)
            info = f"{len(chart.data)} visits · {chart.data['participant_id'].nunique()} participants"
            if chart.missing_values:
                info += f" · {chart.missing_values} unavailable measurements omitted"
            return plotly_roi(chart), info, {}
        except (OSError, ValueError) as exc:
            return go.Figure(), str(exc), {"display": "none"}

    @app.callback(Output("figure-file", "data"), Output("export-message", "children"),
                  Input("save-figure", "n_clicks"),
                  *(State(key, "value") for key in review_fields),
                  *(State(key, prop) for key, prop in roi_fields),
                  State("figure-title", "value"), State("figure-format", "value"), State("figure-dpi", "value"),
                  State("figure-content", "value"),
                  prevent_initial_call=True)
    def download(_click, *values):
        review, roi = values[:len(review_fields)], values[len(review_fields):-4]
        title, format, dpi, content = values[-4:]
        try:
            sheet, chart, display = None, None, {}
            if content in {"slices", "combined"}:
                if not review[0]:
                    raise ValueError("Select a base image before exporting slices.")
                sheet, _, warnings, display = read_review(*review)
                if warnings:
                    raise ValueError("Resolve the overlay selections before exporting. " + " ".join(warnings))
            if content in {"roi", "combined"}:
                chart = read_chart(*roi)
            data = export_sheet(sheet, chart=chart, title=title or "", format=format, dpi=dpi, **display)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return dcc.send_bytes(data, f"qneuro-figure.{format}"), ""

    return app
