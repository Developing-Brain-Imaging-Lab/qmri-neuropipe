"""Inspect infQC scores and record acquisition-specific volume decisions."""

from dataclasses import replace
import json
from pathlib import Path
from time import monotonic_ns

import nibabel as nib
import numpy as np

from .dmri.qc_review import VolumeScore, file_signature, load_review, read_infqc
from .viewer_panels import PLANES, Sheet, make_sheet, plotly_sheet


def preview_flags(volumes, threshold):
    """Match the pipeline's strict greater-than comparison and b=0 cutoff."""
    if threshold is None or not 0 <= threshold <= 1:
        raise ValueError("Choose a threshold from 0 to 1.")
    flagged = [volume.index for volume in volumes if volume.score > threshold]
    b0_retained = sum(volume.b_value < 50 and volume.score <= threshold for volume in volumes)
    return flagged, b0_retained


def acquired_volume(report, selected, volumes, index):
    """Resolve the scored acquisition from its infQC manifest, even after exclusions."""
    report = Path(report).resolve()
    try:
        metadata = json.loads(report.with_suffix(".json").read_text())
        recorded_report = metadata["report"]
        recorded_image = metadata["inputs"]["inputs"]["img"]
        source_name = Path(recorded_image[0]).name
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise ValueError("The infQC provenance JSON is required to identify the original acquisition.") from exc
    report_stat = report.stat()
    if list(recorded_report[1:]) != [report_stat.st_size, report_stat.st_mtime_ns]:
        raise ValueError("The selected report differs from the report recorded in the infQC provenance.")
    source = Path(selected or recorded_image[0]).expanduser().resolve()
    try:
        stat = source.stat()
    except OSError as exc:
        raise ValueError("Enter the local path to the original scored DWI.") from exc
    if source.name != source_name or list(recorded_image[1:]) != [stat.st_size, stat.st_mtime_ns]:
        raise ValueError("The selected image does not match the acquired DWI in the infQC provenance.")
    shape = nib.load(source).shape
    if len(shape) != 4 or [row[0] for row in volumes] != list(range(shape[3])) or not 0 <= index < shape[3]:
        raise ValueError("The acquisition dimensions do not match the original volume indices.")
    removed = None
    if "excluded_indices" in metadata["inputs"]:
        removed = metadata["inputs"]["excluded_indices"]
    elif (metadata.get("filtered") or {}).get("img"):
        threshold = metadata["inputs"].get("threshold")
        if isinstance(threshold, (int, float)) and 0 <= threshold <= 1:
            removed = [row[0] for row in volumes if row[2] > threshold]
    return {"path": str(source), "index": index, "removed": removed,
            "filtered": (metadata.get("filtered") or {}).get("img")}


def comparison_sheet(target, plane, position, load_volume):
    """Show the same original volume and slice on the pre- and post-infQC grids."""
    index, removed, filtered = target["index"], target["removed"], target["filtered"]
    if removed is not None and index in removed:
        raise ValueError(f"Original volume {index} was excluded from the post-infQC image.")
    if not filtered or removed is None:
        raise ValueError("This report has no filtered DWI to compare.")
    path = Path(filtered[0])
    if not path.is_file() or file_signature(path) != filtered:
        raise ValueError("The filtered DWI recorded by infQC is missing or has changed.")
    expected_volumes = nib.load(target["path"]).shape[3] - len(removed)
    filtered_image = nib.load(path)
    if len(filtered_image.shape) != 4 or filtered_image.shape[3] != expected_volumes:
        raise ValueError("The filtered DWI volume count differs from the recorded exclusions.")
    post_index = index - sum(value < index for value in removed)
    before, before_affine = load_volume(target["path"], index)
    after, after_affine = load_volume(path, post_index)
    if before.shape != after.shape or not np.allclose(before_affine, after_affine, rtol=0, atol=1e-4):
        raise ValueError("The original and post-infQC images have different voxel grids.")
    positions = (position,) * 3
    left, _ = make_sheet(before, before_affine, [], positions, "single", plane, 1)
    right, _ = make_sheet(after, after_affine, [], positions, "single", plane, 1)
    return Sheet([
        replace(left.panels[0], title=f"Acquired volume {index} · {left.panels[0].title}"),
        replace(right.panels[0], title=f"Post-infQC volume {post_index} · {right.panels[0].title}"),
    ], [], 1, 2, left.limits)


def qc_layout():
    from dash import dcc, html

    return [
        html.Aside([
            html.H2("Diffusion QC"),
            html.Label("infQC reports for the selected session", htmlFor="qc-report"),
            dcc.Dropdown(id="qc-report", placeholder="Choose an infQC report"),
            html.Label("Or open an infQC TSV", htmlFor="qc-path"),
            dcc.Input(id="qc-path", placeholder="/path/to/report_infqc.tsv", debounce=True),
            html.Button("Load scores", id="qc-load", className="primary"),
            dcc.Store(id="qc-scores"),
            html.Div(id="qc-load-info", role="status", className="note"),
            html.Label("Original DWI path if moved or container-mounted", htmlFor="qc-source-image"),
            dcc.Input(id="qc-source-image", placeholder="Use the DWI recorded in the report", debounce=True),
            dcc.Store(id="qc-volume-target"),
            html.Label("Preview threshold", htmlFor="qc-threshold"),
            dcc.Slider(0, 1, .01, value=.5, marks={0: "0", .5: "0.5", 1: "1"}, id="qc-threshold",
                       tooltip={"placement": "bottom"}),
        ]),
        html.Section([
            html.H2("Volume scores"),
            html.P("Click a point to see its original acquired volume in the Viewer. The threshold only changes the preview."),
            dcc.Graph(id="qc-plot", config={"displaylogo": False}),
            html.Div(id="qc-summary", role="status", className="note"),
            html.Div(id="qc-jump-info", role="status", className="note"),
            html.H3("Flagged original volume indices"),
            html.Pre(id="qc-indices"),
            html.H3("Manual decisions"),
            html.P("Use the original volume index. Unreviewed volumes follow the original diffusion settings."),
            html.Label("Original volume", htmlFor="qc-review-index"),
            dcc.Dropdown(id="qc-review-index", placeholder="Choose a volume"),
            html.Label("Decision", htmlFor="qc-review-action"),
            dcc.RadioItems({"keep": "Keep", "exclude": "Exclude"}, "keep", id="qc-review-action", inline=True),
            html.Label("Reason", htmlFor="qc-review-reason"),
            dcc.Input(id="qc-review-reason", placeholder="Reason for keeping or excluding this volume"),
            html.Button("Record decision", id="qc-record"),
            html.Button("Clear decision", id="qc-clear"),
            dcc.Store(id="qc-decisions"),
            html.Ul(id="qc-decision-list"),
            html.Div(id="qc-decision-message", role="status", className="note"),
            html.Label("Saved decisions", htmlFor="qc-saved-review"),
            dcc.Dropdown(id="qc-saved-review", placeholder="Choose a saved review"),
            html.Button("Load saved decisions", id="qc-open-review"),
            html.Label("Reviewer", htmlFor="qc-reviewer"),
            dcc.Input(id="qc-reviewer", placeholder="Your name (saved with the decisions)",
                      persistence=True, persistence_type="session"),
            html.Button("Save decisions", id="qc-save-review"),
            html.Button("Dry run with decisions", id="qc-dry-run"),
            html.Button("Run diffusion with decisions", id="qc-run", className="primary"),
            dcc.Store(id="qc-review-job"),
            html.Div(id="qc-review-message", role="status", className="note"),
            html.H3("Acquired and post-infQC comparison"),
            html.P("Select an original volume above to compare the same slice and intensity scale."),
            dcc.RadioItems(dict(enumerate(PLANES)), 2, id="qc-compare-plane", inline=True),
            html.Label("Slice position", htmlFor="qc-compare-slice"),
            dcc.Slider(0, 100, 1, value=50, id="qc-compare-slice", marks=None),
            html.Div(id="qc-comparison"),
        ]),
    ]


def register_qc(app, parse_selection, load_volume):
    from dash import Input, Output, State, ctx, dcc, html, no_update
    from plotly import graph_objects as go

    @app.callback(Output("qc-report", "options"), Input("selection", "value"),
                  Input("output", "value"), Input("status", "children"))
    def reports(selection, output, _status):
        if not selection or not output:
            return []
        try:
            subject, session = parse_selection(selection)
            root = Path(output).expanduser().resolve()
            roots = [root]
            if root.parent.is_dir():
                roots.extend(sorted(path for path in root.parent.iterdir()
                                    if path.is_dir() and path.name.startswith(f"{root.name}-qcreview-")))
            options = []
            for derivatives in roots:
                directory = derivatives / f"sub-{subject}"
                if session:
                    directory /= f"ses-{session}"
                options.extend(
                    {"label": f"{derivatives.name} · {path.relative_to(directory)}", "value": str(path)}
                    for path in sorted(directory.rglob("*_infqc.tsv")) if path.is_file()
                )
            return options
        except (OSError, ValueError):
            return []

    @app.callback(Output("qc-scores", "data"), Output("qc-threshold", "value"),
                  Output("qc-load-info", "children"), Input("qc-load", "n_clicks"),
                  State("qc-path", "value"), State("qc-report", "value"), prevent_initial_call=True)
    def load_scores(_, manual, selected):
        path = manual or selected
        if not path:
            return None, no_update, "Choose a report or enter its path."
        try:
            signature = file_signature(Path(path).expanduser())
            rows, threshold = read_infqc(path)
        except (OSError, ValueError) as exc:
            return None, no_update, str(exc)
        data = {"rows": [[row.index, row.b_value, row.score] for row in rows],
                "threshold": threshold, "path": signature[0], "signature": signature}
        return data, threshold, Path(path).name

    @app.callback(Output("qc-review-index", "options"), Output("qc-review-index", "value"),
                  Input("qc-scores", "data"))
    def decision_options(data):
        if not data:
            return [], None
        return [{"label": f"{index} · b={bval:g} · score {score:.3f}", "value": index}
                for index, bval, score in data["rows"]], None

    @app.callback(Output("qc-saved-review", "options"), Output("qc-saved-review", "value"),
                  Input("qc-scores", "data"), Input("qc-review-message", "children"),
                  State("qc-saved-review", "value"))
    def saved_reviews(data, _message, selected):
        if not data:
            return [], None
        report = Path(data["path"])
        try:
            paths = sorted(report.parent.glob(f"{report.stem}-*_decisions.json"),
                           key=lambda path: path.stat().st_mtime_ns, reverse=True)
        except OSError:
            return [], None
        options = [{"label": path.name, "value": str(path)} for path in paths]
        return options, selected if any(option["value"] == selected for option in options) else None

    @app.callback(Output("qc-decisions", "data"), Output("qc-decision-list", "children"),
                  Output("qc-decision-message", "children"),
                  Input("qc-scores", "data"), Input("qc-record", "n_clicks"), Input("qc-clear", "n_clicks"),
                  Input("qc-open-review", "n_clicks"), State("qc-review-index", "value"),
                  State("qc-review-action", "value"), State("qc-review-reason", "value"),
                  State("qc-decisions", "data"), State("qc-saved-review", "value"))
    def update_decisions(data, _record, _clear, _open, index, action, reason, draft, selected):
        trigger = ctx.triggered_id
        if not data or trigger in (None, "qc-scores"):
            return None, [], ""
        if trigger == "qc-open-review":
            if not selected:
                return no_update, no_update, "Choose a saved review."
            try:
                review = load_review(selected)
                if review["report"] != data["signature"]:
                    raise ValueError("The saved review belongs to a different report.")
            except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
                return no_update, no_update, str(exc)
            entries = review["decisions"]
        else:
            if index not in {row[0] for row in data["rows"]}:
                return no_update, no_update, "Choose an original volume."
            if trigger == "qc-record" and (action not in ("keep", "exclude") or not (reason or "").strip()):
                return no_update, no_update, "Choose Keep or Exclude and enter a reason."
            decisions = {entry["index"]: entry for entry in (draft or {}).get("decisions", [])
                         if draft["signature"] == data["signature"]}
            if trigger == "qc-clear":
                decisions.pop(index, None)
            else:
                decisions[index] = {"index": index, "action": action, "reason": reason.strip()}
            entries = [decisions[key] for key in sorted(decisions)]
        return {"signature": data["signature"], "decisions": entries}, [
            html.Li(f"Volume {entry['index']} · {entry['action'].capitalize()} · {entry['reason']}")
            for entry in entries
        ], ""

    @app.callback(Output("qc-comparison", "children"), Input("qc-scores", "data"),
                  Input("qc-source-image", "value"), Input("qc-review-index", "value"),
                  Input("qc-compare-plane", "value"), Input("qc-compare-slice", "value"))
    def show_comparison(data, source, index, plane, position):
        if not data or index is None:
            return ""
        try:
            target = acquired_volume(data["path"], source, data["rows"], index)
            sheet = comparison_sheet(target, plane, position, load_volume)
        except (OSError, ValueError, KeyError, TypeError, IndexError, nib.filebasedimages.ImageFileError) as exc:
            return html.P(str(exc), role="status", className="note")
        figure = plotly_sheet(sheet, opacity=1, colorbars=["base"], crosshairs=False)
        return dcc.Graph(figure=figure, config={"displaylogo": False})

    @app.callback(Output("qc-volume-target", "data"), Output("qc-jump-info", "children"),
                  Input("qc-plot", "clickData"), State("qc-scores", "data"),
                  State("qc-source-image", "value"), prevent_initial_call=True)
    def open_volume(click, data, source):
        if not click or not data:
            return no_update, ""
        try:
            index = int(click["points"][0]["x"])
            target = acquired_volume(data["path"], source, data["rows"], index)
        except (OSError, ValueError, KeyError, TypeError, IndexError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return {**target, "event": monotonic_ns()}, ""

    @app.callback(Output("qc-plot", "figure"), Output("qc-summary", "children"), Output("qc-indices", "children"),
                  Input("qc-scores", "data"), Input("qc-threshold", "value"))
    def plot_scores(data, threshold):
        figure = go.Figure()
        figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#10141b",
                             xaxis_title="Original volume index", yaxis_title="Artifact score",
                             yaxis_range=[-.02, 1.02], height=370)
        if not data:
            return figure, "Load an infQC report to preview volume flags.", ""
        volumes = [VolumeScore(*row) for row in data["rows"]]
        try:
            flagged, b0_retained = preview_flags(volumes, threshold)
        except ValueError as exc:
            return figure, str(exc), ""
        flagged_set = set(flagged)
        figure.add_scatter(
            x=[row.index for row in volumes], y=[row.score for row in volumes], mode="markers",
            marker={"color": ["#ff9e88" if row.index in flagged_set else "#82dfd0" for row in volumes]},
            customdata=[row.b_value for row in volumes],
            hovertemplate="Volume %{x} · score %{y:.3f}<br>b-value %{customdata:g}<extra></extra>",
        )
        figure.add_hline(y=threshold, line_dash="dash", line_color="#ffd58b")
        summary = (f"{len(flagged)} of {len(volumes)} flagged · {b0_retained} b=0 volumes retained"
                   f" · Report threshold {data['threshold']:g} · Preview {threshold:g}")
        if not b0_retained:
            summary += " · No b=0 volumes would remain."
        return figure, summary, ", ".join(map(str, flagged)) if flagged else "None"
