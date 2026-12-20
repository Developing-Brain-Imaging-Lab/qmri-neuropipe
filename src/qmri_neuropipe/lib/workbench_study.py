"""Create and review a cohort input snapshot in Workbench."""

from pathlib import Path
from time import monotonic_ns

import pandas as pd

from .roi_figures import _read_table
from .study_analysis import (
    AGE_UNITS,
    KEYS,
    KINDS,
    cohort_visits,
    study_manifest,
    study_measurements,
    study_series,
)


def study_layout():
    from dash import dcc, html

    def field(label, key, placeholder, **kwargs):
        return [html.Label(label, htmlFor=key), dcc.Input(id=key, placeholder=placeholder, **kwargs)]

    return [
        html.Aside([
            html.H2("Study inputs"),
            *field("BIDS folder", "study-bids", "Uses the BIDS directory at the top"),
            *field("NeuroSett cohort export (optional)", "study-membership", "cohort.csv or cohort.tsv"),
            *field("Participants (optional)", "study-participants", "001, 003"),
            *field("Sessions (optional)", "study-sessions", "01, 02"),
            *field("Derivatives folder or table", "study-root", "Uses the derivatives directory at the top"),
            html.Label("Measurement type", htmlFor="study-kind"),
            dcc.Dropdown(KINDS, "roi", id="study-kind", clearable=False),
            html.Button("Load measurements", id="study-load"),
            html.Div(id="study-load-status", role="status", className="note"),
            html.Label("Measurement", htmlFor="study-measure"),
            dcc.Dropdown(id="study-measure"),
            html.Label("Statistic", htmlFor="study-statistic"),
            dcc.Dropdown({"mean": "Mean", "median": "Median"}, "mean", id="study-statistic", clearable=False),
            *field("NeuroSett phenotype or visit-age table (optional)", "study-ages", "phenotype/form1.tsv"),
            html.Button("Load age fields", id="study-load-ages"),
            html.Div(id="study-age-status", role="status", className="note"),
            html.Label("Age-at-scan field", htmlFor="study-age-column"),
            dcc.Dropdown(id="study-age-column"),
            html.Label("Age unit in the export", htmlFor="study-age-unit"),
            dcc.Dropdown(list(AGE_UNITS), "months", id="study-age-unit", clearable=False),
            html.Button("Review cohort", id="study-review", className="primary"),
        ]),
        html.Section([
            html.H2("Cohort review"),
            html.Div(id="study-status", role="status", className="note"),
            html.Div(id="study-preview", className="analysis-preview"),
            dcc.Store(id="study-snapshot"),
            html.Button("Download reviewed TSV", id="study-download"),
            dcc.Download(id="study-tsv"),
            *field("Save reviewed TSV to", "study-save-to", "/path/to/study-inputs.tsv"),
            html.Button("Save TSV", id="study-save"),
            *field("Age-bin width (in the selected age unit)", "study-bin", "3", type="number", value=3),
            html.Button("Save TSV and open in Analysis", id="study-open", className="primary"),
            html.Div(id="study-save-status", role="status", className="note"),
            dcc.Store(id="study-analysis"),
        ]),
    ]


def register_study(app):
    from dash import Input, Output, State, ctx, dcc, html, no_update

    @app.callback(
        Output("study-measure", "options"), Output("study-measure", "value"), Output("study-load-status", "children"),
        Input("study-load", "n_clicks"), State("study-root", "value"), State("output", "value"),
        State("study-kind", "value"), prevent_initial_call=True,
    )
    def load(_click, root, derivatives, kind):
        try:
            options = study_series(root or derivatives, kind)
        except (OSError, ValueError) as exc:
            return [], None, str(exc)
        return options, options[0]["value"] if options else None, f"{len(options)} measurement(s) found."

    @app.callback(
        Output("study-age-column", "options"), Output("study-age-column", "value"), Output("study-age-status", "children"),
        Input("study-load-ages", "n_clicks"), State("study-ages", "value"), prevent_initial_call=True,
    )
    def age_fields(_click, path):
        try:
            if not path:
                raise ValueError("Choose a NeuroSett phenotype or visit-age table.")
            frame = _read_table(Path(path).expanduser())
            if not set(KEYS).issubset(frame):
                raise ValueError("The visit export needs participant_id and session_id columns.")
            fields = [name for name in frame if name not in KEYS]
        except (OSError, ValueError) as exc:
            return [], None, str(exc)
        suggested = [key for key in fields if key.rsplit(".", 1)[-1] in {"age", "age_at_scan", "age_months"}]
        return fields, suggested[0] if len(suggested) == 1 else None, f"{len(fields)} field(s) available."

    @app.callback(
        Output("study-snapshot", "data"), Output("study-preview", "children"), Output("study-status", "children"),
        Input("study-review", "n_clicks"),
        *(State(key, "value") for key in (
            "study-bids", "bids", "study-membership", "study-participants", "study-sessions",
            "study-root", "output", "study-kind", "study-measure", "study-statistic",
            "study-ages", "study-age-column", "study-age-unit",
        )), prevent_initial_call=True,
    )
    def review(_click, chosen_bids, bids, membership, participants, sessions, root, derivatives,
               kind, measurement, statistic, ages, age_column, unit):
        try:
            visits = cohort_visits(chosen_bids or bids, membership, participants, sessions)
            frame = study_measurements(root or derivatives, kind)
            age_path = Path(ages).expanduser().resolve() if ages else None
            rows = study_manifest(visits, frame, measurement, statistic, age_path, age_column, unit)
        except (OSError, ValueError) as exc:
            return None, "", str(exc)
        included = len({(row["participant_id"], row["session_id"]) for row in rows if row["status"] == "included"})
        keys = [*KEYS, "age", "value", "status", "reason", "derivative_file"]
        if kind == "profile":
            keys.insert(2, "node")
        visible = sorted(rows, key=lambda row: row["status"] != "excluded")[:100]
        table = html.Table([
            html.Thead(html.Tr([html.Th(key.replace("_", " ").capitalize()) for key in keys])),
            html.Tbody([html.Tr([html.Td(row[key]) for key in keys]) for row in visible]),
        ])
        status = f"{included} included · {len(visits) - included} excluded · {len(visits)} visits reviewed."
        if len(rows) > len(visible):
            status += " The TSV includes all reviewed visits."
        snapshot = {"rows": rows, "sources": {
            "neurosett_cohort": str(Path(membership).expanduser().resolve()) if membership else None,
            "visit_age_table": str(age_path) if age_path else None, "age_field": age_column if age_path else None,
        }}
        return snapshot, table, status

    @app.callback(
        Output("study-tsv", "data"), Output("study-analysis", "data"), Output("study-save-status", "children"),
        Input("study-download", "n_clicks"), Input("study-save", "n_clicks"), Input("study-open", "n_clicks"),
        State("study-snapshot", "data"), State("study-save-to", "value"), State("study-bin", "value"),
        prevent_initial_call=True,
    )
    def save(_download, _save, _open, snapshot, destination, bin_width):
        try:
            if not snapshot or not snapshot.get("rows"):
                raise ValueError("Review a cohort first.")
            data = pd.DataFrame(snapshot["rows"])
            tsv = data.to_csv(sep="\t", index=False, na_rep="n/a")
            if ctx.triggered_id == "study-download":
                return dcc.send_string(tsv, "study-inputs.tsv"), no_update, ""
            if not destination:
                raise ValueError("Choose a new destination for the reviewed TSV.")
            path = Path(destination).expanduser().resolve()
            if path.suffix.lower() != ".tsv":
                raise ValueError("Use a .tsv file for the reviewed cohort.")
            handoff = no_update
            if ctx.triggered_id == "study-open":
                from .study_analysis import cohort_profile_script, longitudinal_script

                included = data["status"] == "included"
                if "node" in data:
                    if not included.any():
                        raise ValueError("Include at least one oriented profile before opening cohort tractometry.")
                    script = cohort_profile_script(path)
                else:
                    if not (included & data["age"].notna()).any():
                        raise ValueError("Include at least one visit with age at scan before opening longitudinal analysis.")
                    script = longitudinal_script(path, bin_width)
                handoff = {"path": str(path), "sources": snapshot["sources"], "script": script, "event": monotonic_ns()}
            with path.open("x", encoding="utf-8", newline="") as stream:
                stream.write(tsv)
            return no_update, handoff, f"Saved {path}."
        except FileExistsError:
            return no_update, no_update, "Choose a new filename. The existing TSV was preserved."
        except (OSError, ValueError, TypeError) as exc:
            return no_update, no_update, str(exc)
