"""Rate each participant/session pass, check or fail while browsing them in the viewer.

Ratings go to one tidy table per derivatives folder, with a BIDS-style JSON
data dictionary beside it, so group analyses can join or filter on them:

    <derivatives>/qc/qneuro_qc_ratings.tsv     participant_id, session_id, reviewer, rating, notes, image, rated_at
    <derivatives>/qc/qneuro_qc_ratings.json    column descriptions

One row is kept per participant, session and reviewer; saving again replaces it.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from ..core.utils import staged_output

RATINGS = {"pass": "Pass", "check": "Check", "fail": "Fail"}
COLUMNS = ("participant_id", "session_id", "reviewer", "rating", "notes", "image", "rated_at")
TABLE = Path("qc") / "qneuro_qc_ratings.tsv"
DICTIONARY = {
    "participant_id": {"Description": "BIDS participant label with the sub- prefix."},
    "session_id": {"Description": "BIDS session label with the ses- prefix; n/a without sessions."},
    "reviewer": {"Description": "Name entered by the person who rated the session."},
    "rating": {"Description": "Visual quality rating in the qNeuro Workbench viewer.",
               "Levels": {"pass": "Usable", "check": "Needs a second look", "fail": "Not usable"}},
    "notes": {"Description": "Free-text reason or observation."},
    "image": {"Description": "Base image shown in the viewer when the rating was saved."},
    "rated_at": {"Description": "Time the rating was saved (UTC, ISO 8601)."},
}
_LOCK = Lock()


def ratings_path(output):
    if not output:
        raise ValueError("Enter the derivatives directory at the top of the page.")
    return Path(output).expanduser().resolve() / TABLE


def _ids(subject, session):
    return f"sub-{subject}", f"ses-{session}" if session else "n/a"


def read_ratings(output):
    path = ratings_path(output)
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as stream:
        return [{column: row.get(column) or "" for column in COLUMNS} for row in csv.DictReader(stream, delimiter="\t")]


def find_rating(rows, subject, session, reviewer=None):
    """The reviewer's own rating, else the latest rating by anyone."""
    participant, visit = _ids(subject, session)
    matches = [row for row in rows if row["participant_id"] == participant and row["session_id"] == visit]
    own = [row for row in matches if reviewer and row["reviewer"] == reviewer]
    return (own or sorted(matches, key=lambda row: row["rated_at"]))[-1] if (own or matches) else None


def save_rating(output, subject, session, rating, *, reviewer, notes="", image=""):
    if rating not in RATINGS:
        raise ValueError("Choose Pass, Check or Fail.")
    reviewer = (reviewer or "").strip()
    if not reviewer:
        raise ValueError("Enter your name as reviewer.")
    participant, visit = _ids(subject, session)
    path = ratings_path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"participant_id": participant, "session_id": visit, "reviewer": reviewer, "rating": rating,
           "notes": " ".join((notes or "").split()), "image": image or "",
           "rated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with _LOCK:
        rows = [existing for existing in read_ratings(output)
                if (existing["participant_id"], existing["session_id"], existing["reviewer"]) !=
                (participant, visit, reviewer)]
        rows.append(row)
        rows.sort(key=lambda item: (item["participant_id"], item["session_id"], item["reviewer"]))
        with staged_output(path) as staged, open(staged, "w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, COLUMNS, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        sidecar = path.with_suffix(".json")
        if not sidecar.exists():
            with staged_output(sidecar) as staged:
                Path(staged).write_text(json.dumps(DICTIONARY, indent=2) + "\n", encoding="utf-8")
    return path


def neighbour(options, current, step):
    values = [option["value"] for option in options or []]
    if not values:
        return None
    if current not in values:
        return values[0]
    return values[min(max(values.index(current) + step, 0), len(values) - 1)]


def qc_rating_layout():
    from dash import dcc, html

    return [
        html.H3("Quality rating"),
        html.Div(id="qc-rate-participant", className="fsl-layer-name"),
        html.Div([
            html.Button("◀ Previous", id="qc-rate-prev", type="button", title="Previous participant/session"),
            html.Button("Next ▶", id="qc-rate-next", type="button", title="Next participant/session"),
        ], className="layer-actions"),
        dcc.Checklist({"follow": "Open the same images for each participant"}, ["follow"], id="qc-follow",
                      className="choices", persistence=True, persistence_type="local"),
        dcc.RadioItems(RATINGS, None, id="qc-rate-value", inline=True, className="fsl-segment qc-rate-segment"),
        html.Label("Notes", htmlFor="qc-rate-notes"),
        dcc.Textarea(id="qc-rate-notes", placeholder="e.g. motion in the last volumes, ringing, cut-off cerebellum",
                     className="yaml-source qc-rate-notes"),
        html.Label("Reviewer", htmlFor="qc-rate-reviewer"),
        dcc.Input(id="qc-rate-reviewer", placeholder="Your name", persistence=True, persistence_type="local"),
        html.Div([
            html.Button("Save rating", id="qc-rate-save", type="button"),
            html.Button("Save and next", id="qc-rate-save-next", type="button", className="primary"),
        ]),
        html.Div(id="qc-rate-status", role="status", className="note"),
        dcc.Store(id="qc-rate-saved"),
        html.Details([html.Summary(id="qc-rate-summary", children="Ratings"),
                      html.Div(id="qc-rate-table")]),
    ]


def register_qc_rating(app, selection_labels):
    """``selection_labels(value)`` -> ``(subject, session)`` for the header's participant/session dropdown."""
    from dash import Input, Output, State, ctx, html, no_update

    @app.callback(Output("selection", "value", allow_duplicate=True),
                  Input("qc-rate-prev", "n_clicks"), Input("qc-rate-next", "n_clicks"),
                  Input("qc-rate-saved", "data"),
                  State("selection", "options"), State("selection", "value"), prevent_initial_call=True)
    def step_participant(_prev, _next, saved, options, current):
        if ctx.triggered_id == "qc-rate-saved" and not (saved or {}).get("advance"):
            return no_update
        target = neighbour(options, current, -1 if ctx.triggered_id == "qc-rate-prev" else 1)
        return target if target and target != current else no_update

    @app.callback(Output("qc-rate-status", "children"), Output("qc-rate-saved", "data"),
                  Input("qc-rate-save", "n_clicks"), Input("qc-rate-save-next", "n_clicks"),
                  State("output", "value"), State("selection", "value"), State("qc-rate-value", "value"),
                  State("qc-rate-reviewer", "value"), State("qc-rate-notes", "value"), State("base", "value"),
                  prevent_initial_call=True)
    def save(_save, _next, output, selection, rating, reviewer, notes, base):
        try:
            subject, session = selection_labels(selection)
            path = save_rating(output, subject, session, rating, reviewer=reviewer, notes=notes, image=base)
        except (OSError, ValueError) as exc:
            return str(exc), no_update
        advance = ctx.triggered_id == "qc-rate-save-next"
        return f"Saved {RATINGS[rating]} to {path}.", {"advance": advance, "event": ctx.triggered[0]["value"]}

    @app.callback(Output("qc-rate-participant", "children"), Output("qc-rate-value", "value"),
                  Output("qc-rate-notes", "value"), Output("qc-rate-summary", "children"),
                  Output("qc-rate-table", "children"),
                  Input("selection", "value"), Input("output", "value"), Input("qc-rate-saved", "data"),
                  State("selection", "options"), State("qc-rate-reviewer", "value"))
    def show(selection, output, _saved, options, reviewer):
        label = next((option["label"] for option in options or [] if option["value"] == selection), None)
        if not selection:
            return "Select a participant/session at the top of the page.", None, "", "Ratings", []
        try:
            rows = read_ratings(output) if output else []
            subject, session = selection_labels(selection)
        except (OSError, ValueError) as exc:
            return label or selection, None, "", "Ratings", str(exc)
        current = find_rating(rows, subject, session, (reviewer or "").strip())
        latest = {}
        for row in sorted(rows, key=lambda item: item["rated_at"]):
            latest[(row["participant_id"], row["session_id"])] = row["rating"]
        listed = [(option["label"], latest.get(_ids(*selection_labels(option["value"])))) for option in options or []]
        table = html.Table(html.Tbody([
            html.Tr([html.Td(name, className="fsl-cell-name"),
                     html.Td(RATINGS.get(rating, "—"), className=f"qc-rate-{rating or 'none'}")])
            for name, rating in listed
        ]), className="fsl-table")
        done = sum(rating is not None for _, rating in listed)
        return (label or selection, current["rating"] if current else None, current["notes"] if current else "",
                f"Ratings · {done} of {len(listed)} rated", table)
