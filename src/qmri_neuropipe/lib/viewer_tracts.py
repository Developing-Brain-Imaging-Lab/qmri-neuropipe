"""pyAFQ bundles and tract profiles in the viewer.

Finds a participant's pyAFQ outputs (``PyAFQ/`` under the derivatives or
models folder, or a folder you enter), shows chosen bundles as streamlines on
the GPU canvas, and plots their along-tract profiles in the same colours, so a
dip in a profile can be found on the bundle.

pyAFQ writes one streamline file per bundle, named with a ``desc-<bundle>``
entity (older versions use ``<bundle>.trk``), and a profiles CSV with
``tractID``, ``nodeID`` and one column per metric (``dti_fa``, ``dki_md`` …).
A group CSV with ``subjectID`` is plotted as the group mean ± SD with this
participant on top.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .viewer_meshes import TRACT_SUFFIXES
from .workbench_discovery import session_files

BUNDLE_COLORS = ("#4e79a7", "#f28e2b", "#e15759", "#76b7b2", "#59a14f", "#edc948", "#b07aa1", "#ff9da7",
                 "#9c755f", "#bab0ac", "#86bcb6", "#d37295")
_ID_COLUMNS = {"tract": ("tractid", "tract", "bundle"), "node": ("nodeid", "node"),
               "subject": ("subjectid", "subject", "participantid"), "session": ("sessionid", "session")}


def bundle_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def bundle_name(path) -> str:
    name = Path(path).name
    for suffix in TRACT_SUFFIXES:
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    match = re.search(r"(?:^|_)desc-([A-Za-z0-9]+)", name)
    return match.group(1) if match else name


def _is_afq(path: Path, base: Path) -> bool:
    return any("afq" in part.lower() for part in path.relative_to(base).parts[:-1]) or "afq" in path.name.lower()


def find_afq_outputs(roots, subject=None, session=None, folder=None):
    """``{"bundles": [{"name", "key", "path"}], "profiles": [path]}`` for one participant or one folder."""
    found = []
    if folder:
        directory = Path(folder).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError(f"The folder {directory} does not exist.")
        found = [(directory, path) for path in sorted(directory.rglob("*")) if path.is_file()
                 and not any(part.startswith(".") for part in path.relative_to(directory).parts)]
    elif subject:
        for root in roots:
            if root:
                base = Path(root).expanduser().resolve()
                found += [(base, path) for path in session_files(root, subject, session)]
    else:
        raise ValueError("Select a participant/session or enter a pyAFQ folder.")
    bundles, profiles = {}, []
    for base, path in found:
        name = path.name.lower()
        if not (folder or _is_afq(path, base)):
            continue
        if name.endswith(TRACT_SUFFIXES):
            label = bundle_name(path)
            if label.lower() in {"tractography", "wholebrain"} or "unrecognized" in label.lower():
                continue  # Whole-brain tractograms are opened from File > Surfaces and streamlines.
            bundles.setdefault(str(path), {"name": label, "key": bundle_key(label), "path": str(path)})
        elif name.endswith(".csv") and "profile" in name:
            profiles.append(str(path))
    if not bundles and not profiles:
        raise ValueError("No pyAFQ bundles or tract profiles found. Run pyAFQ, or enter its output folder.")
    return {"bundles": sorted(bundles.values(), key=lambda item: item["name"].lower()),
            "profiles": sorted(dict.fromkeys(profiles))}


def _column(table, role):
    lookup = {bundle_key(column): column for column in table.columns}
    return next((lookup[name] for name in _ID_COLUMNS[role] if name in lookup), None)


def read_profiles(path):
    """Normalized profiles: columns ``tract``, ``node``, optional ``subject``/``session``, then metrics."""
    table = pd.read_csv(Path(path).expanduser())
    tract, node = _column(table, "tract"), _column(table, "node")
    if tract is None or node is None:
        raise ValueError("Choose a pyAFQ profiles CSV with tractID and nodeID columns.")
    ids = {tract: "tract", node: "node"}
    for role in ("subject", "session"):
        if (column := _column(table, role)) is not None:
            ids[column] = role
    metrics = [column for column in table.columns if column not in ids and not str(column).startswith("Unnamed")
               and pd.api.types.is_numeric_dtype(table[column])]
    if not metrics:
        raise ValueError("The profiles CSV has no numeric metric columns.")
    table = table.rename(columns=ids)[[*ids.values(), *metrics]]
    table["tract"] = table["tract"].astype(str)
    table["node"] = pd.to_numeric(table["node"], errors="coerce")
    for role in ("subject", "session"):
        if role in table:
            table[role] = table[role].astype(str).str.removeprefix(f"{'sub' if role == 'subject' else 'ses'}-")
    return table.dropna(subset=["node"]), metrics


def profile_series(table, metric, keys, subject=None, session=None):
    """Per bundle: ``(tract, nodes, values, group_mean, group_sd)``; group values only for a group table."""
    series = []
    for tract, rows in table.groupby("tract", sort=False):
        if keys and bundle_key(tract) not in keys:
            continue
        group = None
        own = rows
        if "subject" in rows and rows["subject"].nunique() > 1:
            group = rows.groupby("node")[metric].agg(["mean", "std"]).sort_index()
            own = rows[rows["subject"] == str(subject)] if subject else rows.iloc[:0]
            if session and "session" in own:
                own = own[own["session"] == str(session)]
        own = own.groupby("node")[metric].mean().sort_index()
        series.append((tract, own.index.to_numpy(), own.to_numpy(dtype=float),
                       None if group is None else group["mean"].to_numpy(dtype=float),
                       None if group is None else group["std"].fillna(0).to_numpy(dtype=float),
                       None if group is None else group.index.to_numpy()))
    return series


def profile_figure(series, metric, colors):
    from plotly import graph_objects as go

    figure = go.Figure()
    for tract, nodes, values, mean, sd, group_nodes in series:
        color = colors.get(bundle_key(tract), "#70d9ca")
        if mean is not None:
            figure.add_trace(go.Scatter(x=np.r_[group_nodes, group_nodes[::-1]], y=np.r_[mean + sd, (mean - sd)[::-1]],
                                        fill="toself", fillcolor=color, opacity=.18, line={"width": 0},
                                        hoverinfo="skip", showlegend=False, name=f"{tract} ± SD"))
            figure.add_trace(go.Scatter(x=group_nodes, y=mean, mode="lines", line={"color": color, "dash": "dot"},
                                        name=f"{tract} group mean"))
        if values.size:
            figure.add_trace(go.Scatter(x=nodes, y=values, mode="lines", line={"color": color, "width": 2.5},
                                        name=tract))
    figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#10141b", height=220,
                         margin=dict(l=48, r=10, t=8, b=36), xaxis_title="Node along the tract", yaxis_title=metric,
                         legend={"font": {"size": 10}})
    return figure


def bundle_colors(bundles):
    return {bundle["key"]: BUNDLE_COLORS[index % len(BUNDLE_COLORS)] for index, bundle in enumerate(bundles)}


def tracts_layout():
    from dash import dcc, html

    return html.Div([
        html.Div([
            html.Button("Find pyAFQ results", id="tract-find", type="button",
                        title="Search the selected participant's derivatives and models folders"),
            html.Div(dcc.Input(id="tract-folder", debounce=True, placeholder="…or a pyAFQ output folder"),
                     className="fsl-wide"),
            html.Span(id="tract-status", role="status", className="fsl-status"),
        ], className="fsl-goto"),
        dcc.Checklist(id="tract-bundles", value=[], inline=True, className="choices tract-bundles"),
        html.Div([
            html.Button("Show bundles", id="tract-show", type="button", className="primary",
                        title="Add the ticked bundles to the canvas as streamlines"),
            html.Button("Remove bundles", id="tract-hide", type="button", title="Remove pyAFQ bundles from the canvas"),
            html.Div(dcc.Dropdown(id="tract-profile-file", placeholder="Profiles CSV", clearable=False),
                     className="fsl-wide"),
            html.Div(dcc.Dropdown(id="tract-metric", placeholder="Metric", clearable=False), className="fsl-wide"),
        ], className="fsl-goto"),
        dcc.Graph(id="tract-profile", style={"display": "none"}, className="fsl-plot",
                  config={"displaylogo": False, "displayModeBar": False}),
        dcc.Store(id="tract-catalog", data={"bundles": [], "profiles": []}),
    ], id="bottom-tracts", hidden=True)


def register_tracts(app, selection_labels):
    from dash import Input, Output, State, ctx, no_update

    @app.callback(Output("tract-catalog", "data"), Output("tract-status", "children"),
                  Output("tract-bundles", "options"), Output("tract-bundles", "value"),
                  Output("tract-profile-file", "options"), Output("tract-profile-file", "value"),
                  Input("tract-find", "n_clicks"), Input("tract-folder", "value"),
                  State("selection", "value"), State("output", "value"), State("models", "value"),
                  prevent_initial_call=True)
    def find(_click, folder, selection, output, models):
        try:
            subject, session = selection_labels(selection) if selection and not folder else (None, None)
            catalog = find_afq_outputs((output, models), subject, session, folder=folder)
        except (OSError, ValueError) as exc:
            return {"bundles": [], "profiles": []}, str(exc), [], [], [], None
        colors = bundle_colors(catalog["bundles"])
        options = [{"label": [_swatch(colors[bundle["key"]]), bundle["name"]], "value": bundle["path"]}
                   for bundle in catalog["bundles"]]
        files = [{"label": Path(path).name, "value": path, "title": path} for path in catalog["profiles"]]
        status = f"{len(catalog['bundles'])} bundle(s), {len(catalog['profiles'])} profile file(s)."
        return catalog, status, options, [], files, files[0]["value"] if files else None

    @app.callback(Output("mesh-layers", "data", allow_duplicate=True),
                  Output("mesh-settings", "data", allow_duplicate=True),
                  Output("tract-status", "children", allow_duplicate=True),
                  Input("tract-show", "n_clicks"), Input("tract-hide", "n_clicks"),
                  State("tract-bundles", "value"), State("tract-catalog", "data"),
                  State("mesh-layers", "data"), State("mesh-settings", "data"), prevent_initial_call=True)
    def show_bundles(_show, _hide, chosen, catalog, meshes, settings):
        meshes, settings = list(meshes or []), dict(settings or {})
        bundles = (catalog or {}).get("bundles") or []
        known = {bundle["path"] for bundle in bundles}
        if ctx.triggered_id == "tract-hide":
            kept = [path for path in meshes if path not in known]
            return kept, no_update, f"Removed {len(meshes) - len(kept)} bundle(s)."
        if not chosen:
            return no_update, no_update, "Tick one or more bundles first."
        colors = bundle_colors(bundles)
        for bundle in bundles:
            if bundle["path"] in chosen:
                if bundle["path"] not in meshes:
                    meshes.append(bundle["path"])
                settings[bundle["path"]] = {**settings.get(bundle["path"], {}), "fiber_color": "Fixed",
                                            "color": colors[bundle["key"]]}
        return meshes, settings, f"Showing {len(chosen)} bundle(s) on the GPU canvas."

    @app.callback(Output("tract-metric", "options"), Output("tract-metric", "value"),
                  Input("tract-profile-file", "value"), State("tract-metric", "value"))
    def metrics(path, current):
        if not path:
            return [], None
        try:
            _, names = read_profiles(path)
        except (OSError, ValueError, pd.errors.ParserError):
            return [], None
        preferred = next((name for name in ("dti_fa", "dki_fa", "fa") if name in names), names[0])
        return names, current if current in names else preferred

    @app.callback(Output("tract-profile", "figure"), Output("tract-profile", "style"),
                  Output("tract-status", "children", allow_duplicate=True),
                  Input("tract-metric", "value"), Input("tract-bundles", "value"), Input("bottom-tab", "value"),
                  State("tract-profile-file", "value"), State("tract-catalog", "data"), State("selection", "value"),
                  prevent_initial_call=True)
    def plot(metric, chosen, tab, path, catalog, selection):
        if tab != "tracts":
            return no_update, no_update, no_update
        if not path or not metric:
            return {}, {"display": "none"}, no_update
        bundles = (catalog or {}).get("bundles") or []
        keys = {bundle["key"] for bundle in bundles if bundle["path"] in (chosen or [])}
        try:
            table, _ = read_profiles(path)
            subject, session = selection_labels(selection) if selection else (None, None)
            series = profile_series(table, metric, keys, subject, session)
        except (OSError, ValueError, KeyError, pd.errors.ParserError) as exc:
            return {}, {"display": "none"}, str(exc)
        if not series:
            return {}, {"display": "none"}, "None of the ticked bundles are in this profiles file."
        colors = bundle_colors(bundles)
        for index, (tract, *_rest) in enumerate(series):
            colors.setdefault(bundle_key(tract), BUNDLE_COLORS[index % len(BUNDLE_COLORS)])
        return profile_figure(series, metric, colors), {}, no_update


def _swatch(color):
    from dash import html

    return html.Span(className="viewer-region-chip", style={"background": color})
