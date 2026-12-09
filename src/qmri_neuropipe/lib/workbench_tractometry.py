"""Review qNeuro tract-specific summary tables and node profiles."""

from io import BytesIO
import json
from pathlib import Path
from time import monotonic_ns

import numpy as np
import pandas as pd


def read_tract_table(path):
    table = pd.read_csv(Path(path).expanduser(), sep="\t", dtype={"tract": str, "metric": str})
    required = {"tract", "metric", "mean", "median", "std"}
    by_node = "node" in table
    required.add("node" if by_node else "n_streamlines")
    if not required.issubset(table) or table.empty:
        raise ValueError("Choose a nonempty qNeuro tractometry statistics or along-tract profiles TSV.")
    for name in required - {"tract", "metric"}:
        table[name] = pd.to_numeric(table[name], errors="raise")
    if table[["tract", "metric"]].isna().any().any() or not np.isfinite(
        table[list(required - {"tract", "metric"})]
    ).all().all() or (table["std"] < 0).any():
        raise ValueError("The tractometry TSV contains invalid rows.")
    index = "node" if by_node else "n_streamlines"
    if (table[index] < 0).any() or (table[index] % 1 != 0).any():
        raise ValueError(f"{index} must contain nonnegative integers.")
    table[index] = table[index].astype(int)
    keys = ["tract", "metric"] + (["node"] if by_node else [])
    if table.duplicated(keys).any():
        raise ValueError("The table contains duplicate bundle and metric observations.")
    return table


def select_profile(table, series):
    if not series or "node" not in table:
        raise ValueError("Select an along-tract profile, bundle, and metric.")
    tract, metric = json.loads(series)
    selected = table.loc[(table["tract"] == tract) & (table["metric"] == metric)]
    if selected.empty:
        raise ValueError("The selected bundle and metric are absent from this table.")
    selected = selected.set_index("node").sort_index()
    nodes = selected.index.tolist()
    gaps = [left + 1 for left, right in zip(nodes, nodes[1:]) if right - left > 1]
    return tract, metric, selected.reindex(sorted([*nodes, *gaps]))


def export_profile(tract, metric, table, statistic, show_sd, format):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import rc_context

    if format not in {"png", "pdf", "svg"}:
        raise ValueError("Choose PNG, PDF, or SVG.")
    fig = Figure(figsize=(6.5, 3.4), facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.plot(table.index.to_numpy(), table[statistic].to_numpy(), color="#087e8b", linewidth=1.6)
    if show_sd and statistic == "mean":
        ax.fill_between(table.index.to_numpy(), (table["mean"] - table["std"]).to_numpy(),
                        (table["mean"] + table["std"]).to_numpy(), color="#087e8b", alpha=.18,
                        label="±1 streamline SD")
        ax.legend(frameon=False, fontsize=8)
    ax.set(title=tract, xlabel="Tract node (stored order)", ylabel=f"{statistic.title()} {metric}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=.65, color="#e1e8ed")
    ax.set_axisbelow(True)
    buffer = BytesIO()
    with rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "text.usetex": False}):
        fig.savefig(buffer, format=format, dpi=300)
    return buffer.getvalue()


def tractometry_layout():
    from dash import dcc, html

    return [
        html.Aside([
            html.H2("Tractometry"),
            html.Label("Reports for selected session", htmlFor="tract-report"),
            dcc.Dropdown(id="tract-report", placeholder="Choose a tractometry table"),
            html.Label("Or open a tractometry TSV", htmlFor="tract-path"),
            dcc.Input(id="tract-path", placeholder="/path/to/report.tsv", debounce=True),
            html.Button("Load table", id="tract-load", className="primary"),
            dcc.Store(id="tract-loaded"),
            html.Div(id="tract-load-info", role="status", className="note"),
            html.Label("Bundle and metric", htmlFor="tract-series"),
            dcc.Dropdown(id="tract-series", placeholder="Select a bundle and model map"),
            html.Label("Profile statistic", htmlFor="tract-statistic"),
            dcc.Dropdown({"mean": "Mean", "median": "Median"}, "mean", id="tract-statistic", clearable=False),
            dcc.Checklist({"sd": "Show ±1 streamline SD for the mean"}, [], id="tract-overlays", className="choices"),
            html.Label("Figure format", htmlFor="tract-format"),
            dcc.Dropdown(["png", "pdf", "svg"], "svg", id="tract-format", clearable=False),
            html.Button("Download profile figure", id="tract-export"),
            dcc.Download(id="tract-file"),
            html.Button("Analyze in R", id="tract-analyze-r"),
            dcc.Store(id="tract-analysis"),
            html.Div(id="tract-analysis-info", role="status", className="note"),
            html.Div(id="tract-export-info", role="status", className="note"),
        ]),
        html.Section([
            html.H2("Bundle measurements"),
            html.P("Profiles show the node order stored in the tractogram. Anatomical endpoint alignment is required before comparing node positions across runs."),
            dcc.Graph(id="tract-plot", config={"displaylogo": False}, style={"display": "none"}),
            html.Div(id="tract-info", role="status", className="note"),
        ]),
    ]


def register_tractometry(app, parse_selection):
    from dash import Input, Output, State, dcc, html, no_update
    from plotly import graph_objects as go

    @app.callback(Output("tract-report", "options"), Input("selection", "value"),
                  Input("output", "value"), Input("models", "value"), Input("work", "value"),
                  Input("status", "children"))
    def reports(selection, output, models, work, _status):
        if not selection:
            return []
        try:
            subject, session = parse_selection(selection)
            options = {}
            for label, root in (("Derivatives", output), ("Models", models), ("Work", work)):
                if not root:
                    continue
                directory = Path(root).expanduser() / f"sub-{subject}"
                if session:
                    directory /= f"ses-{session}"
                for pattern in ("*_desc-alongtract*_profiles.tsv", "*_desc-tractometry_stats.tsv"):
                    for path in sorted(directory.rglob(pattern)):
                        if path.is_file():
                            options.setdefault(str(path.resolve()), f"{label} · {path.relative_to(directory)}")
            return [{"label": label, "value": path} for path, label in options.items()]
        except (OSError, ValueError):
            return []

    @app.callback(Output("tract-loaded", "data"), Output("tract-series", "options"),
                  Output("tract-series", "value"), Output("tract-load-info", "children"),
                  Input("tract-load", "n_clicks"), State("tract-path", "value"),
                  State("tract-report", "value"), prevent_initial_call=True)
    def load(_, manual, selected):
        path = manual or selected
        try:
            if not path:
                raise ValueError("Select a report or enter its path.")
            table = read_tract_table(path)
            options = [{"label": f"{tract} · {metric}", "value": json.dumps([tract, metric])}
                       for tract, metric in sorted(set(zip(table["tract"], table["metric"])))]
        except (OSError, ValueError) as exc:
            return None, [], None, str(exc)
        return path, options, options[0]["value"], Path(path).name

    fields = (("tract-loaded", "data"), ("tract-series", "value"), ("tract-statistic", "value"), ("tract-overlays", "value"))

    @app.callback(Output("tract-plot", "figure"), Output("tract-plot", "style"), Output("tract-info", "children"),
                  *(Input(key, prop) for key, prop in fields))
    def render(path, series, statistic, overlays):
        hidden = {"display": "none"}
        figure = go.Figure()
        if not path or not series:
            return figure, hidden, "Load a tractometry TSV to review measurements."
        try:
            table = read_tract_table(path)
            if "node" not in table:
                tract, metric = json.loads(series)
                row = table.loc[(table["tract"] == tract) & (table["metric"] == metric)].iloc[0]
                return figure, hidden, html.Div([
                    html.H3(f"{tract} · {metric}"),
                    html.P(f"{row.n_streamlines:,} streamlines · Mean {row['mean']:.5g} · Median {row['median']:.5g} · SD {row['std']:.5g}"),
                ])
            tract, metric, profile = select_profile(table, series)
            y = profile[statistic]
            if "sd" in (overlays or []) and statistic == "mean":
                figure.add_scatter(x=profile.index, y=y - profile["std"], mode="lines", line=dict(width=0),
                                   showlegend=False, hoverinfo="skip")
                figure.add_scatter(x=profile.index, y=y + profile["std"], mode="lines", line=dict(width=0),
                                   fill="tonexty", fillcolor="rgba(111,220,205,.2)", name="±1 streamline SD",
                                   hoverinfo="skip")
            figure.add_scatter(x=profile.index, y=y, mode="lines+markers", name=statistic.title(),
                               line=dict(color="#83ddcd"), connectgaps=False)
            figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#10141b",
                                 title=tract, xaxis_title="Tract node (stored order)",
                                 yaxis_title=f"{statistic.title()} {metric}")
            return figure, {}, f"{y.count()} sampled nodes"
        except (OSError, ValueError, IndexError, KeyError) as exc:
            return figure, hidden, str(exc)

    @app.callback(Output("tract-analysis", "data"), Output("tract-analysis-info", "children"),
                  Input("tract-analyze-r", "n_clicks"), *(State(key, prop) for key, prop in fields[:3]),
                  prevent_initial_call=True)
    def analyze(_, path, series, statistic):
        try:
            if not path:
                raise ValueError("Load an along-tract profiles TSV first.")
            tract, metric, _ = select_profile(read_tract_table(path), series)
            if statistic not in {"mean", "median"}:
                raise ValueError("Choose a profile statistic.")
            return {"path": str(Path(path).expanduser().resolve()), "tract": tract,
                    "metric": metric, "statistic": statistic, "event": monotonic_ns()}, ""
        except (OSError, ValueError, KeyError) as exc:
            return no_update, str(exc)

    @app.callback(Output("tract-file", "data"), Output("tract-export-info", "children"),
                  Input("tract-export", "n_clicks"), *(State(key, prop) for key, prop in fields),
                  State("tract-format", "value"), prevent_initial_call=True)
    def download(_, path, series, statistic, overlays, format):
        try:
            if not path:
                raise ValueError("Load an along-tract profiles TSV first.")
            tract, metric, profile = select_profile(read_tract_table(path), series)
            content = export_profile(tract, metric, profile, statistic, "sd" in (overlays or []), format)
        except (OSError, ValueError, KeyError) as exc:
            return no_update, str(exc)
        return dcc.send_bytes(content, f"qneuro-tract-profile.{format}"), ""
