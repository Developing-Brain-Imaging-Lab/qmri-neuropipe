"""Load qNeuro ROI derivatives and build descriptive plots for Workbench."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from ..io.bids import get_entities_from_path

STRATA = ("task", "acq", "rec", "dir", "run", "space")
SERIES = ("source", "roi_name", "roi_id", "model", "metric", *STRATA)
STATISTICS = {"mean": "Mean", "median": "Median"}
_COLORS = ("#087e8b", "#9d4c87", "#b45c18", "#3568aa", "#57743c",
           "#7054a5", "#8d493b", "#3c7068", "#825d1d", "#ac4356")


def find_roi_tables(location, *roots):
    """Discover combined tables, or use an explicitly selected TSV or CSV."""
    paths = [Path(location).expanduser()] if location else [
        Path(root).expanduser() for root in roots if root
    ]
    tables = {}
    for path in paths:
        if path.is_file():
            if path.suffix.lower() not in {".tsv", ".csv"}:
                raise ValueError("Choose a TSV or CSV file for ROI data.")
            tables[str(path.resolve())] = None
        elif path.is_dir():
            for table in sorted(path.rglob("*_desc-roiStats_stats.tsv")):
                if table.is_file() and not any(part.startswith(".") for part in table.relative_to(path).parts):
                    tables[str(table.resolve())] = None
        elif location:
            raise ValueError(f"ROI file or directory does not exist: {path}")
    return list(tables)


def _read_table(path):
    path = Path(path)
    delimiter = {".tsv": "\t", ".csv": ","}.get(path.suffix.lower())
    if delimiter is None:
        raise ValueError("Tables must use the .tsv or .csv extension.")
    frame = pd.read_csv(path, sep=delimiter, dtype=str, keep_default_na=False)
    return frame.apply(lambda col: col.str.strip())


def _identifier(value, prefix):
    if value.lower() in {"", "n/a", "na"}:
        return ""
    return value.removeprefix(prefix)


def _ids(frame, kind, alias, prefix, file_value=""):
    column = next((col for col in (kind, alias) if col in frame), None)
    values = frame[column].map(lambda item: _identifier(item, prefix)) if column else pd.Series(
        "", index=frame.index, dtype=str
    )
    if file_value:
        if (values.ne("") & values.ne(file_value)).any():
            raise ValueError(f"{kind} values disagree with the BIDS filename.")
        values = values.replace("", file_value)
    return values


@lru_cache(maxsize=2)
def _read_roi_tables(versions):
    frames = []
    for path, _, _ in versions:
        try:
            frame = _read_table(path)
            entities = get_entities_from_path(path)
            required = {"roi_name", "model", "metric"}
            if not required.issubset(frame) or not set(STATISTICS).intersection(frame):
                raise ValueError("Expected ROI name, model, metric, and a mean or median column.")
            frame["participant_id"] = _ids(frame, "participant_id", "subject", "sub-", entities.get("sub"))
            frame["session_id"] = _ids(frame, "session_id", "session", "ses-", entities.get("ses"))
            if frame["participant_id"].eq("").any():
                raise ValueError("Participant IDs are required in the table or its BIDS filename.")
            if "source" not in frame:
                frame["source"] = entities.get("desc") or Path(path).stem
            if "roi_id" not in frame:
                frame["roi_id"] = ""
            for key in STRATA:
                if key not in frame:
                    frame[key] = entities.get(key) or ""
                elif entities.get(key):
                    frame[key] = frame[key].replace("", entities[key])
            frames.append(frame)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{Path(path).name}: {exc}") from exc
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_roi_tables(paths):
    versions = []
    for path in paths:
        info = Path(path).stat()
        versions.append((path, info.st_mtime_ns, info.st_size))
    return _read_roi_tables(tuple(versions))


def series_options(frame):
    if frame.empty:
        return []
    options = []
    for source, roi, roi_id, model, metric, *strata in sorted(
        frame[list(SERIES)].drop_duplicates().itertuples(index=False, name=None)
    ):
        extras = [f"{key}-{value}" for key, value in zip(STRATA, strata, strict=False) if value]
        region = f"{roi} [{roi_id}]" if roi_id else roi
        label = " · ".join([source, region, f"{model} {metric}", *extras])
        options.append(dict(label=label, value=json.dumps((source, roi, roi_id, model, metric, *strata))))
    return options


@dataclass
class ROIChart:
    data: pd.DataFrame
    title: str
    xlabel: str
    ylabel: str
    longitudinal: bool
    missing_values: int

    def lines(self):
        if self.longitudinal:
            for index, (participant, rows) in enumerate(self.data.groupby("participant_id", sort=True)):
                yield f"sub-{participant}", rows, _COLORS[index % len(_COLORS)]
        else:
            yield "Participants", self.data, _COLORS[0]


def _with_ages(rows, visit_table):
    if not visit_table:
        raise ValueError("Choose a visit table with participant_id, session_id, and age columns.")
    visits = _read_table(Path(visit_table).expanduser())
    if not {"participant_id", "session_id", "age"}.issubset(visits):
        raise ValueError("The visit table needs participant_id, session_id, and age columns.")
    keys = ["participant_id", "session_id"]
    for key, prefix in zip(keys, ("sub-", "ses-"), strict=False):
        visits[key] = visits[key].map(lambda value, prefix=prefix: _identifier(value, prefix))
    visits = visits[keys + ["age"]]
    visits["x"] = pd.to_numeric(visits.pop("age"), errors="coerce")
    if visits.duplicated(keys).any():
        raise ValueError("The visit table has duplicate participant/session identifiers.")
    result = rows.merge(visits, on=keys, how="left", validate="one_to_one")
    missing = ~np.isfinite(result["x"]) | result["x"].lt(0)
    if missing.any():
        examples = ", ".join(result.loc[missing, "visit"].head(3))
        raise ValueError(f"Missing or invalid age for {missing.sum()} visit(s), including {examples}.")
    return result.sort_values(["participant_id", "x", "session_id"])


def build_roi_chart(frame, series, statistic, mode, visit_table=None, age_unit="months", units=None):
    if not series or frame.empty:
        raise ValueError("Load ROI data and select a measurement.")
    if statistic not in STATISTICS or statistic not in frame:
        raise ValueError("The selected statistic is unavailable in this table.")
    values = json.loads(series)
    if not isinstance(values, list) or len(values) != len(SERIES):
        raise ValueError("Select a measurement from the loaded ROI tables.")
    selected = np.logical_and.reduce([frame[key].eq(value) for key, value in zip(SERIES, values, strict=False)])
    rows = frame.loc[selected, ["participant_id", "session_id", statistic]].copy()
    if rows.duplicated(["participant_id", "session_id"]).any():
        raise ValueError("Multiple ROI rows match a participant/session. Use one derivative source or acquisition per visit.")
    rows["value"] = pd.to_numeric(rows.pop(statistic), errors="coerce")
    valid = np.isfinite(rows["value"])
    missing = int((~valid).sum())
    rows = rows[valid].copy()
    if rows.empty:
        raise ValueError("The selected ROI has no finite measurements.")
    rows["visit"] = "sub-" + rows["participant_id"] + rows["session_id"].map(
        lambda session: f"/ses-{session}" if session else ""
    )
    longitudinal = mode == "longitudinal"
    if longitudinal:
        rows = _with_ages(rows, visit_table)
    else:
        rows["x"] = rows["session_id"].map(lambda session: f"ses-{session}" if session else "Sessionless")
        rows = rows.sort_values(["session_id", "participant_id"])
    _, roi, _, model, metric, *_ = values
    ylabel = f"{STATISTICS[statistic]} {metric}" + (f" ({units.strip()})" if units and units.strip() else "")
    xlabel = f"Age ({age_unit})" if longitudinal else "Session"
    return ROIChart(rows, f"{roi} · {model} {metric}", xlabel, ylabel, longitudinal, missing)


def plotly_roi(chart):
    from plotly import graph_objects as go

    figure = go.Figure()
    for label, rows, color in chart.lines():
        figure.add_scatter(x=rows["x"], y=rows["value"], text=rows["visit"], name=label,
                           mode="lines+markers" if chart.longitudinal else "markers",
                           marker=dict(color=color, size=8, line=dict(color="white", width=.5)),
                           line=dict(color=color), hovertemplate="%{text}<br>%{x}<br>%{y:.4g}<extra></extra>")
    figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#10141b",
                         title=chart.title, xaxis_title=chart.xlabel, yaxis_title=chart.ylabel,
                         showlegend=chart.longitudinal and chart.data["participant_id"].nunique() <= 8,
                         height=350, margin=dict(l=65, r=18, t=52, b=53))
    return figure


def draw_roi(ax, chart):
    for label, rows, color in chart.lines():
        ax.plot(rows["x"], rows["value"], label=label, color=color,
                marker="o", markersize=4.5, linewidth=1.3, linestyle="-" if chart.longitudinal else "none")
    ax.set(title=chart.title, xlabel=chart.xlabel, ylabel=chart.ylabel)
    ax.title.set_fontsize(10)
    ax.tick_params(labelsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linewidth=.6, color="#e2e8ee")
    ax.set_axisbelow(True)
    if chart.longitudinal and chart.data["participant_id"].nunique() <= 8:
        ax.legend(frameon=False, fontsize=7, ncols=2)
