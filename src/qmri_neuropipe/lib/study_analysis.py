"""Build reviewable cohort inputs from qNeuro derivatives and NeuroSett exports."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from ..io.bids import get_entities_from_path, select_participants_sessions
from .roi_figures import (
    SERIES,
    STRATA,
    _read_table,
    find_roi_tables,
    read_roi_tables,
    series_options,
)
from .workbench_tractometry import read_tract_table

KEYS = ["participant_id", "session_id"]
MISSING = {"", "n/a", "na", "nan", "null"}
KINDS = {"roi": "ROI statistics", "tract": "Bundle statistics", "profile": "Endpoint-aligned tract profiles"}
AGE_UNITS = ("weeks", "months", "years")


def _label(value, prefix, *, optional=False):
    if optional and value.lower() in MISSING:
        return ""
    if value.lower() in MISSING or not re.fullmatch(r"[A-Za-z0-9]+", value.removeprefix(prefix)):
        raise ValueError(f"Invalid BIDS label: {value!r}.")
    return value.removeprefix(prefix)


def _visit_export(path):
    frame = _read_table(path)
    if not set(KEYS).issubset(frame):
        raise ValueError("The export must contain participant_id and session_id columns.")
    for key, prefix in zip(KEYS, ("sub-", "ses-"), strict=False):
        frame[key] = frame[key].map(lambda value, prefix=prefix: _label(value, prefix, optional=prefix == "ses-"))
    return frame


def cohort_visits(bids, membership=None, participants=None, sessions=None):
    if membership:
        visits = list(_visit_export(membership)[KEYS].drop_duplicates().itertuples(index=False, name=None))
    else:
        root = Path(bids).expanduser() if bids else None
        if not root or not root.is_dir():
            raise ValueError("Choose a BIDS folder or a NeuroSett cohort CSV/TSV.")
        visits = [
            (_label(sub, "sub-"), _label(ses or "", "ses-", optional=True))
            for sub, ses in select_participants_sessions(root, None, None)
        ]
    selected_subs = {_label(label.strip(), "sub-") for label in (participants or "").split(",") if label.strip()}
    selected_ses = {_label(label.strip(), "ses-") for label in (sessions or "").split(",") if label.strip()}
    result = sorted({(sub, ses) for sub, ses in visits
                     if (not selected_subs or sub in selected_subs) and (not selected_ses or ses in selected_ses)})
    if not result:
        raise ValueError("No visits match the cohort and filters.")
    return result


def visit_ages(path, column):
    if not path:
        return {}, set()
    frame = _visit_export(path)
    if not column or column in KEYS or column not in frame.columns:
        raise ValueError("Select the age-at-scan field from the visit export.")
    raw = frame[column]
    age = pd.to_numeric(raw, errors="coerce")
    valid = np.isfinite(age) & age.ge(0)
    keys = list(frame[KEYS].itertuples(index=False, name=None))
    ages = {}
    invalid = set()
    for key, value, value_valid, text in zip(keys, age, valid, raw, strict=True):
        if value_valid:
            if key in ages and ages[key] != value:
                invalid.add(key)
            ages[key] = float(value)
        elif text.lower() not in MISSING:
            invalid.add(key)
    return ages, invalid


def _study_paths(root, kind):
    if kind not in KINDS or not root:
        raise ValueError("Choose a derivative folder or table and a measurement type.")
    path = Path(root).expanduser().resolve()
    if kind == "roi":
        return find_roi_tables(str(path))
    if path.is_file():
        return [str(path)]
    if not path.is_dir():
        raise ValueError(f"Derivative folder does not exist: {path}")
    pattern = "*_desc-alongtractAligned_profiles.tsv" if kind == "profile" else "*_desc-tractometry_stats.tsv"
    return [str(item.resolve()) for item in sorted(path.rglob(pattern))
            if item.is_file() and not any(part.startswith(".") for part in item.relative_to(path).parts)]


def study_measurements(root, kind):
    frames = []
    for path in _study_paths(root, kind):
        if kind == "roi":
            frame = read_roi_tables([path]).copy()
        else:
            frame = read_tract_table(path)
            if ("node" in frame) != (kind == "profile"):
                raise ValueError("Choose a table for the selected measurement type.")
            if kind == "profile":
                metadata = json.loads(Path(path).with_suffix(".json").read_text())
                endpoints = metadata.get("EndpointOrientation")
                count = metadata.get("NodeCount")
                if (not isinstance(endpoints, dict) or type(count) is not int or count < 2
                        or frame["node"].ge(count).any()):
                    raise ValueError(f"{Path(path).name}: endpoint alignment and node count are required.")
                labels = {}
                for bundle in frame["tract"].unique():
                    entry = endpoints.get(bundle) or {}
                    start, end = entry.get("start"), entry.get("end")
                    if not all(isinstance(label, str) and label.strip() for label in (start, end)) or start.strip() == end.strip():
                        raise ValueError(f"{Path(path).name}: {bundle} needs distinct start and end labels.")
                    labels[bundle] = (start.strip(), end.strip(), count)
                frame[["tract_start", "tract_end", "node_count"]] = pd.DataFrame(frame["tract"].map(labels).tolist(), index=frame.index)
            entities = get_entities_from_path(path)
            if not entities.get("sub"):
                raise ValueError("Bundle statistics need a participant label in the BIDS filename.")
            frame = frame.rename(columns={"tract": "roi_name"}).assign(
                participant_id=entities["sub"], session_id=entities.get("ses", ""),
                source="Tractometry", roi_id="", model="Bundle statistics",
                **{key: entities.get(key) or "" for key in STRATA},
            )
            if kind == "profile":
                frame["source"] = frame.apply(
                    lambda row: json.dumps([row["tract_start"], row["tract_end"], row["node_count"]], ensure_ascii=False),
                    axis=1,
                )
        frame["derivative_file"] = path
        frames.append(frame)
    if not frames:
        raise ValueError("No matching derivative tables were found.")
    return pd.concat(frames, ignore_index=True)


def study_series(root, kind):
    options = series_options(study_measurements(root, kind))
    if kind == "profile":
        for option in options:
            source = json.loads(option["value"])[0]
            start, end, nodes = json.loads(source)
            option["label"] = option["label"].replace(source, f"{start} → {end} ({nodes} nodes)", 1)
    return options


def study_manifest(visits, frame, measurement, statistic, age_path=None, age_column=None, age_unit="months"):
    if not measurement or statistic not in {"mean", "median"} or age_unit not in AGE_UNITS:
        raise ValueError("Choose a measurement, statistic, and age unit.")
    values = json.loads(measurement)
    if not isinstance(values, list) or len(values) != len(SERIES):
        raise ValueError("Select a measurement from the derivative tables.")
    subset = frame.loc[np.logical_and.reduce([frame[k].eq(v) for k, v in zip(SERIES, values, strict=False)])].copy()
    if subset.empty:
        raise ValueError("The measurement is absent from the current derivative source. Reload measurements.")
    if statistic not in subset:
        raise ValueError("This statistic is unavailable for the selected measurement.")
    subset["value"] = pd.to_numeric(subset[statistic], errors="coerce")
    grouped = {key: group for key, group in subset.groupby(KEYS)}
    ages, bad_ages = visit_ages(age_path, age_column)
    by_node = "node" in frame.columns
    comparable_profiles = set()
    if by_node:
        valid_series = np.logical_and.reduce([frame[key].eq(value) for key, value in zip(SERIES[1:], values[1:], strict=False)])
        comparable_profiles = set(frame.loc[valid_series, KEYS].itertuples(index=False, name=None))
    rows = []
    for sub, ses in visits:
        key = sub, ses
        matches = grouped.get(key)
        files = sorted(set(matches["derivative_file"])) if matches is not None else []
        age = None if key in bad_ages else ages.get(key)
        problems = []
        ambiguous = matches is not None and (
            len(files) != 1 or (matches["node"].duplicated().any() if by_node else len(matches) != 1)
        )
        if matches is None:
            problems.append("different endpoint order or node count" if key in comparable_profiles else "missing derivative measurement")
        elif ambiguous:
            problems.append("multiple matching derivative rows")
        elif not np.isfinite(matches["value"]).any():
            problems.append("invalid derivative value")
        if age_path and age is None:
            problems.append("conflicting or invalid age" if key in bad_ages else "missing age")
        record = {
            "participant_id": f"sub-{sub}", "session_id": f"ses-{ses}" if ses else "n/a",
            "status": "excluded" if problems else "included", "reason": "; ".join(problems),
            "age": age, "age_unit": age_unit if age_path else "", "statistic": statistic,
            **dict(zip(SERIES, values, strict=False)), "derivative_file": "; ".join(files),
        }
        if by_node:
            record.update(zip(("tract_start", "tract_end", "node_count"), json.loads(values[0]), strict=False))
        if matches is None or ambiguous:
            rows.append({**record, "value": None, **({"node": None} if by_node else {})})
            continue
        for _, match in matches.iterrows():
            valid = np.isfinite(match["value"])
            row = {**record, "value": float(match["value"]) if valid else None}
            if by_node:
                row["node"] = int(match["node"])
            if not valid and not problems:
                row.update(status="excluded", reason="invalid derivative value")
            rows.append(row)
    return rows


_LONGITUDINAL_R = r'''# qNeuro descriptive longitudinal plot for one selected measure.
# Cohort points are means of participant means within fixed age bins.
args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args)) args[[1]] else "study-inputs.tsv"
result_dir <- Sys.getenv("QNEURO_ANALYSIS_OUTPUT", unset = ".")
rows <- read.delim(input, colClasses = c(participant_id = "character"),
                   na.strings = c("n/a", ""), check.names = FALSE)
rows <- rows[rows$status == "included" & is.finite(rows$age) & is.finite(rows$value), ]
if (nrow(rows) == 0) stop("No included visits with valid age and measurement.")
if (length(unique(rows$age_unit)) != 1L) stop("Use a single age unit.")
age_unit <- rows$age_unit[[1]]
plot_title <- paste(rows$roi_name[[1]], rows$model[[1]], rows$metric[[1]])
bin_width <- 3
rows <- rows[order(rows$participant_id, rows$age), ]
rows$age_bin <- floor(rows$age / bin_width)
person_bin <- aggregate(value ~ participant_id + age_bin, rows, mean)
summary <- aggregate(value ~ age_bin, person_bin, mean)
names(summary)[2] <- "mean"
summary$n_participants <- as.integer(table(person_bin$age_bin)[as.character(summary$age_bin)])
summary$age_start <- summary$age_bin * bin_width
summary$age_end <- summary$age_start + bin_width
summary$age_midpoint <- summary$age_start + bin_width / 2
summary$age_unit <- age_unit
write.table(summary, file.path(result_dir, "age-bin-summary.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
png(file.path(result_dir, "longitudinal.png"), width = 7.2, height = 4.4,
    units = "in", res = 300)
plot(rows$age, rows$value, type = "n",
     xlim = range(c(rows$age, summary$age_midpoint)),
     xlab = paste0("Age at scan (", age_unit, ")"),
     ylab = paste(rows$statistic[[1]], rows$metric[[1]]), main = plot_title)
for (visits in split(rows, rows$participant_id)) {
    lines(visits$age, visits$value, type = "o", col = "#7d9aa5", pch = 16, cex = 0.7)
}
points(summary$age_midpoint, summary$mean, col = "#147c69", pch = 18, cex = 1.35)
legend("topleft", c("Individual visits", "Age-bin mean"), pch = c(16, 18),
       col = c("#7d9aa5", "#147c69"), bty = "n")
invisible(dev.off())
'''

def longitudinal_script(path="study-inputs.tsv", bin_width=3):
    width = float(bin_width)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Choose a positive age-bin width.")
    return _LONGITUDINAL_R.replace('else "study-inputs.tsv"', 'else ' + json.dumps(str(path), ensure_ascii=False), 1).replace(
        "bin_width <- 3", f"bin_width <- {width}", 1
    )


_PROFILE_R = r'''# Descriptive cohort tract profile with equal weight per participant.
args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args)) args[[1]] else "study-inputs.tsv"
result_dir <- Sys.getenv("QNEURO_ANALYSIS_OUTPUT", unset = ".")
rows <- read.delim(input, colClasses = c(participant_id = "character"),
                   na.strings = c("n/a", ""), check.names = FALSE)
rows <- rows[rows$status == "included" & is.finite(rows$node) & is.finite(rows$value), ]
if (!nrow(rows)) stop("No included tract-profile nodes.")
participant_nodes <- aggregate(value ~ participant_id + node, rows, mean)
summary <- aggregate(value ~ node, participant_nodes, mean)
names(summary)[2] <- "mean"
summary$n_participants <- as.integer(table(participant_nodes$node)[as.character(summary$node)])
summary$tract_start <- rows$tract_start[[1]]
summary$tract_end <- rows$tract_end[[1]]
write.table(summary, file.path(result_dir, "cohort-profile.tsv"), sep = "\t",
            quote = FALSE, row.names = FALSE)
nodes <- seq(0, rows$node_count[[1]] - 1)
values <- summary$mean[match(nodes, summary$node)]
png(file.path(result_dir, "cohort-profile.png"), width = 7.2, height = 4.4,
    units = "in", res = 300)
plot(nodes, values, col = "#147c69", type = "o", pch = 16,
     xlab = paste("Tract node:", rows$tract_start[[1]], "to", rows$tract_end[[1]]),
     ylab = paste(rows$statistic[[1]], rows$metric[[1]]), main = rows$roi_name[[1]])
invisible(dev.off())
'''

def cohort_profile_script(path):
    return _PROFILE_R.replace('else "study-inputs.tsv"', 'else ' + json.dumps(str(path), ensure_ascii=False), 1)
