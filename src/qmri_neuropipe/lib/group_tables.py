"""
Group-level tables of ROI measurements from every subject's derivatives.

The pipelines write one ROI table per subject/session and source
(``*_desc-<source>_stats.tsv``: DTI/DKI/NODDI/DESPOT metrics in atlas ROIs,
FreeSurfer and FSL volumes). ``build_group_tables`` gathers them into:

``group/roi_stats_long.csv``
    Tidy table, one value per row: participant_id, session_id, datatype,
    source, roi_id, roi_name, model, metric, statistic, value, plus the BIDS
    strata (acq, run, ...) and the file each row came from.
``group/roi_stats_wide_<statistic>.csv``
    One row per participant/session and one column per
    ``datatype:source:model:metric:roi``, ready for R or SPSS. Demographics
    from ``participants.tsv`` / ``sessions.tsv`` are joined when found.
``group/roi_stats_long.json``
    Column descriptions, the input files with their size and modification
    time, and the qmri-neuropipe version.

Unlike the study tracker workbook, this reads the per-subject tables (the
source of truth) and needs no lock, so it is safe to run while subjects are
still processing and gives the same result however often it runs. Tables are
read in parallel threads; reading a few thousand small TSVs takes seconds.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

from ..io.bids import get_entities_from_path
from ..io.derivative_tables import ROI_COLUMNS, derivative_label

logger = logging.getLogger(__name__)

STATISTICS = ("mean", "median", "std", "count")
STRATA = ("task", "acq", "rec", "dir", "run", "space")
KEYS = ("participant_id", "session_id")
COMBINED_DESC = "roiStats"
LONG_COLUMNS = (
    *KEYS, "datatype", "source", "roi_id", "roi_name", "model", "metric",
    *STRATA, "statistic", "value", "derivative_file",
)
COLUMN_DESCRIPTIONS = {
    "participant_id": "Participant label without the sub- prefix.",
    "session_id": "Session label without the ses- prefix (empty when the dataset has no sessions).",
    "datatype": "Derivative folder the table came from (anat, dwi, relax, ...).",
    "source": ROI_COLUMNS["source"],
    "roi_id": ROI_COLUMNS["roi_id"],
    "roi_name": ROI_COLUMNS["roi_name"],
    "model": ROI_COLUMNS["model"],
    "metric": ROI_COLUMNS["metric"],
    "statistic": "Summary statistic: mean, median, std or count.",
    "value": "Value of the statistic in the units of the source measurement.",
    "derivative_file": "ROI table this row came from, relative to the derivatives folder.",
    **{key: f"BIDS {key} entity of the source data." for key in STRATA},
}
_MISSING = {"", "n/a", "na", "nan"}


@dataclass
class GroupTables:
    long: pd.DataFrame
    paths: dict[str, Path] = field(default_factory=dict)
    skipped: list[str] = field(default_factory=list)


def _label(value: str, prefix: str) -> str:
    value = str(value).strip()
    return "" if value.lower() in _MISSING else value.removeprefix(prefix)


def find_roi_tables(derivatives: Path) -> list[Path]:
    """
    ROI tables under ``derivatives/sub-*``.

    Where a folder has a combined ``desc-roiStats`` table, the per-source
    tables it already contains are left out so no value is counted twice.
    """
    derivatives = Path(derivatives)
    tables = sorted(
        path for subject in sorted(derivatives.glob("sub-*")) if subject.is_dir()
        for path in subject.rglob("*_stats.tsv")
        if path.is_file() and not any(
            part.startswith(".") or part in {"log", "logs"}
            for part in path.relative_to(derivatives).parts[:-1]
        )
    )
    combined_sources: dict[Path, set[str]] = {}
    for path in tables:
        if get_entities_from_path(path).get("desc") == COMBINED_DESC:
            try:
                sources = pd.read_csv(path, sep="\t", usecols=["source"], dtype=str)["source"]
            except (ValueError, OSError):
                continue
            combined_sources.setdefault(path.parent, set()).update(
                derivative_label(s) for s in sources.dropna().unique()
            )
    selected = []
    for path in tables:
        desc = get_entities_from_path(path).get("desc")
        if desc != COMBINED_DESC and desc in combined_sources.get(path.parent, set()):
            continue
        selected.append(path)
    return selected


def read_roi_table(path: Path, derivatives: Path) -> pd.DataFrame:
    """Read one ROI table into tidy long rows (raises ``ValueError`` if it is not one)."""
    frame = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    if not {"roi_name", "model", "metric"}.issubset(frame) or not set(STATISTICS).intersection(frame):
        raise ValueError("not an ROI table (needs roi_name, model, metric and a statistic)")
    entities = get_entities_from_path(path)
    relative = path.relative_to(derivatives)
    subject = entities.get("sub") or next(
        (p.removeprefix("sub-") for p in relative.parts if p.startswith("sub-")), ""
    )
    session = entities.get("ses") or next(
        (p.removeprefix("ses-") for p in relative.parts if p.startswith("ses-")), ""
    )
    frame["participant_id"] = (
        frame.get("subject", pd.Series(subject, index=frame.index)).map(lambda v: _label(v, "sub-"))
        .replace("", subject)
    )
    frame["session_id"] = (
        frame.get("session", pd.Series(session, index=frame.index)).map(lambda v: _label(v, "ses-"))
        .replace("", session)
    )
    if "source" not in frame:
        frame["source"] = entities.get("desc") or path.stem
    if "roi_id" not in frame:
        frame["roi_id"] = ""
    for key in STRATA:
        frame[key] = frame[key] if key in frame else (entities.get(key) or "")
    datatypes = [p for p in relative.parts[:-1] if not p.startswith(("sub-", "ses-"))]
    frame["datatype"] = datatypes[0] if datatypes else ""
    frame["derivative_file"] = relative.as_posix()

    statistics = [s for s in STATISTICS if s in frame]
    id_columns = [c for c in LONG_COLUMNS if c not in {"statistic", "value"}]
    long = frame[id_columns + statistics].melt(
        id_vars=id_columns, value_vars=statistics, var_name="statistic", value_name="value",
    )
    long["value"] = pd.to_numeric(long["value"].replace(list(_MISSING), pd.NA), errors="coerce")
    return long[list(LONG_COLUMNS)]


def _wide(long: pd.DataFrame, statistic: str) -> pd.DataFrame:
    rows = long[long["statistic"] == statistic]
    if rows.empty:
        return pd.DataFrame(columns=list(KEYS))
    strata = rows[list(STRATA)].apply(
        lambda r: "_".join(f"{k}-{v}" for k, v in zip(STRATA, r, strict=True) if v), axis=1,
    )
    column = (
        rows["datatype"] + ":" + rows["source"] + ":" + rows["model"] + ":" + rows["metric"]
        + ":" + rows["roi_name"] + strata.map(lambda s: f":{s}" if s else "")
    )
    wide = rows.assign(column=column).pivot_table(
        index=list(KEYS), columns="column", values="value", aggfunc="first",
    )
    wide.columns.name = None
    return wide.reset_index()


def _demographics(bids_dir: Path | None) -> pd.DataFrame | None:
    """participants.tsv joined with every sessions.tsv, keyed like the ROI tables."""
    if not bids_dir:
        return None
    bids_dir = Path(bids_dir)
    participants = bids_dir / "participants.tsv"
    frame = None
    if participants.is_file():
        frame = pd.read_csv(participants, sep="\t", dtype=str, keep_default_na=False)
        if "participant_id" not in frame:
            frame = None
        else:
            frame["participant_id"] = frame["participant_id"].map(lambda v: _label(v, "sub-"))
    sessions = []
    for path in sorted(bids_dir.glob("sub-*/sub-*_sessions.tsv")):
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
        if "session_id" in table:
            table["session_id"] = table["session_id"].map(lambda v: _label(v, "ses-"))
            table.insert(0, "participant_id", path.parent.name.removeprefix("sub-"))
            sessions.append(table)
    if sessions:
        session_frame = pd.concat(sessions, ignore_index=True)
        frame = session_frame if frame is None else session_frame.merge(frame, on="participant_id", how="left")
    return frame


def build_group_tables(
    derivatives: Path,
    *,
    output_dir: Path | None = None,
    bids_dir: Path | None = None,
    statistics: Iterable[str] = ("mean",),
    jobs: int = 8,
) -> GroupTables:
    """
    Gather every subject's ROI tables into tidy group tables.

    Args:
        derivatives: The qmri-neuropipe derivatives folder (holds ``sub-*``).
        output_dir: Where to write; defaults to ``<derivatives>/group``.
        bids_dir: Raw BIDS folder for ``participants.tsv``/``sessions.tsv``.
        statistics: One wide table is written for each.
        jobs: Threads used to read the tables.
    """
    derivatives = Path(derivatives).expanduser().resolve()
    output_dir = Path(output_dir) if output_dir else derivatives / "group"
    tables = find_roi_tables(derivatives)

    def read(path: Path):
        try:
            return path, read_roi_table(path, derivatives), None
        except (OSError, ValueError, KeyError) as exc:
            return path, None, str(exc)

    frames, skipped = [], []
    with ThreadPoolExecutor(max_workers=max(1, int(jobs))) as pool:
        for path, frame, error in pool.map(read, tables):
            if frame is None:
                logger.debug("Skipped %s: %s", path, error)
                skipped.append(f"{path.relative_to(derivatives)}: {error}")
            elif not frame.empty:
                frames.append(frame)

    long = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(LONG_COLUMNS))
    )
    long = long.sort_values(
        [*KEYS, "datatype", "source", "model", "metric", "roi_name", "statistic"], kind="stable",
    ).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    paths["long"] = output_dir / "roi_stats_long.csv"
    long.to_csv(paths["long"], index=False)

    demographics = _demographics(bids_dir)
    for statistic in dict.fromkeys(statistics):
        wide = _wide(long, statistic)
        if demographics is not None and not wide.empty:
            on = [k for k in KEYS if k in demographics]
            wide = demographics.merge(wide, on=on, how="right")
        paths[f"wide_{statistic}"] = output_dir / f"roi_stats_wide_{statistic}.csv"
        wide.to_csv(paths[f"wide_{statistic}"], index=False)

    from qmri_neuropipe import __version__

    sources = []
    for path in tables:
        stat = path.stat()
        sources.append({
            "path": path.relative_to(derivatives).as_posix(),
            "size_bytes": stat.st_size,
            "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
        })
    metadata = {
        "Description": "Tidy ROI statistics gathered from every subject/session ROI table.",
        "GeneratedBy": {"Name": "qmri-neuropipe", "Version": __version__},
        "Generated": datetime.now().isoformat(timespec="seconds"),
        "Columns": {c: {"Description": COLUMN_DESCRIPTIONS[c]} for c in LONG_COLUMNS},
        "Sources": sources,
        "Skipped": skipped,
    }
    paths["metadata"] = output_dir / "roi_stats_long.json"
    paths["metadata"].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return GroupTables(long=long, paths=paths, skipped=skipped)
