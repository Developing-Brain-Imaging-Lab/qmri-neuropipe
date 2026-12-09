"""Tabular derivatives and their metadata."""

import hashlib
import json
from pathlib import Path
import re

from ..core.utils import staged_output
from .bids import build_bids_name


ROI_COLUMNS = {
    "source": "Atlas or segmentation used to define the region.",
    "subject": "Participant label.",
    "session": "Session label.",
    "roi_id": "Region identifier from the atlas or segmentation.",
    "roi_name": "Region name.",
    "model": "Model that produced the source measurement.",
    "metric": "Measurement summarized in this row.",
    "mean": "Mean in the units of the source measurement.",
    "median": "Median in the units of the source measurement.",
    "std": "Standard deviation in the units of the source measurement.",
    "count": "Number of voxel samples included in the region summary.",
}


def roi_stats_path(directory: Path, entities: dict, label: str) -> Path:
    """Preserve source entities and map custom descriptions to distinct BIDS labels."""
    return directory / build_bids_name(
        {**entities, "desc": derivative_label(label)}, suffix="stats", extension=".tsv"
    )


def derivative_label(label: str) -> str:
    """Convert punctuation-bearing custom labels without conflating similar names."""
    description = re.sub(r"[^A-Za-z0-9]", "", label)
    if description != label or not description:
        digest = hashlib.sha256(label.encode()).hexdigest()[:10]
        description = f"{description or 'roi'}{digest}"
    return description


def write_roi_stats(table, path: Path, description: str, *, float_format=None) -> None:
    """Write a statistics table with a matching column-description sidecar."""
    write_derivative_table(table, path, description, ROI_COLUMNS, float_format=float_format)


def write_derivative_table(table, path: Path, description: str, columns: dict, *, float_format=None) -> None:
    """Write tabular derivatives using BIDS missing-value and sidecar conventions."""
    metadata = {"Description": description}
    metadata.update({
        column: {"Description": columns[column]}
        for column in table.columns if column in columns
    })
    with staged_output(path.with_suffix(".json")) as staged:
        staged.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    with staged_output(path) as staged:
        table.to_csv(staged, sep="\t", index=False, na_rep="n/a", float_format=float_format)
