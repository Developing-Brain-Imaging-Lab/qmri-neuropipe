"""Categorical color tables and label geometry for the slice viewer."""

import colorsys
import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Category:
    value: int
    name: str
    color: str


def label_ids(data):
    values = np.unique(data[np.isfinite(data)])
    if not np.equal(values, np.trunc(values)).all():
        raise ValueError("Label display requires integer voxel values. Choose Continuous for this image.")
    return tuple(int(value) for value in values)


def parse_label_selection(text):
    if not (text or "").strip():
        return ()
    try:
        return tuple(sorted({int(part) for part in text.split(",")}))
    except ValueError as exc:
        raise ValueError("Enter comma-separated label IDs, such as 2, 17, 53.") from exc


def checked_color(color):
    if not re.fullmatch(r"#[\da-fA-F]{6}", color or "", flags=re.ASCII):
        raise ValueError("Enter a color as #RRGGBB.")
    return color.lower()


def label_color(value):
    if value == 0:
        return "#687684"
    rgb = colorsys.hsv_to_rgb((value * 0.61803398875) % 1, 0.65, 0.94)
    return "#" + "".join(f"{round(channel * 255):02x}" for channel in rgb)


def _rgb_string(values, scale):
    channels = [float(value) for value in values]
    if not all(0 <= value <= scale for value in channels):
        raise ValueError("Color channels are outside the table's RGB range.")
    return "#" + "".join(f"{round(value * 255 / scale):02x}" for value in channels)


@lru_cache(maxsize=16)
def _read_table(path, signature):
    categories = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        suffix = Path(path).suffix.lower()
        if suffix == ".tsv":
            reader = csv.DictReader(stream, delimiter="\t")
            if not {"index", "name"}.issubset(reader.fieldnames or []):
                raise ValueError("A segmentation TSV needs the index and name columns.")
            rows = ((row["index"], row["name"], row.get("color"), line) for line, row in enumerate(reader, 2))
        else:
            def text_rows():
                for line, raw in enumerate(stream, 1):
                    content = raw.strip()
                    if not content or content.startswith("#"):
                        continue
                    parts = content.split()
                    if len(parts) < 5:
                        raise ValueError(f"Incomplete lookup table record on line {line}.")
                    try:
                        if suffix == ".lut":
                            color = _rgb_string(parts[1:4], 1)
                            yield parts[0], " ".join(parts[4:]), color, line
                        else:
                            color = _rgb_string(parts[-4:-1], 255)
                            alpha = int(parts[-1])
                            if not 0 <= alpha <= 255 or len(parts) < 6:
                                raise ValueError("Expected ID, name, and RGBA.")
                            yield parts[0], " ".join(parts[1:-4]), color, line
                    except ValueError as exc:
                        raise ValueError(f"Invalid lookup table color on line {line}. {exc}") from exc

            rows = text_rows()
        for identifier, name, color, line in rows:
            try:
                value = int(identifier)
                if value in categories:
                    raise ValueError(f"Duplicate label ID {value}.")
                if not name or not name.strip():
                    raise ValueError("Expected a label name.")
                color = checked_color(color) if color and color.lower() != "n/a" else label_color(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid lookup table record on line {line}. {exc}") from exc
            categories[value] = Category(value, name.strip(), color)
    if not categories:
        raise ValueError("The lookup table contains no labels.")
    return categories


def read_label_table(path):
    source = Path(path).expanduser().resolve()
    if source.suffix.lower() not in {".lut", ".txt", ".tsv"}:
        raise ValueError("Choose an FSLeyes .lut, FreeSurfer .txt or BIDS .tsv lookup table.")
    stat = source.stat()
    return _read_table(source, (stat.st_mtime_ns, stat.st_size))


def region_outline(values, visible):
    """Keep inside edges, including borders between two visible labels."""
    marked = np.where(visible, values, np.nan)
    padded = np.pad(marked, 1, constant_values=np.nan)
    return visible & (
        (marked != padded[:-2, 1:-1]) | (marked != padded[2:, 1:-1])
        | (marked != padded[1:-1, :-2]) | (marked != padded[1:-1, 2:])
    )
