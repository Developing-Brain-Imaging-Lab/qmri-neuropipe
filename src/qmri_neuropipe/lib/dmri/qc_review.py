"""Persist and validate acquisition-specific decisions for an infQC rerun."""

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from ...io.bids import get_entities_from_path


@dataclass(frozen=True)
class VolumeScore:
    index: int
    b_value: float
    score: float


def read_infqc(path):
    """Read scores in acquisition order, retaining the original zero-based indices."""
    volumes = []
    thresholds = set()
    with Path(path).expanduser().open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"volume_index", "b_value", "artifact_score", "threshold"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Expected a qNeuro infQC TSV with volume_index, b_value, artifact_score, and threshold.")
        for line, row in enumerate(reader, start=2):
            try:
                volume = VolumeScore(int(row["volume_index"]), float(row["b_value"]), float(row["artifact_score"]))
                threshold = float(row["threshold"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid infQC value on line {line}.") from exc
            if volume.index < 0 or not math.isfinite(volume.b_value) or volume.b_value < 0 or not (
                0 <= volume.score <= 1 and 0 <= threshold <= 1
            ):
                raise ValueError(f"Invalid infQC value on line {line}.")
            volumes.append(volume)
            thresholds.add(threshold)
    if not volumes or len(thresholds) != 1 or len({volume.index for volume in volumes}) != len(volumes):
        raise ValueError("Expected unique volume indices and one recorded threshold in the infQC TSV.")
    return sorted(volumes, key=lambda volume: volume.index), thresholds.pop()


def file_signature(path):
    path = Path(path)
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def exclusion_indices(volumes, threshold, remove, decisions):
    """Combine configured automatic removal with explicit reviewer decisions."""
    by_index = {}
    valid_indices = {row.index for row in volumes}
    if not isinstance(decisions, list) or not decisions:
        raise ValueError("Record at least one QC decision.")
    for entry in decisions:
        if not isinstance(entry, dict):
            raise ValueError("Invalid QC decision.")
        index, action, reason = (entry.get(key) for key in ("index", "action", "reason"))
        if (type(index) is not int or index not in valid_indices or index in by_index
                or action not in ("keep", "exclude") or not isinstance(reason, str) or not reason.strip()):
            raise ValueError("Each QC decision needs a unique original volume, Keep or Exclude, and a reason.")
        by_index[index] = action
    excluded = [
        row.index for row in volumes
        if by_index.get(row.index, "exclude" if remove and row.score > threshold else "keep") == "exclude"
    ]
    if not any(row.b_value < 50 and row.index not in excluded for row in volumes):
        raise ValueError("QC decisions would leave no b=0 volumes.")
    return excluded


def _report_snapshot(report):
    report = Path(report).expanduser().resolve()
    signature = file_signature(report)
    metadata = json.loads(report.with_suffix(".json").read_text())
    baseline = metadata["inputs"]
    volumes, threshold = read_infqc(report)
    if (metadata["report"] != signature or file_signature(report) != signature
            or baseline["threshold"] != threshold or type(baseline["remove"]) is not bool
            or [row.index for row in volumes] != list(range(len(volumes)))):
        raise ValueError("The infQC report does not match its provenance.")
    return signature, baseline, volumes, threshold


REVIEW_VERSION = 2
SUPPORTED_REVIEW_VERSIONS = (1, 2)


def save_review(report, subject, session, decisions, expected_report=None, *, reviewer, created_at=None):
    """Save QC decisions as a version-2 record with the reviewer's name and time (UTC).

    Every save writes a new file: the reviewer and time are part of the
    record, and the file name carries a digest of the record.
    """
    reviewer = (reviewer or "").strip() if isinstance(reviewer, str) else ""
    if not reviewer:
        raise ValueError("Enter your name as reviewer.")
    signature, baseline, volumes, threshold = _report_snapshot(report)
    if expected_report is not None and signature != expected_report:
        raise ValueError("Reload the infQC report before saving decisions.")
    if "review_id" in baseline:
        raise ValueError("Open the original infQC report to revise these decisions.")
    source = get_entities_from_path(baseline["inputs"]["img"][0])
    if (source.get("sub"), source.get("ses")) != (subject, session):
        raise ValueError("The report belongs to a different participant or session.")
    excluded = exclusion_indices(volumes, threshold, baseline["remove"], decisions)
    record = {
        "version": REVIEW_VERSION, "subject": subject, "session": session,
        "report": signature, "baseline": baseline, "decisions": decisions, "excluded": excluded,
        "reviewer": reviewer,
        "created_at": created_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    payload = json.dumps(record, sort_keys=True, indent=2) + "\n"
    path = Path(signature[0]).with_name(f"{Path(signature[0]).stem}-{_digest(payload)}_decisions.json")
    if not path.exists():
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(payload)
                stream.close()
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)
    return path


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def load_review(path):
    payload = Path(path).expanduser().read_text(encoding="utf-8")
    record = json.loads(payload)
    if record["version"] not in SUPPORTED_REVIEW_VERSIONS:
        raise ValueError("Unsupported infQC review version.")
    if record["version"] >= 2:
        for key in ("reviewer", "created_at"):
            if not isinstance(record.get(key), str) or not record[key].strip():
                raise ValueError(f"The QC review is missing its {key.replace('_', ' ')}.")
    signature, baseline, volumes, threshold = _report_snapshot(record["report"][0])
    if record["report"] != signature or record["baseline"] != baseline:
        raise ValueError("The infQC report or its provenance changed. Review the current report again.")
    for label in (record["subject"], record["session"]):
        if label is not None and (not isinstance(label, str) or not label.isascii() or not label.isalnum()):
            raise ValueError("QC reviews require alphanumeric participant and session labels.")
    if not record["subject"]:
        raise ValueError("The QC review requires a participant.")
    excluded = exclusion_indices(volumes, threshold, baseline["remove"], record["decisions"])
    if excluded != record["excluded"]:
        raise ValueError("Stored exclusions do not match the QC decisions.")
    return {**record, "id": _digest(payload), "scores": [row.score for row in volumes]}
