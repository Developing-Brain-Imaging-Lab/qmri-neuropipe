"""
Provenance for every output file of one subject/session.

After each subject run the pipeline updates one manifest,
``provenance/sub-01_ses-01_provenance.json`` at the derivatives root, that maps every output file
to the run that wrote it::

    {
      "subject": "01", "session": "01",
      "outputs":        {"anat/sub-01_ses-01_desc-preproc_T1w.nii.gz":
                          {"sha256": "...", "size_bytes": 1234,
                           "modified": "...", "run_id": "20261220-...", ...}},
      "model_outputs":  {...same, for files under models_dir...},
      "runs":           {"20261220-...": {"pipeline": ..., "config_sha256": ...,
                          "code": ..., "container": ..., "software": ...,
                          "inputs": [{"path": ..., "sha256": ...}], ...}}
    }

One manifest per subject/session (rather than one file beside every output)
keeps the derivative tree free of thousands of extra files and leaves the
existing BIDS sidecars untouched, so nothing the resume logic reads changes.

Files are re-hashed only when their size or modification time changed. A
file that was already on disk before provenance was recorded gets
``"run_id": null``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from .provenance import CHECKSUM_ALGORITHM, sha256_file, write_json_atomic

logger = logging.getLogger(__name__)

MANIFEST_VERSION = 1
# Folders under a subject directory that hold logs, not outputs.
_SKIPPED_DIRS = {"log", "logs"}
# Seconds of slack when comparing file times with the run start.
_MTIME_SLACK = 1.0


def _iter_files(root: Path, skip: set[Path]) -> Iterator[Path]:
    """Yield regular files under ``root``, skipping log folders and hidden entries."""
    if not root.is_dir():
        return
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            name for name in dirnames
            if not name.startswith(".") and name not in _SKIPPED_DIRS
        )
        for name in sorted(filenames):
            path = Path(directory) / name
            if name.startswith(".") or path in skip or not path.is_file():
                continue
            yield path


def _file_record(path: Path, previous: dict | None, *, checksums: bool) -> dict[str, Any]:
    stat = path.stat()
    record = {
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
    }
    unchanged = bool(previous) and all(previous.get(k) == record[k] for k in ("size_bytes", "mtime_ns"))
    if unchanged and previous.get("sha256"):
        record["sha256"] = previous["sha256"]
    elif checksums:
        try:
            record["sha256"] = sha256_file(path)
        except OSError as exc:
            logger.warning("Could not checksum %s: %s", path, exc)
    if "sha256" in record:
        record["checksum_algorithm"] = CHECKSUM_ALGORITHM
    return record


def input_records(paths: Iterable[Path], root: Path, *, checksums: bool = True) -> list[dict[str, Any]]:
    """Describe raw input files (path relative to ``root``, size, SHA-256)."""
    records = []
    for path in sorted(set(map(Path, paths))):
        if not path.is_file():
            continue
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError:
            relative = str(path)
        entry: dict[str, Any] = {"path": relative, "size_bytes": path.stat().st_size}
        if checksums:
            try:
                entry["sha256"] = sha256_file(path)
            except OSError as exc:
                logger.warning("Could not checksum input %s: %s", path, exc)
        records.append(entry)
    return records


def subject_inputs(bids_dir: Path | None, subject: str, session: str | None) -> list[Path]:
    """Raw BIDS files of one subject/session (all datatypes)."""
    if not bids_dir:
        return []
    root = Path(bids_dir) / f"sub-{subject}"
    if session:
        root /= f"ses-{session}"
    return list(_iter_files(root, set()))


def _update_section(
    previous: dict[str, dict],
    root: Path | None,
    base: Path | None,
    *,
    run_id: str,
    since: float,
    skip: set[Path],
    checksums: bool,
) -> dict[str, dict]:
    if root is None or base is None or not root.is_dir():
        return {key: value for key, value in previous.items() if base and (base / key).is_file()}
    section: dict[str, dict] = {}
    for path in _iter_files(root, skip):
        key = path.relative_to(base).as_posix()
        old = previous.get(key)
        record = _file_record(path, old, checksums=checksums)
        written_now = record["mtime_ns"] / 1e9 >= since - _MTIME_SLACK
        if written_now:
            record["run_id"] = run_id
        else:
            record["run_id"] = (old or {}).get("run_id")
        section[key] = record
    return section


def update_outputs_manifest(
    manifest_path: Path,
    *,
    subject: str,
    session: str | None,
    output_root: Path,
    output_base: Path,
    run_id: str,
    run_record: dict[str, Any],
    started: datetime,
    model_root: Path | None = None,
    model_base: Path | None = None,
    checksums: bool = True,
) -> Path:
    """
    Merge this run's outputs into the subject/session manifest.

    ``output_root``/``model_root`` are the subject folders to scan; keys are
    paths relative to ``output_base``/``model_base`` (the derivative roots).
    Entries for files that no longer exist are dropped, and so are runs that
    no remaining file points to.
    """
    manifest_path = Path(manifest_path)
    try:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(previous, dict):
            previous = {}
    except (OSError, ValueError):
        previous = {}

    since = started.timestamp()
    skip = {manifest_path}
    outputs = _update_section(
        previous.get("outputs", {}), output_root, output_base,
        run_id=run_id, since=since, skip=skip, checksums=checksums,
    )
    model_outputs: dict[str, dict] = {}
    if model_root is not None and Path(model_root).resolve() != Path(output_root).resolve():
        model_outputs = _update_section(
            previous.get("model_outputs", {}), model_root, model_base,
            run_id=run_id, since=since, skip=skip, checksums=checksums,
        )

    runs = dict(previous.get("runs", {}))
    runs[run_id] = run_record
    used = {entry.get("run_id") for entry in (*outputs.values(), *model_outputs.values())}
    runs = {key: value for key, value in runs.items() if key in used or key == run_id}

    manifest = {
        "ManifestVersion": MANIFEST_VERSION,
        "subject": subject,
        "session": session,
        "updated": datetime.now().isoformat(timespec="seconds"),
        "outputs": outputs,
        "model_outputs": model_outputs,
        "runs": runs,
    }
    return write_json_atomic(manifest_path, manifest)
