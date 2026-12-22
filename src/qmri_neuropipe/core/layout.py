"""
Where reports, logs and provenance records go in a derivatives folder.

The layout follows the common BIDS-Apps convention (fMRIPrep, QSIPrep):

    <output_dir>/
    ├── reports/
    │   ├── sub-01_ses-01.html                  per-subject/session report
    │   └── sub-01_ses-01_report-data.json      data the report is rebuilt from
    ├── provenance/
    │   └── sub-01_ses-01_provenance.json       latest record for every output
    ├── log/<run_id>/
    │   ├── <pipeline>.log                      run-level log
    │   ├── sub-01_ses-01_<pipeline>.log        subject/session log
    │   └── sub-01_ses-01_<pipeline>_provenance.json
    └── sub-01/ses-01/                          imaging derivatives only

Reports, provenance and logs never go inside the subject folders. With ``log_dir`` set
(``--log-dir``), the ``log/`` tree moves to ``<log_dir>/<run_id>/``. Subject
logs keep ``sub-``/``ses-`` in their file names, so logs from many subjects
share one folder per run.

All path logic for these files lives here so the pipelines, the CLI and the
viewers agree on one layout.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

RUN_ID_ENV = "QMRI_RUN_ID"
LOG_DIRNAME = "log"
REPORTS_DIRNAME = "reports"
PROVENANCE_DIRNAME = "provenance"
REPORT_DATA_SUFFIX = "_report-data.json"


def new_run_id(now: datetime | None = None) -> str:
    """Return a sortable, unique run id such as ``20261220-205816_1a2b3c4d``."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}_{uuid.uuid4().hex[:8]}"


def current_run_id() -> str:
    """
    Return this run's id, creating it once per run.

    The id is kept in ``QMRI_RUN_ID`` so parallel workers, which inherit the
    environment, write their logs into the same run folder.
    """
    run_id = os.environ.get(RUN_ID_ENV)
    if not run_id:
        run_id = new_run_id()
        os.environ[RUN_ID_ENV] = run_id
    return run_id


def subject_prefix(subject: str, session: str | None = None) -> str:
    """Return ``sub-<label>[_ses-<label>]``; labels may carry their prefix."""
    name = f"sub-{str(subject).removeprefix('sub-')}"
    if session:
        name += f"_ses-{str(session).removeprefix('ses-')}"
    return name


def subject_dir(output_dir: Path, subject: str, session: str | None = None) -> Path:
    """Return ``<output_dir>/sub-<label>[/ses-<label>]``."""
    path = Path(output_dir) / f"sub-{str(subject).removeprefix('sub-')}"
    if session:
        path /= f"ses-{str(session).removeprefix('ses-')}"
    return path


@dataclass(frozen=True)
class DerivativeLayout:
    """Paths for reports, logs and provenance in one derivatives folder."""

    output_dir: Path
    log_dir: Path | None = None
    run_id: str = ""

    @classmethod
    def from_config(cls, config) -> DerivativeLayout:
        """Build the layout from a ``PipelineConfig`` (``output_dir``, optional ``log_dir``)."""
        log_dir = config.get("log_dir")
        return cls(
            output_dir=Path(config.get("output_dir")),
            log_dir=Path(log_dir).expanduser() if log_dir else None,
            run_id=current_run_id(),
        )

    def report_path(self, subject: str, session: str | None = None, suffix: str = ".html") -> Path:
        """``<output_dir>/reports/sub-01_ses-01.html``."""
        return self.output_dir / REPORTS_DIRNAME / f"{subject_prefix(subject, session)}{suffix}"

    def run_log_dir(self) -> Path:
        """Folder for the run-level log: ``<log root>/<run_id>``."""
        root = self.log_dir if self.log_dir else self.output_dir / LOG_DIRNAME
        return root / self.run_id

    def run_log_file(self, pipeline: str) -> Path:
        return self.run_log_dir() / f"{pipeline}.log"

    def subject_log_dir(self, subject: str, session: str | None = None) -> Path:
        """The run's log folder (``<output_dir>/log/<run_id>`` or ``<log_dir>/<run_id>``).

        Subject logs share it with the run log; their names carry sub/ses.
        """
        return self.run_log_dir()

    def subject_log_file(self, pipeline: str, subject: str, session: str | None = None) -> Path:
        name = f"{subject_prefix(subject, session)}_{pipeline}.log"
        return self.subject_log_dir(subject, session) / name

    def outputs_manifest(self, subject: str, session: str | None = None) -> Path:
        """``<output_dir>/provenance/sub-01_ses-01_provenance.json``: every output's record."""
        return self.output_dir / PROVENANCE_DIRNAME / f"{subject_prefix(subject, session)}_provenance.json"


def report_path_for_subject_dir(directory: Path) -> Path | None:
    """
    Map ``<root>/sub-01[/ses-01]`` to ``<root>/reports/sub-01[_ses-01].html``.

    Returns ``None`` when ``directory`` is not a subject or session folder.
    """
    directory = Path(directory)
    if directory.name.startswith("ses-") and directory.parent.name.startswith("sub-"):
        return directory.parent.parent / REPORTS_DIRNAME / f"{directory.parent.name}_{directory.name}.html"
    if directory.name.startswith("sub-"):
        return directory.parent / REPORTS_DIRNAME / f"{directory.name}.html"
    return None


def report_data_path(report_path: Path) -> Path:
    """``reports/sub-01_ses-01.html`` -> ``reports/sub-01_ses-01_report-data.json``."""
    report_path = Path(report_path)
    return report_path.with_name(f"{report_path.stem}{REPORT_DATA_SUFFIX}")


def report_data_candidates(directory: Path) -> list[Path]:
    """
    Where a subject/session folder's report data may be, newest layout first.

    ``reports/<prefix>_report-data.json``, then the older
    ``<subject dir>/report_data.json``.
    """
    directory = Path(directory)
    candidates = []
    report = report_path_for_subject_dir(directory)
    if report is not None:
        candidates.append(report_data_path(report))
    candidates.append(directory / "report_data.json")
    return candidates
