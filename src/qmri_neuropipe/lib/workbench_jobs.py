"""Workbench job queue: run pipeline commands one after another and keep their logs.

Each job's command, status and log are saved under
``<derivatives>/logs/workbench/`` so the history survives a Workbench restart:

    20261210-130512_sub-01_ses-02_a1b2c3.json   status record
    20261210-130512_sub-01_ses-02_a1b2c3.log    command line + combined output
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex
from threading import Condition, Thread
from typing import Optional

HISTORY_SUBDIR = Path("logs") / "workbench"
LOG_TAIL_BYTES = 64_000
CANCEL_GRACE_SECONDS = 10.0

QUEUED, RUNNING, FINISHED, FAILED, CANCELLED, INTERRUPTED = (
    "queued", "running", "finished", "failed", "cancelled", "interrupted",
)
ACTIVE = (QUEUED, RUNNING)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class Job:
    id: str
    command: list[str]
    dry_run: bool
    subject: Optional[str]
    session: Optional[str]
    history_dir: str
    stem: str
    state: str = QUEUED
    created_at: str = field(default_factory=_now)
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    exit_code: Optional[int] = None
    kind: str = "pipeline"

    @property
    def log_path(self) -> Path:
        return Path(self.history_dir) / f"{self.stem}.log"

    @property
    def record_path(self) -> Path:
        return Path(self.history_dir) / f"{self.stem}.json"

    @property
    def mode(self) -> str:
        return "Dry run" if self.dry_run else "Run"

    @property
    def participant(self) -> str:
        if not self.subject:
            return ""
        return f"sub-{self.subject}" + (f" / ses-{self.session}" if self.session else "")

    def save(self) -> None:
        """Write the status record atomically."""
        path = self.record_path
        temp = path.with_name(f".{path.name}.tmp")
        temp.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        temp.replace(path)


def _job_from_record(path: Path) -> Optional[Job]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Job(**{key: data[key] for key in Job.__dataclass_fields__ if key in data})
    except (OSError, ValueError, TypeError, KeyError):
        return None


def read_log_tail(path: Path, limit: int = LOG_TAIL_BYTES) -> str:
    try:
        with open(path, "rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


class JobQueue:
    """Run submitted commands one at a time, in order, with saved logs.

    ``submit`` never waits: the job is queued and a worker thread starts it
    when the previous job ends. ``cancel`` removes a queued job or stops the
    running one with its whole process group.
    """

    def __init__(self):
        self._cv = Condition()
        self._queue: deque[Job] = deque()
        self._jobs: dict[str, Job] = {}
        self._current: Optional[Job] = None
        self._process: Optional[subprocess.Popen] = None
        self._worker = Thread(target=self._run_forever, daemon=True, name="workbench-jobs")
        self._worker.start()

    # ------------------------------------------------------------------ #
    # Submitting and cancelling                                          #
    # ------------------------------------------------------------------ #

    def submit(self, command, *, dry_run=False, output_dir, subject=None, session=None, kind="pipeline") -> Job:
        history = Path(output_dir).expanduser() / HISTORY_SUBDIR
        history.mkdir(parents=True, exist_ok=True)
        job_id = token_hex(3)
        label = "_".join(part for part in (
            f"sub-{subject}" if subject else "", f"ses-{session}" if session else "",
        ) if part)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        args = list(command) + (["--dry-run"] if dry_run else [])
        job = Job(
            id=job_id, command=args, dry_run=dry_run, subject=subject, session=session,
            history_dir=str(history.resolve()), stem="_".join(p for p in (stamp, label, job_id) if p),
            kind=kind,
        )
        job.log_path.write_text(f"{shlex.join(args)}\n\n", encoding="utf-8")
        job.save()
        with self._cv:
            self._jobs[job.id] = job
            self._queue.append(job)
            self._cv.notify_all()
        return job

    def cancel(self, job_id: str) -> str:
        with self._cv:
            job = self._jobs.get(job_id)
            if job is None:
                return "Choose a job from this Workbench session."
            if job.state == QUEUED:
                self._queue.remove(job)
                job.state, job.ended_at = CANCELLED, _now()
                job.save()
                return f"Removed queued job {job.participant or job.id}."
            if job.state != RUNNING:
                return "That job is not running."
            job.state = CANCELLED  # the worker keeps this state when the process ends
            process = self._process
            if process is None:
                # Not started yet: the worker sees CANCELLED and skips or stops it.
                return f"Stopping job {job.participant or job.id}."
        # Stop in the background: the grace period must not block the page.
        Thread(target=_stop_group, args=(process,), daemon=True).start()
        return f"Stopping job {job.participant or job.id}."

    # ------------------------------------------------------------------ #
    # Status                                                             #
    # ------------------------------------------------------------------ #

    def jobs(self, output_dir=None) -> list[Job]:
        """This session's jobs plus saved ones under ``output_dir``, newest first.

        A saved job still marked queued or running that this Workbench does not
        own was left behind by an earlier session and is shown as interrupted.
        """
        with self._cv:
            known = {job.id: job for job in self._jobs.values()}
        if output_dir:
            history = Path(output_dir).expanduser() / HISTORY_SUBDIR
            if history.is_dir():
                for path in history.glob("*.json"):
                    job = _job_from_record(path)
                    if job is None or job.id in known:
                        continue
                    if job.state in ACTIVE:
                        job.state = INTERRUPTED
                    known[job.id] = job
        return sorted(known.values(), key=lambda job: (job.created_at, job.stem), reverse=True)

    def busy(self) -> bool:
        with self._cv:
            return self._current is not None or bool(self._queue)

    def counts(self) -> tuple[Optional[Job], int]:
        with self._cv:
            return self._current, len(self._queue)

    def find(self, job_id, output_dir=None) -> Optional[Job]:
        return next((job for job in self.jobs(output_dir) if job.id == job_id), None)

    def status_line(self) -> str:
        current, waiting = self.counts()
        if current is None:
            latest = next(iter(self.jobs()), None)
            if latest is None:
                return "Ready"
            status = _describe_end(latest)
        else:
            status = f"{current.mode} running"
        return status + (f" · {waiting} queued" if waiting else "")

    # ------------------------------------------------------------------ #
    # Worker                                                             #
    # ------------------------------------------------------------------ #

    def _run_forever(self) -> None:
        while True:
            with self._cv:
                while not self._queue:
                    self._cv.wait()
                job = self._queue.popleft()
                self._current = job
                job.state, job.started_at = RUNNING, _now()
                job.save()
            try:
                self._run(job)
            finally:
                with self._cv:
                    self._current = None
                    self._process = None
                    job.save()

    def _run(self, job: Job) -> None:
        with self._cv:
            if job.state == CANCELLED:
                job.ended_at = _now()
                return
        try:
            with open(job.log_path, "ab") as log:
                process = subprocess.Popen(
                    job.command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                with self._cv:
                    self._process = process
                    cancelled_while_starting = job.state == CANCELLED
                if cancelled_while_starting:
                    _stop_group(process)
                code = process.wait()
        except OSError as exc:
            with open(job.log_path, "a", encoding="utf-8") as log:
                log.write(f"\nCould not start the command: {exc}\n")
            code = None
        with self._cv:
            job.exit_code = code
            job.ended_at = _now()
            if job.state != CANCELLED:
                job.state = FINISHED if code == 0 else FAILED


def _describe_end(job: Job) -> str:
    if job.state == FINISHED or (job.state == FAILED and job.exit_code is not None):
        return f"{job.mode} exited with code {job.exit_code}"
    return f"{job.mode} {job.state}"


def _stop_group(process: subprocess.Popen) -> None:
    """SIGTERM the job's process group, SIGKILL after a grace period."""
    def send(sig):
        try:
            if hasattr(os, "killpg"):
                os.killpg(process.pid, sig)
            else:
                process.terminate()
        except (ProcessLookupError, PermissionError, OSError):
            pass

    send(signal.SIGTERM)
    try:
        process.wait(CANCEL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        send(getattr(signal, "SIGKILL", signal.SIGTERM))
