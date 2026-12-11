"""Shared local-parallel execution for pipeline subject/session pairs."""

from __future__ import annotations

import inspect
import json
import logging
import multiprocessing
import os
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator, Optional

from qmri_neuropipe.core.config import PipelineConfig

# Carries each attempt's scheduling details to provenance (``runtime.scheduler``).
from qmri_neuropipe.core.provenance import SCHEDULER_ENV

try:
    from rich import box
    from rich.console import Console
    from rich.layout import Layout
    from rich.live import Live
    from rich.panel import Panel
    from rich.progress import (
        BarColumn,
        Progress,
        SpinnerColumn,
        TextColumn,
        TimeRemainingColumn,
    )
    from rich.text import Text
except ImportError:  # Rich remains optional for programmatic pipeline use.
    Console = None
    Live = None


Task = tuple[str, Optional[str]]
Result = dict[str, Any]

# Seconds a timed-out worker gets after SIGTERM before SIGKILL.
TERMINATE_GRACE_SECONDS = 10.0
_POLL_SECONDS = 0.5


@dataclass(frozen=True)
class ParallelSettings:
    """``parallel:`` settings: per-subject timeout and retry count.

    ``timeout_hours`` is ``None`` (no limit) by default. ``retries`` is 0 by
    default, so a failed subject is not run again.
    """

    timeout_hours: Optional[float] = None
    retries: int = 0

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "ParallelSettings":
        timeout = config.get("parallel.timeout_hours")
        retries = config.get("parallel.retries", 0)
        if timeout is not None:
            try:
                timeout = float(timeout)
            except (TypeError, ValueError):
                raise ValueError(f"parallel.timeout_hours must be a number of hours, got {timeout!r}") from None
            if timeout <= 0:
                raise ValueError(f"parallel.timeout_hours must be greater than 0, got {timeout}")
        if retries is None:
            retries = 0
        if isinstance(retries, bool) or not isinstance(retries, int) or retries < 0:
            raise ValueError(f"parallel.retries must be a whole number 0 or more, got {retries!r}")
        return cls(timeout_hours=timeout, retries=retries)

    @property
    def max_attempts(self) -> int:
        return self.retries + 1

    @property
    def active(self) -> bool:
        return self.timeout_hours is not None or self.retries > 0


def _rebuild_worker_config(config_dict: dict[str, Any]) -> PipelineConfig:
    """Rebuild a validated config and prevent nested parallel execution."""
    config = PipelineConfig.from_dict(config_dict)
    config.set("jobs", 1)
    return config


def _construct_pipeline(pipeline_cls: type, config: PipelineConfig, logger):
    """Pass an external logger only when the pipeline constructor accepts it."""
    parameters = inspect.signature(pipeline_cls).parameters.values()
    accepts_logger = any(
        parameter.name == "logger"
        or parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters
    )
    if accepts_logger:
        return pipeline_cls(config, logger=logger)
    return pipeline_cls(config)


def _worker_logger(job_id: int, config: PipelineConfig) -> logging.Logger:
    logger = logging.getLogger(f"qmri-neuropipe.worker.{job_id}")
    logger.setLevel(getattr(logging, config.log_level, logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(name)s] %(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _flush_stream(stream) -> None:
    try:
        stream.flush()
    except (AttributeError, OSError, ValueError):
        pass


def _restore_standard_streams(
    stdout_fd: int,
    stderr_fd: int,
    original_stdout,
    original_stderr,
) -> None:
    """Restore process FDs and Python stream objects after worker capture."""
    _flush_stream(sys.stdout)
    _flush_stream(sys.stderr)
    try:
        os.dup2(stdout_fd, 1)
        os.dup2(stderr_fd, 2)
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)
        sys.stdout = original_stdout
        sys.stderr = original_stderr


@contextmanager
def redirect_worker_output(
    log_queue,
    job_id: int,
) -> Iterator[None]:
    """Capture worker stdout/stderr and restore both reliably after each task."""
    if log_queue is None:
        yield
        return

    original_stdout = sys.stdout
    original_stderr = sys.stderr
    stdout_fd = os.dup(1)
    stderr_fd = os.dup(2)
    read_fd, write_fd = os.pipe()

    def forward_output() -> None:
        try:
            with os.fdopen(read_fd, "r", errors="replace") as stream:
                for line in stream:
                    if line.strip():
                        log_queue.put(("log", job_id, line.strip()))
        except (OSError, ValueError):
            return

    forwarder = threading.Thread(target=forward_output, daemon=True)
    forwarder.start()
    try:
        _flush_stream(original_stdout)
        _flush_stream(original_stderr)
        os.dup2(write_fd, 1)
        os.dup2(write_fd, 2)
        os.close(write_fd)
        write_fd = -1
        sys.stdout = os.fdopen(1, "w", buffering=1, closefd=False)
        sys.stderr = os.fdopen(2, "w", buffering=1, closefd=False)

        if Console is not None:
            from qmri_neuropipe.core import ui

            ui.console = Console(
                force_terminal=True,
                color_system="truecolor",
                soft_wrap=True,
                legacy_windows=False,
            )
        yield
    finally:
        if write_fd >= 0:
            os.close(write_fd)
        _restore_standard_streams(
            stdout_fd,
            stderr_fd,
            original_stdout,
            original_stderr,
        )
        forwarder.join(timeout=1)


def run_pipeline_worker(
    pipeline_cls: type,
    config_dict: dict[str, Any],
    subject: str,
    session: Optional[str],
    log_queue=None,
    slot_queue=None,
    scheduler: Optional[dict[str, Any]] = None,
    job_id: int = 0,
) -> Result:
    """Process one subject/session pair in a pool worker.

    ``scheduler`` (attempt number, limits, earlier failures) is exposed to the
    pipeline through ``QMRI_SCHEDULER`` for provenance. ``job_id`` is used
    when no ``slot_queue`` hands one out.
    """
    if slot_queue is not None:
        job_id = slot_queue.get()
    previous_worker_marker = os.environ.get("QMRI_PARALLEL_WORKER")
    os.environ["QMRI_PARALLEL_WORKER"] = "1"
    previous_scheduler = os.environ.get(SCHEDULER_ENV)
    if scheduler is not None:
        os.environ[SCHEDULER_ENV] = json.dumps(scheduler)
    try:
        with redirect_worker_output(log_queue, job_id):
            config = _rebuild_worker_config(config_dict)
            gpu_ids = config.get("gpu_ids") or []
            if gpu_ids:
                os.environ["CUDA_VISIBLE_DEVICES"] = str(
                    gpu_ids[job_id % len(gpu_ids)]
                )

            logger = _worker_logger(job_id, config)
            if log_queue is not None:
                log_queue.put(
                    (
                        "info",
                        job_id,
                        (f"{subject} (ses-{session or 'N/A'})", "running"),
                    )
                )

            pipeline = _construct_pipeline(pipeline_cls, config, logger)
            if hasattr(pipeline, "_process_subject_with_subject_log"):
                pipeline._process_subject_with_subject_log(subject, session)
                result = {
                    "n_success": 1,
                    "n_failed": 0,
                    "n_skipped": 0,
                }
            else:
                result = dict(pipeline.run(pairs=[(subject, session)]))

            if log_queue is not None:
                status = "complete" if result.get("n_failed", 0) == 0 else "failed"
                log_queue.put(
                    ("info", job_id, (f"{subject} (Done)", status))
                )
            result.update({"subject": subject, "session": session})
            if result.get("n_failed", 0) and "error" not in result:
                failures = result.get("failures") or []
                result["error"] = (
                    failures[0].get("error", "Pipeline reported failure")
                    if failures
                    else "Pipeline reported failure"
                )
            return result
    except Exception as exc:
        if log_queue is not None:
            log_queue.put(
                ("info", job_id, (f"{subject} (Error)", "failed"))
            )
        return {
            "n_success": 0,
            "n_failed": 1,
            "n_skipped": 0,
            "error": str(exc),
            "subject": subject,
            "session": session,
        }
    finally:
        if previous_worker_marker is None:
            os.environ.pop("QMRI_PARALLEL_WORKER", None)
        else:
            os.environ["QMRI_PARALLEL_WORKER"] = previous_worker_marker
        if scheduler is not None:
            if previous_scheduler is None:
                os.environ.pop(SCHEDULER_ENV, None)
            else:
                os.environ[SCHEDULER_ENV] = previous_scheduler
        if slot_queue is not None:
            slot_queue.put(job_id)


class ParallelUIState:
    """Rich presentation state for the shared parallel runner."""

    _COLORS = (
        "cyan",
        "magenta",
        "yellow",
        "green",
        "blue",
        "red",
        "bright_blue",
        "bright_magenta",
        "bright_cyan",
        "bright_yellow",
        "bright_green",
        "bright_red",
    )

    def __init__(self, jobs: int, total: int, console) -> None:
        self.jobs = jobs
        self.buffers = {index: deque(maxlen=10) for index in range(jobs)}
        self.job_info = {index: "[dim]Idle[/dim]" for index in range(jobs)}
        self.job_status = {index: "idle" for index in range(jobs)}
        self.lock = threading.Lock()
        self.tasks_done = 0
        self.progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=None),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            TimeRemainingColumn(),
            console=console,
            expand=True,
        )
        self.overall_task = self.progress.add_task(
            "[bold green]Total Progress",
            total=total,
        )

    def update_event(self, event) -> None:
        if event == "STOP":
            return
        event_type, job_id, payload = event
        with self.lock:
            if event_type == "log":
                self.buffers[job_id].append(payload)
            elif event_type == "info":
                if isinstance(payload, tuple):
                    self.job_info[job_id], self.job_status[job_id] = payload
                else:
                    self.job_info[job_id] = payload

    def advance(self) -> None:
        with self.lock:
            self.tasks_done += 1
            self.progress.update(self.overall_task, completed=self.tasks_done)

    def layout(self):
        status_icons = {
            "idle": "💤 [dim]Idle[/dim]",
            "running": "🔄 [bold cyan]Running[/bold cyan]",
            "complete": "✅ [bold green]Done[/bold green]",
            "failed": "❌ [bold red]ERROR[/bold red]",
        }
        with self.lock:
            columns = 2 if self.jobs > 1 else 1
            rows = (self.jobs + columns - 1) // columns
            row_layouts = []
            for row_index in range(rows):
                row = Layout(name=f"row_{row_index}")
                cells = []
                for column_index in range(columns):
                    job_id = row_index * columns + column_index
                    if job_id >= self.jobs:
                        cells.append(Layout())
                        continue
                    color = self._COLORS[job_id % len(self._COLORS)]
                    icon = status_icons.get(self.job_status[job_id], "•")
                    title = (
                        f"[{color}]Worker {job_id + 1}[/{color}] {icon} "
                        f"[bold]{self.job_info[job_id]}[/bold]"
                    )
                    content = Text("\n").join(
                        Text.from_ansi(line) for line in self.buffers[job_id]
                    )
                    cells.append(
                        Layout(
                            Panel(
                                content,
                                title=title,
                                border_style=color,
                                box=box.ROUNDED,
                                padding=(0, 1),
                            )
                        )
                    )
                row.split_row(*cells)
                row_layouts.append(row)

            body = Layout()
            body.split_column(*row_layouts)
            layout = Layout()
            layout.split_column(
                Layout(
                    Panel(
                        "[bold white on blue] qmri-neuropipe [/bold white on blue] "
                        "[blue]Parallel Processing Monitor[/blue]",
                        box=box.MINIMAL,
                    ),
                    size=3,
                ),
                Layout(body, name="main"),
                Layout(Panel(self.progress, box=box.MINIMAL), size=3),
            )
            return layout


def _failure(subject: str, session: Optional[str], error: Exception | str) -> Result:
    return {
        "n_success": 0,
        "n_failed": 1,
        "n_skipped": 0,
        "subject": subject,
        "session": session,
        "error": str(error),
    }


def _aggregate_results(results: Iterable[Result], n_skipped: int) -> Result:
    summary: Result = {
        "n_success": 0,
        "n_failed": 0,
        "n_skipped": n_skipped,
        "failures": [],
    }
    for result in results:
        summary["n_success"] += result.get("n_success", 0)
        summary["n_failed"] += result.get("n_failed", 0)
        summary["n_skipped"] += result.get("n_skipped", 0)
        if result.get("n_failed", 0):
            failure = {
                "subject": result.get("subject"),
                "session": result.get("session"),
                "error": result.get("error", "Unknown error"),
            }
            for key in ("attempts", "timed_out"):
                if key in result:
                    failure[key] = result[key]
            summary["failures"].append(failure)
    return summary


def _partition_tasks(
    tasks: Iterable[Task],
    should_skip: Optional[Callable[[str, Optional[str]], bool]],
    logger: logging.Logger,
) -> tuple[list[Task], int, list[Result]]:
    runnable = []
    skipped = 0
    failures = []
    for subject, session in tasks:
        try:
            if should_skip is not None and should_skip(subject, session):
                logger.info(
                    "Skipping %s %s (outputs already exist)",
                    subject,
                    session,
                )
                skipped += 1
            else:
                runnable.append((subject, session))
        except Exception as exc:
            logger.error("Skip check failed for %s %s: %s", subject, session, exc)
            failures.append(_failure(subject, session, exc))
    return runnable, skipped, failures


def _monitor_events(log_queue, state: ParallelUIState, live) -> None:
    while True:
        event = log_queue.get()
        if event == "STOP":
            return
        state.update_event(event)
        if live.is_started:
            live.update(state.layout())


def run_parallel(
    pipeline_cls: type,
    config: PipelineConfig,
    tasks: Iterable[Task],
    jobs: int,
    *,
    should_skip: Optional[Callable[[str, Optional[str]], bool]] = None,
    logger: Optional[logging.Logger] = None,
    show_ui: Optional[bool] = None,
) -> Result:
    """Run all non-cached pairs through the shared process-pool worker.

    ``parallel.timeout_hours`` and ``parallel.retries`` (see
    :class:`ParallelSettings`) bound each subject's run time and rerun failed
    subjects. With both unset, subjects run once in a process pool.
    """
    logger = logger or logging.getLogger("qmri-neuropipe.parallel")
    settings = ParallelSettings.from_config(config)
    runnable, n_skipped, results = _partition_tasks(
        list(tasks),
        should_skip,
        logger,
    )
    if not runnable:
        return _aggregate_results(results, n_skipped)

    config_dict = config.to_dict()
    if show_ui is None:
        try:
            from qmri_neuropipe.core.ui import console

            show_ui = bool(Live is not None and console.is_terminal)
        except ImportError:
            show_ui = False

    needs_manager = bool(show_ui or (config.get("gpu_ids") and settings.timeout_hours is None))
    manager_context = (
        multiprocessing.Manager() if needs_manager else nullcontext(None)
    )
    with manager_context as manager:
        slot_queue = manager.Queue() if manager is not None else None
        if slot_queue is not None:
            for job_id in range(jobs):
                slot_queue.put(job_id)
        log_queue = manager.Queue() if show_ui else None

        state = None
        live_context = None
        monitor = None
        if show_ui:
            from qmri_neuropipe.core.ui import console

            state = ParallelUIState(jobs, len(runnable), console)
            live_context = Live(
                state.layout(),
                console=console,
                refresh_per_second=4,
                screen=True,
            )

        run_round = _pool_round if settings.timeout_hours is None else _timed_round
        with ExitStack() as stack:
            live = None

            def start_display() -> None:
                # Started only after the first workers are dispatched, so pool
                # workers are forked before the monitor thread exists.
                nonlocal live, monitor
                if live_context is None or live is not None:
                    return
                live = stack.enter_context(live_context)
                monitor = threading.Thread(
                    target=_monitor_events,
                    args=(log_queue, state, live),
                    daemon=True,
                )
                monitor.start()

            def on_final(result: Result) -> None:
                results.append(result)
                if state is not None and live is not None:
                    state.advance()
                    live.update(state.layout())

            _run_with_retries(
                run_round,
                runnable,
                settings,
                on_final,
                logger,
                pipeline_cls=pipeline_cls,
                config_dict=config_dict,
                jobs=jobs,
                log_queue=log_queue,
                slot_queue=slot_queue,
                after_dispatch=start_display,
            )

        if log_queue is not None:
            log_queue.put("STOP")
        if monitor is not None:
            monitor.join(timeout=1)

    return _aggregate_results(results, n_skipped)


# --------------------------------------------------------------------------- #
# Rounds, retries and timeouts                                                #
# --------------------------------------------------------------------------- #

def _run_with_retries(run_round, tasks, settings, on_final, logger, **round_kwargs) -> None:
    """Run ``tasks`` in rounds; failed subjects go to the next round until out of attempts."""
    pending = list(tasks)
    history: dict[Task, list[dict[str, Any]]] = {}
    attempt = 1
    while pending:
        retry = []
        for task, result in run_round(pending, attempt, settings, history, logger, **round_kwargs):
            failed = bool(result.get("n_failed", 0))
            if settings.active:
                result["attempts"] = attempt
            if failed and attempt < settings.max_attempts:
                reason = "timed out" if result.get("timed_out") else "failed"
                history.setdefault(task, []).append(
                    {"attempt": attempt, "reason": reason, "error": result.get("error")}
                )
                logger.warning(
                    "%s %s %s on attempt %d of %d; retrying: %s",
                    task[0], task[1] or "", reason, attempt, settings.max_attempts,
                    result.get("error"),
                )
                retry.append(task)
                continue
            if failed and settings.active:
                logger.error(
                    "%s %s failed after %d attempt(s): %s",
                    task[0], task[1] or "", attempt, result.get("error"),
                )
            on_final(result)
        pending = retry
        attempt += 1


def _scheduler_info(settings, attempt, history, task) -> Optional[dict[str, Any]]:
    if not settings.active:
        return None
    return {
        "attempt": attempt,
        "max_attempts": settings.max_attempts,
        "timeout_hours": settings.timeout_hours,
        "previous_attempts": list(history.get(task, [])),
    }


def _pool_round(tasks, attempt, settings, history, logger, *, pipeline_cls, config_dict,
                jobs, log_queue, slot_queue, after_dispatch):
    """One round in a process pool (no timeout). Yields ``(task, result)``."""
    with ProcessPoolExecutor(max_workers=jobs) as executor:
        futures = {}
        for task in tasks:
            args = [pipeline_cls, config_dict, task[0], task[1], log_queue, slot_queue]
            info = _scheduler_info(settings, attempt, history, task)
            if info is not None:
                args.append(info)
            futures[executor.submit(run_pipeline_worker, *args)] = task
        after_dispatch()
        for future in as_completed(futures):
            task = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = _failure(task[0], task[1], exc)
            yield task, result


def _timed_worker_entry(conn, pipeline_cls, config_dict, subject, session, log_queue,
                        scheduler, job_id) -> None:
    """Child-process entry for timed runs: own process group, result over a pipe."""
    if hasattr(os, "setsid"):
        try:
            os.setsid()  # so a timeout can stop the external tools it starts too
        except OSError:
            pass
    try:
        result = run_pipeline_worker(
            pipeline_cls, config_dict, subject, session, log_queue, None,
            scheduler=scheduler, job_id=job_id,
        )
    except BaseException as exc:  # report anything, including SystemExit
        result = _failure(subject, session, exc)
    try:
        conn.send(result)
    finally:
        conn.close()


def _stop_process_group(process, logger) -> None:
    """SIGTERM the worker's process group, then SIGKILL after a grace period."""
    use_group = hasattr(os, "killpg")

    def _signal(sig, fallback):
        try:
            if use_group:
                os.killpg(process.pid, sig)
            else:
                fallback()
        except (ProcessLookupError, PermissionError, OSError) as exc:
            logger.debug("Could not signal worker %s: %s", process.pid, exc)

    _signal(getattr(signal, "SIGTERM", None) or signal.SIGINT, process.terminate)
    process.join(TERMINATE_GRACE_SECONDS)
    if process.is_alive():
        _signal(getattr(signal, "SIGKILL", signal.SIGTERM), process.kill)
        process.join(TERMINATE_GRACE_SECONDS)


def _timed_round(tasks, attempt, settings, history, logger, *, pipeline_cls, config_dict,
                 jobs, log_queue, slot_queue, after_dispatch):
    """One round with a per-subject time limit: one process per subject.

    Yields ``(task, result)``. A subject over ``timeout_hours`` is stopped
    with its whole process group and reported as failed with
    ``timed_out: True``. Workers use the ``spawn`` start method: the parent
    has threads running (display, result polling), and forking a threaded
    process can deadlock the child.
    """
    context = multiprocessing.get_context("spawn")
    limit = settings.timeout_hours * 3600.0
    queue = deque(tasks)
    free_jobs = deque(range(jobs))
    running: dict[int, tuple[Any, Any, Task, float]] = {}
    try:
        while queue or running:
            while queue and free_jobs:
                task = queue.popleft()
                job_id = free_jobs.popleft()
                parent_conn, child_conn = context.Pipe(duplex=False)
                process = context.Process(
                    target=_timed_worker_entry,
                    args=(child_conn, pipeline_cls, config_dict, task[0], task[1], log_queue,
                          _scheduler_info(settings, attempt, history, task), job_id),
                    daemon=False,
                )
                process.start()
                child_conn.close()
                running[job_id] = (process, parent_conn, task, time.monotonic())
            after_dispatch()

            finished = False
            for job_id, (process, conn, task, started) in list(running.items()):
                result = None
                if conn.poll():
                    try:
                        result = conn.recv()
                    except (EOFError, OSError):
                        result = None  # pipe closed: the worker died; report its exit code below
                    process.join(TERMINATE_GRACE_SECONDS)
                    if result is None:
                        result = _failure(
                            task[0], task[1], f"Worker exited with code {process.exitcode} without a result"
                        )
                elif not process.is_alive():
                    process.join()
                    result = _failure(
                        task[0], task[1], f"Worker exited with code {process.exitcode} without a result"
                    )
                elif time.monotonic() - started > limit:
                    logger.error(
                        "%s %s exceeded parallel.timeout_hours=%g; stopping it",
                        task[0], task[1] or "", settings.timeout_hours,
                    )
                    _stop_process_group(process, logger)
                    result = _failure(
                        task[0], task[1], f"Timed out after {settings.timeout_hours:g} hours"
                    )
                    result["timed_out"] = True
                if result is None:
                    continue
                conn.close()
                del running[job_id]
                free_jobs.append(job_id)
                finished = True
                yield task, result
            if not finished:
                time.sleep(_POLL_SECONDS)
    finally:
        for process, conn, _task, _started in running.values():
            _stop_process_group(process, logger)
            conn.close()
