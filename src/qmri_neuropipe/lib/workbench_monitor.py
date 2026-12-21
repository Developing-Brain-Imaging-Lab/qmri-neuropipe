"""Run monitor: per-participant progress through the pipeline steps, read from the job logs.

Every processing step logs the same three lines (``core/base.py``)::

    Starting BrainMaskingStep
    BrainMaskingStep completed successfully in 12.3s
    BrainMaskingStep processing failed: ...      (or "validation failed")

``parse_steps`` turns a job log into an ordered list of steps with their state
and duration. The expected number of steps comes from the last finished run of
the same command, so a progress bar is shown once a pipeline has finished once.
A failed step can be queued again with ``--rerun-from-step``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .workbench_jobs import CANCELLED, FAILED, FINISHED, INTERRUPTED, RUNNING, Job

_STEP = r"(?P<step>[A-Z][A-Za-z0-9_]*Step)"
_START = re.compile(rf"\bStarting {_STEP}\s*$")
_DONE = re.compile(rf"\b{_STEP} completed successfully in (?P<seconds>[\d.]+)s")
_FAIL = re.compile(rf"\b{_STEP} (?:validation|processing) failed: (?P<error>.*)$")
LOG_SCAN_BYTES = 4_000_000
DONE, ACTIVE, ERROR, STOPPED = "done", "running", "failed", "stopped"
SYMBOLS = {DONE: "✓", ACTIVE: "●", ERROR: "✕", STOPPED: "■"}


@dataclass
class StepState:
    name: str
    state: str
    seconds: float | None = None
    error: str = ""

    @property
    def label(self) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", " ", self.name.removesuffix("Step"))

    @property
    def rerun_name(self) -> str:
        """The name ``--rerun-from-step`` accepts (``core/step_control.normalize_step_name``)."""
        return re.sub(r"[^a-z0-9]", "", self.name.removesuffix("Step").lower())


def parse_steps(text: str, *, job_state: str | None = None) -> list[StepState]:
    """Steps in the order they started. A step still open when the job ended is marked stopped."""
    steps: dict[str, StepState] = {}
    for line in text.splitlines():
        if match := _START.search(line):
            name = match["step"]
            steps.pop(name, None)  # A rerun of a step moves it to the end.
            steps[name] = StepState(name, ACTIVE)
        elif match := _DONE.search(line):
            step = steps.setdefault(match["step"], StepState(match["step"], DONE))
            step.state, step.seconds = DONE, float(match["seconds"])
        elif match := _FAIL.search(line):
            step = steps.setdefault(match["step"], StepState(match["step"], ERROR))
            step.state, step.error = ERROR, match["error"].strip()
    if job_state != RUNNING:
        for step in steps.values():
            if step.state == ACTIVE:
                step.state = STOPPED
    return list(steps.values())


def read_log(path, limit=LOG_SCAN_BYTES) -> str:
    try:
        with open(path, "rb") as stream:
            size = stream.seek(0, 2)
            stream.seek(max(0, size - limit))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


@lru_cache(maxsize=512)
def _cached_steps(path: str, signature: tuple, job_state: str) -> tuple[StepState, ...]:
    return tuple(parse_steps(read_log(path), job_state=job_state))


def job_steps(job: Job) -> list[StepState]:
    """Parsed steps, cached until the log grows or the job changes state (the monitor polls every second)."""
    try:
        stat = job.log_path.stat()
    except OSError:
        return []
    steps = _cached_steps(str(job.log_path), (stat.st_mtime_ns, stat.st_size), job.state)
    return [StepState(step.name, step.state, step.seconds, step.error) for step in steps]


def _command_key(job: Job) -> tuple:
    """The command without participant labels or rerun options: runs of one pipeline share it."""
    skip = {"--participant-label", "--session-label", "--rerun-from-step"}
    key, args = [], iter(job.command)
    for arg in args:
        if arg in skip:
            next(args, None)
        elif arg != "--dry-run":
            key.append(arg)
    return tuple(key)


@dataclass
class Progress:
    job: Job
    steps: list[StepState]
    expected: int | None

    @property
    def done(self) -> int:
        return sum(step.state == DONE for step in self.steps)

    @property
    def failed(self) -> StepState | None:
        return next((step for step in reversed(self.steps) if step.state == ERROR), None)

    @property
    def current(self) -> StepState | None:
        return next((step for step in reversed(self.steps) if step.state == ACTIVE), None)

    @property
    def percent(self) -> float | None:
        if self.job.state == FINISHED:
            return 100.0
        if not self.expected:
            return None
        return min(99.0, 100 * self.done / self.expected)


def participant_progress(jobs: list[Job]) -> list[Progress]:
    """The latest job for each participant/session (newest first), with its steps."""
    latest: dict[tuple, Job] = {}
    for job in jobs:  # jobs are newest first
        if job.subject and job.kind == "pipeline":
            latest.setdefault((job.subject, job.session), job)
    expected: dict[tuple, int] = {}
    for job in jobs:
        if job.state == FINISHED and not job.dry_run and job.kind == "pipeline":
            key = _command_key(job)
            if key not in expected:
                count = len(job_steps(job))
                if count:
                    expected[key] = count
    return [Progress(job, job_steps(job), expected.get(_command_key(job))) for job in latest.values()]


def rerun_command(job: Job, step: str) -> list[str]:
    """The job's command, run for real from ``step`` onward."""
    if not re.fullmatch(r"[a-z0-9]+", step or ""):
        raise ValueError("Choose a step to rerun from.")
    command, args = [], iter(job.command)
    for arg in args:
        if arg == "--rerun-from-step":
            next(args, None)
        elif arg != "--dry-run":
            command.append(arg)
    return [*command, "--rerun-from-step", step]


def monitor_layout():
    from dash import dcc, html

    return html.Div([
        html.H3("Run monitor"),
        html.P("Latest run for each participant. Steps are read from the job logs; ✓ done, ● running, ✕ failed, "
               "■ stopped.", className="note"),
        html.Div(id="monitor-table", className="monitor-table"),
        html.H3("Selected job"),
        html.Div(id="monitor-steps", className="monitor-steps"),
        html.Div([
            html.Div(dcc.Dropdown(id="monitor-step", placeholder="Step to rerun from"), className="fsl-wide"),
            html.Button("Rerun from step", id="monitor-rerun", type="button", disabled=True),
        ], className="monitor-rerun"),
        dcc.Checklist({"problems": "Show only warnings and errors"}, [], id="monitor-filter", className="choices"),
        html.Div(id="monitor-message", role="status", className="note"),
    ], className="run-monitor")


def _bar(percent):
    from dash import html

    if percent is None:
        return html.Span("—", title="Progress appears after the first finished run of this pipeline")
    return html.Div(html.Div(style={"width": f"{percent:.0f}%"}, className="monitor-bar-fill"),
                    className="monitor-bar", role="progressbar", title=f"{percent:.0f}%",
                    **{"aria-valuenow": f"{percent:.0f}", "aria-valuemin": "0", "aria-valuemax": "100"})


def progress_table(rows: list[Progress]):
    from dash import html

    if not rows:
        return html.P("No pipeline runs yet for this derivatives directory.", className="note")
    header = html.Tr([html.Th(name) for name in ("Participant", "Status", "Progress", "Steps", "Now / last error")])
    body = []
    for row in rows:
        job = row.job
        state = job.state if job.state != FAILED or row.failed is None else f"failed at {row.failed.label}"
        detail = (row.failed.error[:160] if row.failed else row.current.label if row.current else "")
        body.append(html.Tr([
            html.Td(html.Button(job.participant, id={"type": "monitor-job", "index": job.id}, type="button",
                                className="link-button", title="Show this job's steps and log")),
            html.Td(state + (" · dry run" if job.dry_run else ""), className=f"monitor-state-{job.state}"),
            html.Td(_bar(row.percent)),
            html.Td(f"{row.done}" + (f" / {row.expected}" if row.expected else "")),
            html.Td(detail, className="monitor-detail", title=row.failed.error if row.failed else ""),
        ]))
    return html.Table([html.Thead(header), html.Tbody(body)], className="job-table")


def step_list(steps: list[StepState]):
    from dash import html

    if not steps:
        return html.P("No processing steps have started in this job yet.", className="note")
    return html.Ol([html.Li([
        html.Span(SYMBOLS[step.state], className=f"monitor-symbol monitor-{step.state}"),
        html.Span(step.label),
        html.Span(f"{step.seconds:.0f} s" if step.seconds is not None else step.state, className="fsl-mono"),
        html.Span(step.error, className="monitor-detail") if step.error else None,
    ], title=step.name) for step in steps], className="monitor-step-list")


def filter_log(text: str) -> str:
    keep = re.compile(r"\b(WARNING|ERROR|CRITICAL|Traceback|failed|Error)\b")
    lines = text.splitlines()
    return "\n".join(line for line in lines if keep.search(line)) or "No warnings or errors in the shown log."


def register_monitor(app, jobs):
    from dash import ALL, Input, Output, State, ctx, no_update

    @app.callback(Output("monitor-table", "children"), Input("poll", "n_intervals"), Input("output", "value"))
    def show_progress(_tick, output):
        return progress_table(participant_progress(jobs.jobs(output)[:200]))

    @app.callback(Output("job-select", "value"), Input({"type": "monitor-job", "index": ALL}, "n_clicks"),
                  prevent_initial_call=True)
    def select_job(_clicks):
        if not isinstance(ctx.triggered_id, dict) or not any(item["value"] for item in ctx.triggered):
            return no_update
        return ctx.triggered_id["index"]

    @app.callback(Output("monitor-steps", "children"), Output("monitor-step", "options"),
                  Output("monitor-step", "value"), Output("monitor-rerun", "disabled"),
                  Input("poll", "n_intervals"), Input("job-select", "value"), State("output", "value"),
                  State("monitor-step", "value"), State("monitor-step", "options"))
    def show_steps(_tick, selected, output, chosen, previous):
        listed = jobs.jobs(output)[:50]
        current, _ = jobs.counts()
        job = next((item for item in listed if item.id == selected), None) or current or next(iter(listed), None)
        if job is None:
            return step_list([]), [], None, True
        steps = job_steps(job)
        options = [{"label": step.label, "value": step.rerun_name} for step in steps]
        failed = next((step.rerun_name for step in reversed(steps) if step.state == ERROR), None)
        values = [option["value"] for option in options]
        value = chosen if chosen in values else failed
        can_rerun = job.state in {FAILED, FINISHED, INTERRUPTED, CANCELLED} and job.kind == "pipeline"
        return (step_list(steps), no_update if options == previous else options,
                no_update if value == chosen else value, not (can_rerun and value))

    @app.callback(Output("monitor-message", "children"), Input("monitor-rerun", "n_clicks"),
                  State("job-select", "value"), State("monitor-step", "value"), State("output", "value"),
                  prevent_initial_call=True)
    def rerun(_click, selected, step, output):
        listed = jobs.jobs(output)[:50]
        job = next((item for item in listed if item.id == selected), None) or next(iter(listed), None)
        if job is None:
            return "Choose a job."
        try:
            queued = jobs.submit(rerun_command(job, step), output_dir=output or Path(job.history_dir).parents[1],
                                 subject=job.subject, session=job.session)
        except (OSError, ValueError) as exc:
            return str(exc)
        return f"Queued {queued.participant or 'the job'} from {step}."
