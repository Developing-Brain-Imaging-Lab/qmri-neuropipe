"""parallel.timeout_hours and parallel.retries in the shared parallel runner.

These tests start real worker processes.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from qmri_neuropipe.core import parallel
from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.provenance import SCHEDULER_ENV, runtime_identity

ONE_SECOND_IN_HOURS = 1 / 3600


class _ScriptedPipeline:
    """Behavior per attempt comes from ``config_data['script'][subject]``.

    Each entry is a list of actions, one per attempt: ``ok``, ``fail``,
    ``hang`` (sleep 60 s with a child ``sleep`` process) or ``crash``.
    Every call writes ``<marker_dir>/<subject>_<n>.json`` with the scheduler
    details it saw.
    """

    def __init__(self, config, logger=None):
        self.config = config

    def _process_subject_with_subject_log(self, subject, session):
        marker_dir = Path(self.config.get("marker_dir"))
        n = len(list(marker_dir.glob(f"{subject}_*.json"))) + 1
        (marker_dir / f"{subject}_{n}.json").write_text(
            json.dumps({"scheduler": os.environ.get(SCHEDULER_ENV)})
        )
        script = self.config.get("script")[subject]
        action = script[min(n, len(script)) - 1]
        if action == "fail":
            raise RuntimeError(f"planned failure {n}")
        if action == "crash":
            os._exit(3)
        if action == "hang":
            child = subprocess.Popen(["sleep", "60"])
            (marker_dir / f"{subject}_child.pid").write_text(str(child.pid))
            time.sleep(60)


def _config(tmp_path, script, **parallel_cfg):
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir(exist_ok=True)
    data = {"marker_dir": str(marker_dir), "script": script}
    if parallel_cfg:
        data["parallel"] = parallel_cfg
    return PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out", config_data=data)


def _run(config, subjects, jobs=2):
    try:
        return parallel.run_parallel(
            _ScriptedPipeline, config, [(s, None) for s in subjects], jobs, show_ui=False
        )
    except (EOFError, NotImplementedError, PermissionError) as exc:  # sandboxed CI
        pytest.skip(f"worker processes unavailable: {exc}")


def _calls(tmp_path, subject):
    return sorted((tmp_path / "markers").glob(f"{subject}_[0-9]*.json"))


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    # A zombie still answers kill(0); treat it as gone.
    status = Path(f"/proc/{pid}/status")
    return not (status.exists() and "zombie" in status.read_text())


# --------------------------------------------------------------------------- #
# Settings                                                                    #
# --------------------------------------------------------------------------- #

def test_defaults_are_no_timeout_and_no_retries(tmp_path):
    settings = parallel.ParallelSettings.from_config(_config(tmp_path, {}))
    assert settings == parallel.ParallelSettings(timeout_hours=None, retries=0)
    assert not settings.active


@pytest.mark.parametrize(
    "cfg",
    [{"timeout_hours": 0}, {"timeout_hours": -1}, {"timeout_hours": "soon"},
     {"retries": -1}, {"retries": 1.5}, {"retries": True}],
)
def test_invalid_settings_are_rejected(tmp_path, cfg):
    with pytest.raises(ValueError, match="parallel"):
        parallel.ParallelSettings.from_config(_config(tmp_path, {}, **cfg))


# --------------------------------------------------------------------------- #
# Retries                                                                     #
# --------------------------------------------------------------------------- #

def test_default_runs_a_failed_subject_once(tmp_path):
    result = _run(_config(tmp_path, {"01": ["fail"], "02": ["ok"]}), ["01", "02"])
    assert result["n_success"] == 1 and result["n_failed"] == 1
    assert len(_calls(tmp_path, "01")) == 1
    assert result["failures"] == [{"subject": "01", "session": None, "error": "planned failure 1"}]
    assert json.loads(_calls(tmp_path, "01")[0].read_text())["scheduler"] is None


def test_failed_subject_is_retried_until_it_succeeds(tmp_path):
    result = _run(_config(tmp_path, {"01": ["fail", "ok"], "02": ["ok"]}, retries=2), ["01", "02"])
    assert result == {"n_success": 2, "n_failed": 0, "n_skipped": 0, "failures": []}
    assert len(_calls(tmp_path, "01")) == 2
    assert len(_calls(tmp_path, "02")) == 1


def test_retries_stop_after_the_last_attempt(tmp_path):
    result = _run(_config(tmp_path, {"01": ["fail"]}, retries=2), ["01"])
    assert result["n_failed"] == 1
    assert result["failures"] == [
        {"subject": "01", "session": None, "error": "planned failure 3", "attempts": 3}
    ]
    assert len(_calls(tmp_path, "01")) == 3


def test_scheduler_details_reach_the_worker(tmp_path):
    _run(_config(tmp_path, {"01": ["fail", "ok"]}, retries=1), ["01"])
    first, second = (json.loads(json.loads(p.read_text())["scheduler"]) for p in _calls(tmp_path, "01"))
    assert first == {"attempt": 1, "max_attempts": 2, "timeout_hours": None, "previous_attempts": []}
    assert second["attempt"] == 2
    assert second["previous_attempts"] == [
        {"attempt": 1, "reason": "failed", "error": "planned failure 1"}
    ]


def test_runtime_identity_records_scheduler(monkeypatch):
    monkeypatch.setenv(SCHEDULER_ENV, json.dumps({"attempt": 2, "max_attempts": 3}))
    assert runtime_identity()["scheduler"] == {"attempt": 2, "max_attempts": 3}
    monkeypatch.delenv(SCHEDULER_ENV)
    assert "scheduler" not in runtime_identity()


# --------------------------------------------------------------------------- #
# Timeouts                                                                    #
# --------------------------------------------------------------------------- #

def test_timed_mode_runs_more_subjects_than_jobs(tmp_path):
    script = {s: ["ok"] for s in ("01", "02", "03")}
    result = _run(_config(tmp_path, script, timeout_hours=1), ["01", "02", "03"], jobs=2)
    assert result == {"n_success": 3, "n_failed": 0, "n_skipped": 0, "failures": []}


def test_subject_over_the_limit_is_stopped_with_its_tools(tmp_path):
    start = time.monotonic()
    result = _run(
        _config(tmp_path, {"01": ["hang"], "02": ["ok"]}, timeout_hours=ONE_SECOND_IN_HOURS),
        ["01", "02"],
    )
    assert time.monotonic() - start < 30
    assert result["n_success"] == 1
    assert result["failures"] == [{
        "subject": "01", "session": None, "error": "Timed out after 0.000277778 hours",
        "attempts": 1, "timed_out": True,
    }]
    child_pid = int((tmp_path / "markers" / "01_child.pid").read_text())
    deadline = time.monotonic() + 5
    while _pid_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(child_pid), "external tool started by the worker was left running"


def test_timed_out_subject_is_retried(tmp_path):
    result = _run(
        _config(tmp_path, {"01": ["hang", "ok"]}, timeout_hours=ONE_SECOND_IN_HOURS, retries=1),
        ["01"],
    )
    assert result == {"n_success": 1, "n_failed": 0, "n_skipped": 0, "failures": []}
    second = json.loads(json.loads(_calls(tmp_path, "01")[1].read_text())["scheduler"])
    assert second["previous_attempts"][0]["reason"] == "timed out"


def test_worker_that_dies_is_reported(tmp_path):
    result = _run(_config(tmp_path, {"01": ["crash"]}, timeout_hours=1), ["01"])
    assert result["n_failed"] == 1
    assert result["failures"][0]["error"] == "Worker exited with code 3 without a result"
