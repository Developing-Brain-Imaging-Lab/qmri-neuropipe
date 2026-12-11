"""Workbench job queue: order, saved logs, cancel, history after restart."""

import json
import sys
import time
from pathlib import Path

import pytest

from qmri_neuropipe.lib import workbench_jobs
from qmri_neuropipe.lib.workbench_jobs import (
    CANCELLED,
    FAILED,
    FINISHED,
    INTERRUPTED,
    QUEUED,
    JobQueue,
    read_log_tail,
)


def _py(code):
    return [sys.executable, "-c", code]


def _wait(predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out waiting")


def test_jobs_run_in_order_with_saved_logs(tmp_path):
    queue = JobQueue()
    marker = tmp_path / "order.txt"
    first = queue.submit(_py(f"import time; time.sleep(0.3); open({str(marker)!r}, 'a').write('1')"),
                         output_dir=tmp_path, subject="01", session="02")
    second = queue.submit(_py(f"open({str(marker)!r}, 'a').write('2'); print('hello')"),
                          output_dir=tmp_path, subject="03")
    assert second.state == QUEUED
    _wait(lambda: not queue.busy())
    assert marker.read_text() == "12"
    assert (first.state, first.exit_code, second.state) == (FINISHED, 0, FINISHED)

    history = tmp_path / "logs" / "workbench"
    assert second.log_path.parent == history.resolve()
    assert "hello" in read_log_tail(second.log_path)
    assert read_log_tail(second.log_path).splitlines()[0].startswith(sys.executable)
    record = json.loads(second.record_path.read_text())
    assert record["state"] == FINISHED and record["subject"] == "03" and record["started_at"]
    assert "_sub-01_ses-02_" in first.stem
    assert queue.status_line() == "Run exited with code 0"


def test_dry_run_flag_and_failure_status(tmp_path):
    queue = JobQueue()
    job = queue.submit(_py("import sys; sys.exit(3)"), dry_run=True, output_dir=tmp_path)
    assert job.command[-1] == "--dry-run"
    _wait(lambda: not queue.busy())
    # python -c ignores the extra argument and exits with 3
    assert (job.state, job.exit_code) == (FAILED, 3)
    assert queue.status_line() == "Dry run exited with code 3"


def test_cancel_queued_and_running_jobs(tmp_path):
    queue = JobQueue()
    running = queue.submit(_py("import time; time.sleep(60)"), output_dir=tmp_path)
    waiting = queue.submit(_py("print('never')"), output_dir=tmp_path)
    _wait(lambda: running.state == "running")
    assert queue.status_line() == "Run running · 1 queued"
    assert "Removed queued job" in queue.cancel(waiting.id)
    assert waiting.state == CANCELLED
    queue.cancel(running.id)
    _wait(lambda: not queue.busy(), timeout=30)
    assert running.state == CANCELLED
    assert read_log_tail(waiting.log_path).strip().count("\n") == 0  # command line only, never ran


def test_history_is_read_after_restart_and_stale_jobs_marked_interrupted(tmp_path):
    queue = JobQueue()
    done = queue.submit(_py("print('ok')"), output_dir=tmp_path, subject="01")
    _wait(lambda: not queue.busy())
    stale = workbench_jobs.Job(
        id="dead01", command=["x"], dry_run=False, subject="02", session=None,
        history_dir=str((tmp_path / "logs" / "workbench").resolve()), stem="20200101-000000_sub-02_dead01",
        state="running", created_at="2020-01-01T00:00:00+00:00",
    )
    stale.save()

    restarted = JobQueue()
    listed = {job.id: job for job in restarted.jobs(tmp_path)}
    assert listed[done.id].state == FINISHED
    assert listed["dead01"].state == INTERRUPTED
    assert restarted.find(done.id, tmp_path).participant == "sub-01"
    assert restarted.jobs(tmp_path)[0].id == done.id  # newest first


def test_command_that_cannot_start_is_reported_in_its_log(tmp_path):
    queue = JobQueue()
    job = queue.submit([str(tmp_path / "missing-program")], output_dir=tmp_path)
    _wait(lambda: not queue.busy())
    assert job.state == FAILED and job.exit_code is None
    assert "Could not start the command" in read_log_tail(job.log_path)


@pytest.mark.parametrize("reviewer", [None, "", "   "])
def test_qc_review_requires_reviewer(reviewer, tmp_path):
    from qmri_neuropipe.lib.dmri.qc_review import save_review

    with pytest.raises(ValueError, match="reviewer"):
        save_review(tmp_path / "missing.tsv", "01", None, [], reviewer=reviewer)


def _qc_report(tmp_path):
    from qmri_neuropipe.lib.dmri.qc_review import file_signature

    report = tmp_path / "sub-01_dwi_infqc.tsv"
    report.write_text("volume_index\tb_value\tartifact_score\tthreshold\n0\t0\t0.1\t0.5\n1\t1000\t0.9\t0.5\n")
    signature = file_signature(report)
    report.with_suffix(".json").write_text(json.dumps({
        "report": signature,
        "inputs": {"inputs": {"img": [str(tmp_path / "sub-01_dwi.nii.gz"), 0, 0]}, "threshold": .5, "remove": True},
    }))
    return report


def test_qc_review_v2_records_reviewer_and_time(tmp_path):
    from qmri_neuropipe.lib.dmri.qc_review import load_review, save_review

    report = _qc_report(tmp_path)
    decisions = [{"index": 1, "action": "keep", "reason": "fine"}]
    path = save_review(report, "01", None, decisions, reviewer=" Ana ", created_at="2026-12-10T19:00:00+00:00")
    review = load_review(path)
    assert (review["version"], review["reviewer"], review["created_at"]) == (2, "Ana", "2026-12-10T19:00:00+00:00")
    again = save_review(report, "01", None, decisions, reviewer="Ben", created_at="2026-12-10T19:05:00+00:00")
    assert again != path  # each save is its own record


def test_version_1_reviews_still_load(tmp_path):
    from qmri_neuropipe.lib.dmri.qc_review import load_review, save_review

    report = _qc_report(tmp_path)
    path = save_review(report, "01", None, [{"index": 1, "action": "keep", "reason": "fine"}],
                       reviewer="Ana", created_at="2026-12-10T19:00:00+00:00")
    record = json.loads(path.read_text())
    record["version"] = 1
    del record["reviewer"], record["created_at"]
    v1 = Path(path).with_name("old_decisions.json")
    v1.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    assert load_review(v1)["excluded"] == []

    record["version"] = 2
    v1.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="reviewer"):
        load_review(v1)


def test_pipeline_tab_queues_jobs_and_lists_them(tmp_path, monkeypatch):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib import workbench

    monkeypatch.setattr(workbench, "_command", lambda *values: _py("print('pipeline output')"))
    app = workbench.create_workbench()
    client = app.server.test_client()
    output = str(tmp_path / "derivatives")
    values = {"output.value": output, "selection.value": "01/02"}

    def call(prefix, trigger):
        key = next(key for key in app.callback_map if key.startswith(f"..{prefix}") or key == prefix)
        spec = app.callback_map[key]

        def arguments(group):
            return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in spec[group]]

        response = client.post("/_dash-update-component", headers={"Host": "127.0.0.1"}, json={
            "output": key,
            "outputs": ([{"id": item.component_id, "property": item.component_property} for item in spec["output"]]
                        if isinstance(spec["output"], list) else
                        {"id": key.split(".")[0], "property": key.split(".")[1]}),
            "inputs": arguments("inputs"), "state": arguments("state"), "changedPropIds": [trigger],
        })
        assert response.status_code == 200, response.get_data(as_text=True)
        return response.json["response"]

    message = call("run-message.children", "run.n_clicks")
    assert message["run-message"]["children"] == "Queued run for sub-01 / ses-02."

    def listed():
        return call("status.children", "poll.n_intervals")

    _wait(lambda: "exited with code 0" in str(listed()["status"]["children"]))
    shown = listed()
    assert "pipeline output" in shown["log"]["children"]
    assert shown["job-select"]["options"][0]["label"].endswith("sub-01 / ses-02 · Run · finished")
    assert (tmp_path / "derivatives" / "logs" / "workbench").is_dir()
