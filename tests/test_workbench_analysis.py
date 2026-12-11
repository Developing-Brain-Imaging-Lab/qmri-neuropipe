import json
from pathlib import Path
import shutil
import time

import pytest

from qmri_neuropipe.lib.workbench_analysis import AnalysisRun, tract_script


def finished(runner, seconds=10):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        status, directory, running, log = runner.snapshot()
        if not running:
            return status, directory, log
        time.sleep(.02)
    pytest.fail("Analysis run did not finish")


def test_python_analysis_captures_script_work_directory_and_output(tmp_path):
    runner = AnalysisRun()
    script = """import os
from pathlib import Path

assert Path.cwd().name == "working"
output = Path(os.environ["QNEURO_ANALYSIS_OUTPUT"])
(output / "mean.csv").write_text("metric,value\\nFA,0.51\\n")
print("Mean FA = 0.51")
"""
    work = tmp_path / "working"
    work.mkdir()
    runner.start("python", script, None, work, tmp_path / "analyses")
    status, directory, log = finished(runner)
    assert status == "Finished · exit code 0"
    assert "Mean FA = 0.51" in log
    assert (directory / "script.py").read_text() == script
    assert (directory / "mean.csv").read_text() == "metric,value\nFA,0.51\n"
    record = json.loads((directory / "run.json").read_text())
    assert Path(record["working_directory"]) == work.resolve()
    assert record["interpreter_version"].startswith("Python")
    runner.start("python", "raise SystemExit(7)", None, work, tmp_path / "analyses")
    status, next_dir, _ = finished(runner)
    assert status == "Finished · exit code 7"
    assert next_dir != directory


def test_stop_analysis_keeps_log_and_terminal_status(tmp_path):
    runner = AnalysisRun()
    runner.start("python", 'import time; print("ready"); time.sleep(30)', None, None, tmp_path)
    deadline = time.monotonic() + 5
    while "ready" not in runner.snapshot()[3] and time.monotonic() < deadline:
        time.sleep(.02)
    with pytest.raises(ValueError, match="already running"):
        runner.start("python", "print(0)", None, None, tmp_path)
    runner.stop()
    status, directory, log = finished(runner)
    assert status.startswith("Stopped")
    assert "ready" in log
    assert json.loads((directory / "run.json").read_text())["stopped"]


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="Rscript is unavailable")
def test_r_tract_profile_handoff_preserves_bundle_metric_and_node_order(tmp_path):
    path = tmp_path / "profiles.tsv"
    path.write_text(
        "tract\tmetric\tnode\tmean\tmedian\tstd\n"
        "CST_L\tDTI.FA\t3\t0.52\t0.51\t0.01\n"
        "CST_L\tDTI.FA\t1\t0.46\t0.45\t0.01\n"
        "CST_L\tDTI.MD\t1\t0.001\t0.001\t0.0001\n"
    )
    source = {"path": str(path), "tract": "CST_L", "metric": "DTI.FA", "statistic": "median"}
    runner = AnalysisRun()
    runner.start("r", tract_script(str(path), "CST_L", "DTI.FA", "median"), None, None,
                 tmp_path / "runs", source)
    status, directory, log = finished(runner)
    assert status == "Finished · exit code 0", log
    assert (directory / "bundle-profile.png").read_bytes().startswith(b"\x89PNG")
    profile = (directory / "bundle-profile.tsv").read_text().splitlines()
    assert [line.split("\t")[2] for line in profile[1:]] == ["1", "3"]
    assert "DTI.MD" not in "\n".join(profile)
    assert json.loads((directory / "run.json").read_text())["source_context"] == source


def test_workbench_tractometry_button_opens_generated_r_script(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    table = tmp_path / "profiles.tsv"
    table.write_text("tract\tmetric\tnode\tmean\tmedian\tstd\nCST_L\tDTI.FA\t1\t0.46\t0.45\t0.01\n")
    app = create_workbench()
    client = app.server.test_client()
    values = {
        "tract-loaded.data": str(table), "tract-series.value": json.dumps(["CST_L", "DTI.FA"]),
        "tract-statistic.value": "median", "tract-analyze-r.n_clicks": 1,
        "output.value": str(tmp_path / "derivatives"),
    }

    def invoke(prefix, trigger, headers=None):
        key = next(key for key in app.callback_map if key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]

        def arguments(group):
            return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback[group]]

        return client.post("/_dash-update-component", headers=headers, json={
            "output": key,
            "outputs": [{"id": item.component_id, "property": item.component_property} for item in callback["output"]],
            "inputs": arguments("inputs"), "state": arguments("state"), "changedPropIds": [trigger],
        })

    handoff = invoke("tract-analysis.data", "tract-analyze-r.n_clicks")
    assert handoff.status_code == 200
    values["tract-analysis.data"] = handoff.json["response"]["tract-analysis"]["data"]
    navigation = invoke("config.value", "tract-analysis.data").json["response"]
    assert navigation["workspace-view"]["value"] == "analysis"
    opened = invoke("analysis-editor.value", "tract-analysis.data")
    assert opened.status_code == 200
    result = opened.json["response"]
    assert result["analysis-language"]["value"] == "r"
    assert 'statistic <- "median"' in result["analysis-editor"]["value"]
    assert result["analysis-output"]["value"].endswith("derivatives-analysis")
    assert invoke("analysis-editor.value", "analysis-run.n_clicks", {"Origin": "http://example.com"}).status_code == 403


def test_save_script_detects_external_edits_and_preserves_existing_copy(tmp_path):
    import hashlib

    from qmri_neuropipe.lib.workbench_analysis import save_script

    path = tmp_path / "script.py"
    save_script(path, "print(1)\n")
    before = path.read_bytes()
    opened = {"path": str(path), "sha256": hashlib.sha256(before).hexdigest()}
    with pytest.raises(FileExistsError):
        save_script(path, "print(2)\n")
    updated = save_script(path, "print(3)\n", opened)
    assert path.read_text() == "print(3)\n"
    path.write_text("print(4)\n")
    with pytest.raises(ValueError, match="changed on disk"):
        save_script(path, "print(5)\n", updated)
    assert path.read_text() == "print(4)\n"
