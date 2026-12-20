"""Phase 1 (P1): per-subject provenance is written and traceable."""

import hashlib
import json
from datetime import datetime

import pytest

from qmri_neuropipe.core import BasePipeline, PipelineConfig
from qmri_neuropipe.core.provenance import (
    ProvenanceTracker,
    runtime_identity,
    sha256_json,
)


class _Pipeline(BasePipeline):
    fail = False

    @property
    def name(self):
        return "prov-test"

    @property
    def version(self):
        return "9.9.9"

    def _initialize_pipeline(self):
        pass

    def process_subject(self, subject, session=None):
        source = self.config.output_dir / "in.txt"
        source.write_text("data", encoding="utf-8")
        self.provenance.log_step("StepA", {"img": str(source)}, {"result": "x"}, {"k": 1})
        if self.fail:
            raise RuntimeError("boom")


def _pipeline(tmp_path, fail=False):
    (tmp_path / "bids").mkdir()
    config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out")
    pipeline = _Pipeline(config)
    pipeline.fail = fail
    return pipeline


def _provenance_files(tmp_path):
    """Run records in ``log/<run_id>/`` (the subject output manifest is separate)."""
    return sorted(
        path for path in (tmp_path / "out").rglob("*_provenance.json")
        if path.parent.parent.name == "log"
    )


def test_successful_subject_writes_provenance_beside_its_log(tmp_path):
    pipeline = _pipeline(tmp_path)
    pipeline._process_subject_with_subject_log("01", "02")

    [path] = _provenance_files(tmp_path)
    assert path.parent.parent.name == "log"
    assert path.name == "sub-01_ses-02_prov-test_provenance.json"
    record = json.loads(path.read_text())
    assert (record["subject"], record["session"]) == ("01", "02")
    assert record["execution"]["status"] == "complete"
    assert record["execution"]["error"] is None
    assert record["pipeline"]["version"] == "9.9.9"
    assert record["config_sha256"] == sha256_json(pipeline.config.to_dict())
    assert record["runtime"]["code"]["package_version"]
    [step] = record["steps"]
    assert step["inputs"]["img"]["checksum"] == hashlib.sha256(b"data").hexdigest()
    assert step["inputs"]["img"]["checksum_algorithm"] == "sha256"


def test_failed_subject_still_writes_provenance_and_reraises(tmp_path):
    pipeline = _pipeline(tmp_path, fail=True)
    with pytest.raises(RuntimeError, match="boom"):
        pipeline._process_subject_with_subject_log("01", None)

    [path] = _provenance_files(tmp_path)
    record = json.loads(path.read_text())
    assert record["execution"]["status"] == "failed"
    assert record["execution"]["error"] == "RuntimeError: boom"


def test_each_subject_record_holds_only_its_own_steps(tmp_path):
    tracker = ProvenanceTracker(tmp_path, "p", "1")
    tracker.log_step("first", {}, {}, {})
    start = tracker.step_count()
    tracker.log_step("second", {}, {}, {})

    path = tracker.save_run(
        tmp_path / "run.json", subject="01", session=None,
        status="complete", started=datetime.now(), first_step=start,
    )
    assert [step["step"] for step in json.loads(path.read_text())["steps"]] == ["second"]
    assert not list(tmp_path.glob(".run.json.*")), "temporary file left behind"


def test_provenance_save_failure_never_stops_a_run(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path)

    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pipeline.provenance, "save_run", broken)
    pipeline._process_subject_with_subject_log("01", None)  # must not raise


def test_runtime_identity_reads_the_container_variables(monkeypatch):
    monkeypatch.setenv("QMRI_CONTAINER_IMAGE", "/images/qmri.sif")
    monkeypatch.setenv("QMRI_CONTAINER_SHA256", "ab" * 32)
    container = runtime_identity()["container"]
    assert container["image"] == "/images/qmri.sif"
    assert container["sha256"] == "ab" * 32


def test_runtime_identity_without_a_container(monkeypatch):
    for name in ("QMRI_CONTAINER_IMAGE", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER"):
        monkeypatch.delenv(name, raising=False)
    assert runtime_identity()["container"] is None


def test_container_digest_is_cached_until_the_image_changes(tmp_path, monkeypatch):
    from qmri_neuropipe import container_runner

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    image = tmp_path / "qmri.sif"
    image.write_bytes(b"v1")

    calls = []
    real_sha256 = hashlib.sha256

    def counting_sha256(*args, **kwargs):
        calls.append(1)
        return real_sha256(*args, **kwargs)

    monkeypatch.setattr(container_runner.hashlib, "sha256", counting_sha256)
    first = container_runner.container_image_sha256(str(image))
    second = container_runner.container_image_sha256(str(image))
    assert first == second == real_sha256(b"v1").hexdigest()
    assert len(calls) == 1

    image.write_bytes(b"version-2")
    assert container_runner.container_image_sha256(str(image)) == real_sha256(b"version-2").hexdigest()
    assert len(calls) == 2
    assert container_runner.container_image_sha256("library://lab/qmri:latest") == ""


def test_container_command_passes_image_and_digest(tmp_path):
    from qmri_neuropipe import container_runner

    args = container_runner.build_parser().parse_args([
        "--container-image", str(tmp_path / "qmri.sif"),
        "--config", str(tmp_path / "config.yaml"),
        "--bids-dir", str(tmp_path / "bids"),
        "--output-dir", str(tmp_path / "out"),
    ])
    args.container_sha256 = "cd" * 32
    command = container_runner.build_container_command(
        args=args, runtime="apptainer", support_dir=tmp_path,
        config_name="config.yaml", fs_license_name="", subject="01", session="",
    )
    assert f"QMRI_CONTAINER_IMAGE={tmp_path / 'qmri.sif'}" in command
    assert f"QMRI_CONTAINER_SHA256={'cd' * 32}" in command
    assert command.index(f"QMRI_CONTAINER_SHA256={'cd' * 32}") < command.index(str(tmp_path / "qmri.sif"))
