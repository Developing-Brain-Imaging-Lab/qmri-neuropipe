"""Every output of a subject/session is recorded with the run that wrote it."""

import hashlib
import json
import os
import time
from datetime import datetime, timedelta

import pytest

from qmri_neuropipe.core import BasePipeline, PipelineConfig
from qmri_neuropipe.core.layout import RUN_ID_ENV
from qmri_neuropipe.core.output_provenance import update_outputs_manifest
from qmri_neuropipe.core.provenance import software_versions


class _Pipeline(BasePipeline):
    writes = {"anat/sub-01_desc-preproc_T1w.nii.gz": b"t1"}

    @property
    def name(self):
        return "manifest-test"

    @property
    def version(self):
        return "1.0"

    def _initialize_pipeline(self):
        pass

    def process_subject(self, subject, session=None):
        root = self._get_output_dir(subject, session)
        for relative, payload in self.writes.items():
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
        if self.config.models_dir:
            model = self.config.models_dir / root.relative_to(self.config.output_dir) / "dwi" / "sub-01_model-DTI_FA.nii.gz"
            model.parent.mkdir(parents=True, exist_ok=True)
            model.write_bytes(b"fa")


def _pipeline(tmp_path, run_id, monkeypatch, **extra):
    monkeypatch.setenv(RUN_ID_ENV, run_id)
    bids = tmp_path / "bids"
    raw = bids / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_bytes(b"raw")
    config = PipelineConfig(bids_dir=bids, output_dir=tmp_path / "out", config_data=extra or None)
    return _Pipeline(config)


def _manifest(tmp_path):
    return json.loads((tmp_path / "out" / "provenance" / "sub-01_provenance.json").read_text())


def test_manifest_records_outputs_inputs_and_the_run(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path, "RUN1", monkeypatch)
    pipeline._process_subject_with_subject_log("01", None)

    manifest = _manifest(tmp_path)
    entry = manifest["outputs"]["sub-01/anat/sub-01_desc-preproc_T1w.nii.gz"]
    assert entry["sha256"] == hashlib.sha256(b"t1").hexdigest()
    assert entry["run_id"] == "RUN1"
    assert not any("/log/" in key for key in manifest["outputs"]), "logs are not outputs"
    run = manifest["runs"]["RUN1"]
    assert run["status"] == "complete"
    assert run["config_sha256"] == pipeline.provenance.provenance["config_sha256"]
    assert run["pipeline"]["version"] == "1.0"
    assert run["inputs"] == [{
        "path": "sub-01/anat/sub-01_T1w.nii.gz", "size_bytes": 3,
        "sha256": hashlib.sha256(b"raw").hexdigest(),
    }]
    assert "numpy" in run["software"]


def test_rerun_keeps_old_entries_and_drops_deleted_files(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path, "RUN1", monkeypatch)
    pipeline.writes = {"anat/a.nii.gz": b"a", "anat/b.nii.gz": b"b"}
    pipeline._process_subject_with_subject_log("01", None)
    root = tmp_path / "out" / "sub-01"
    old = time.time() - 3600
    os.utime(root / "anat" / "a.nii.gz", (old, old))
    (root / "anat" / "b.nii.gz").unlink()

    rerun = _pipeline(tmp_path, "RUN2", monkeypatch)
    rerun.writes = {"anat/c.nii.gz": b"c"}
    rerun._process_subject_with_subject_log("01", None)

    outputs = _manifest(tmp_path)["outputs"]
    assert outputs["sub-01/anat/c.nii.gz"]["run_id"] == "RUN2"
    assert outputs["sub-01/anat/a.nii.gz"]["run_id"] == "RUN1"
    assert "sub-01/anat/b.nii.gz" not in outputs
    assert set(_manifest(tmp_path)["runs"]) == {"RUN1", "RUN2"}


def test_unchanged_files_are_not_hashed_again(tmp_path, monkeypatch):
    from qmri_neuropipe.core import output_provenance

    target = tmp_path / "sub-01" / "x.nii.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"x")
    calls = []
    real = output_provenance.sha256_file
    monkeypatch.setattr(output_provenance, "sha256_file", lambda p: calls.append(p) or real(p))
    kwargs = dict(
        subject="01", session=None, output_root=tmp_path / "sub-01", output_base=tmp_path,
        run_record={}, started=datetime.now() - timedelta(hours=1),
    )
    manifest = tmp_path / "sub-01" / "sub-01_provenance.json"
    update_outputs_manifest(manifest, run_id="A", **kwargs)
    update_outputs_manifest(manifest, run_id="B", **kwargs)
    assert calls == [target]


def test_files_from_before_provenance_have_no_run(tmp_path):
    target = tmp_path / "sub-01" / "old.nii.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old")
    old = time.time() - 7200
    os.utime(target, (old, old))
    manifest = update_outputs_manifest(
        tmp_path / "sub-01" / "sub-01_provenance.json", subject="01", session=None,
        output_root=tmp_path / "sub-01", output_base=tmp_path, run_id="NEW",
        run_record={}, started=datetime.now(),
    )
    assert json.loads(manifest.read_text())["outputs"]["sub-01/old.nii.gz"]["run_id"] is None


def test_models_dir_outputs_are_listed_separately(tmp_path, monkeypatch):
    pipeline = _pipeline(tmp_path, "RUN1", monkeypatch)
    pipeline.config.models_dir = tmp_path / "models"
    pipeline._process_subject_with_subject_log("01", None)
    manifest = _manifest(tmp_path)
    assert manifest["model_outputs"]["sub-01/dwi/sub-01_model-DTI_FA.nii.gz"]["sha256"] == hashlib.sha256(b"fa").hexdigest()


@pytest.mark.parametrize("settings, exists, hashed", [
    ({"outputs": False}, False, False),
    ({"checksums": False}, True, False),
])
def test_manifest_settings(tmp_path, monkeypatch, settings, exists, hashed):
    pipeline = _pipeline(tmp_path, "RUN1", monkeypatch, provenance=settings)
    pipeline._process_subject_with_subject_log("01", None)
    path = tmp_path / "out" / "provenance" / "sub-01_provenance.json"
    assert path.exists() == exists
    if exists:
        manifest = json.loads(path.read_text())
        assert all("sha256" not in e for e in manifest["outputs"].values()) == (not hashed)
        assert all("sha256" not in e for e in manifest["runs"]["RUN1"]["inputs"])


def test_software_versions_are_cached_and_complete():
    first = software_versions()
    assert first is software_versions()
    names = dict(first)
    for key in ("numpy", "nibabel", "dipy", "fsl", "ants", "mrtrix3", "freesurfer"):
        assert key in names
    assert names["numpy"] not in {"not installed", "unknown"}
