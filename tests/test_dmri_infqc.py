import csv
import logging

import click
import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core import PipelineConfig, ValidationError
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.lib.dmri import infqc
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)


@pytest.mark.parametrize("remove", [False, True])
def test_infqc_runs_before_merge_and_keeps_gradients_aligned(tmp_path, monkeypatch, remove):
    model = tmp_path / "fold1"
    model.mkdir()
    (model / "saved_model.pb").touch()
    config = PipelineConfig(
        bids_dir=tmp_path,
        output_dir=tmp_path / "derivatives",
        config_data={"dmri": {"preprocessing": {"outliers": {
            "enabled": True, "method": "infqc", "model_path": str(model), "remove": remove,
        }}}},
    )
    image = tmp_path / "sub-01_run-01_dwi.nii.gz"
    data = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
    nib.save(nib.Nifti1Image(data, np.eye(4)), image)
    bval, bvec = tmp_path / "dwi.bval", tmp_path / "dwi.bvec"
    bval.write_text("0 1000 2000\n")
    bvec.write_text("0 1 0\n0 0 1\n0 0 0\n")
    dwi = DWIFile({"sub": "01", "run": "01", "suffix": "dwi"}, image, bval=bval, bvec=bvec)
    context = {"subject": "01", "dwi_files": [dwi, dwi], "current_image": dwi}
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    workflow.build_pipeline(context)
    step, merge = workflow.steps[:2]
    assert isinstance(step, infqc.InfQCStep)
    assert type(merge).__name__ == "MergeStep"
    monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.5, 0.9, 0.1]))

    result = step.run(context, tmp_path / "work")
    report, = config.output_dir.rglob("*_infqc.tsv")
    with report.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["flagged"] for row in rows] == ["0", "1", "0"]
    cleaned = result["current_image"]

    def unexpected_inference(*args):
        pytest.fail("infQC reran despite complete cached outputs")

    monkeypatch.setattr(infqc, "score_volumes", unexpected_inference)
    context["current_image"] = dwi
    assert step.run(context, tmp_path / "work")["current_image"].img == cleaned.img

    if remove:
        np.testing.assert_array_equal(nib.load(cleaned.img).get_fdata(), data[..., [0, 2]])
        np.testing.assert_array_equal(np.loadtxt(cleaned.bval), [0, 2000])
        np.testing.assert_array_equal(np.loadtxt(cleaned.bvec), [[0, 0], [0, 1], [0, 0]])
        context["current_image"] = dwi
        cleaned.bvec.unlink()
        monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.9, 0.1, 0.1]))
        with pytest.raises(ValidationError, match="no b=0"):
            step.run(context, tmp_path / "work")
        from qmri_neuropipe.lib.dmri.qc_review import load_review, save_review

        rescue = save_review(report, "01", None, [{"index": 0, "action": "keep", "reason": "Usable b=0"}],
                             reviewer="Tester")
        assert load_review(rescue)["excluded"] == []
    else:
        assert cleaned is dwi
        step.threshold = 0.95
        monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.5, 0.9, 0.1]))
        step.run(context, tmp_path / "work")
        with report.open() as stream:
            assert all(row["flagged"] == "0" for row in csv.DictReader(stream, delimiter="\t"))


def test_infqc_prepares_native_axes_with_centered_padding():
    volume = np.arange(8).reshape(2, 2, 2)
    prepared = infqc.prepare_volume(volume)
    assert prepared.shape == (128, 128, 70, 1)
    np.testing.assert_allclose(prepared[63:65, 63:65, 34:36, 0], volume / 7)
    assert np.count_nonzero(prepared) == 7


def test_reviewed_diffusion_dry_run_and_retry_preserve_original(tmp_path, monkeypatch):
    import json

    from typer.testing import CliRunner

    from qmri_neuropipe import qneuro
    from qmri_neuropipe.lib.dmri.qc_review import save_review

    bids = tmp_path / "bids"
    directory = bids / "sub-01" / "ses-02" / "dwi"
    directory.mkdir(parents=True)
    (bids / "sub-01" / "ses-03").mkdir()
    (bids / "dataset_description.json").write_text('{"Name":"QC test","BIDSVersion":"1.9.0"}')
    stem = "sub-01_ses-02_run-01_dwi"
    image = directory / f"{stem}.nii.gz"
    data = np.arange(32, dtype=np.float32).reshape(2, 2, 2, 4)
    nib.save(nib.Nifti1Image(data, np.eye(4)), image)
    (directory / f"{stem}.bval").write_text("0 1000 2000 1000\n")
    (directory / f"{stem}.bvec").write_text("0 1 0 0\n0 0 1 0\n0 0 0 1\n")
    (directory / f"{stem}.bigdelta").write_text("0.03 0.04 0.05 0.06\n")
    (directory / f"{stem}.delta").write_text("0.01 0.02 0.03 0.04\n")
    model = tmp_path / "model"
    model.mkdir()
    (model / "saved_model.pb").touch()
    derivatives = tmp_path / "derivatives"
    yaml = tmp_path / "study.yaml"
    yaml.write_text(
        f"bids_dir: {bids}\noutput_dir: {derivatives}\nsave_intermediates: true\n"
        "dmri:\n  preprocessing:\n"
        "    brain_masking: {enabled: false}\n    biascorr: {enabled: false}\n"
        f"    outliers: {{enabled: true, method: infqc, remove: true, model_path: '{model}'}}\n"
    )
    runner = CliRunner()
    args = ["run", "dmri", "--config", str(yaml)]
    monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.1, 0.9, 0.1, 0.1]))
    result = runner.invoke(qneuro.app, [*args, "-p", "01", "-s", "02"])
    assert result.exit_code == 0, result.output
    report, = derivatives.rglob("*_infqc.tsv")
    original_files = {path: path.stat().st_mtime_ns for path in derivatives.rglob("*") if path.is_file()}

    with pytest.raises(ValueError, match="no b=0"):
        save_review(report, "01", "02", [{"index": 0, "action": "exclude", "reason": "motion"}], reviewer="Tester")
    review = save_review(report, "01", "02", [
        {"index": 1, "action": "keep", "reason": "No motion on review"},
        {"index": 2, "action": "exclude", "reason": "Slice dropout"},
    ], reviewer="Tester")
    args += ["--infqc-review", str(review)]

    def unexpected_inference(*args):
        pytest.fail("A reviewed acquisition should use its recorded scores")

    monkeypatch.setattr(infqc, "score_volumes", unexpected_inference)
    rejected = runner.invoke(qneuro.app, [*args, "-s", "03", "--dry-run"])
    assert rejected.exit_code != 0
    dry_run = runner.invoke(qneuro.app, [*args, "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert "Exclude original indices" in click.unstyle(dry_run.output)
    assert "sub-01/ses-02" in click.unstyle(dry_run.output)
    assert "ses-03" not in click.unstyle(dry_run.output)
    assert not list(tmp_path.glob("derivatives-qcreview-*"))

    result = runner.invoke(qneuro.app, args)
    assert result.exit_code == 0, result.output
    reviewed_dir, = tmp_path.glob("derivatives-qcreview-*")
    reviewed_report, = reviewed_dir.rglob("*_infqc.tsv")
    with reviewed_report.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["flagged"] for row in rows] == ["0", "1", "0", "0"]
    assert [row["excluded"] for row in rows] == ["0", "0", "1", "0"]
    assert rows[2]["review_reason"] == "Slice dropout"
    provenance = json.loads(reviewed_report.with_suffix(".json").read_text())
    filtered = provenance["filtered"]
    np.testing.assert_array_equal(nib.load(filtered["img"][0]).get_fdata(), data[..., [0, 1, 3]])
    np.testing.assert_array_equal(np.loadtxt(filtered["bval"][0]), [0, 1000, 1000])
    np.testing.assert_array_equal(np.loadtxt(filtered["bvec"][0]), [[0, 1, 0], [0, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(np.loadtxt(filtered["Delta"][0]), [.03, .04, .06])
    np.testing.assert_allclose(np.loadtxt(filtered["delta"][0]), [.01, .02, .04])

    final, = [path for path in reviewed_dir.glob("sub-*/ses-*/dwi/*_dwi.nii.gz") if "preproc" in path.name]
    final.unlink()
    report_time = reviewed_report.stat().st_mtime_ns
    resumed = runner.invoke(qneuro.app, args)
    assert resumed.exit_code == 0, resumed.output
    assert reviewed_report.stat().st_mtime_ns == report_time
    assert final.exists()
    np.testing.assert_array_equal(nib.load(final).get_fdata(), data[..., [0, 1, 3]])
    assert all(path.stat().st_mtime_ns == mtime for path, mtime in original_files.items())

    (directory / f"{stem}.bval").write_text("0 1000 1900 1000\n")
    stale = runner.invoke(qneuro.app, [*args, "--dry-run"])
    assert stale.exit_code != 0
    assert "changed since reviewing" in stale.output
