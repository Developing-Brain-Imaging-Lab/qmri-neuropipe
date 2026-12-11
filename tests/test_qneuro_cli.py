import json
import os
import shutil

import click
import nibabel as nib
import numpy as np
import pytest
from typer.testing import CliRunner

from qmri_neuropipe import cli, qneuro


def test_qneuro_runs_configured_pipelines_in_order_and_supports_override(tmp_path, monkeypatch):
    bids = tmp_path / "bids"
    (bids / "sub-001" / "ses-02").mkdir(parents=True)
    output = tmp_path / "derivatives"
    config = tmp_path / "study.yaml"
    config.write_text(
        f"bids_dir: {bids}\noutput_dir: {output}\n"
        "pipelines: [anat, diffusion, relaxometry]\n"
    )
    calls = []
    monkeypatch.setattr(cli, "_execute_pipeline", lambda name, _, tasks, *args: calls.append((name, tasks)))
    runner = CliRunner()
    dry_run = runner.invoke(qneuro.app, ["run", "--config", str(config), "--dry-run"])
    assert dry_run.exit_code == 0, dry_run.output
    assert "anat → dmri → relaxometry" in click.unstyle(dry_run.output)
    assert "sub-001/ses-02" in click.unstyle(dry_run.output)
    assert calls == []
    assert not output.exists()

    result = runner.invoke(qneuro.app, ["run", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert calls == [(name, [("001", "02")]) for name in ("anat", "dmri", "relaxometry")]

    calls.clear()
    result = runner.invoke(qneuro.app, ["run", "diffusion", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert calls == [("dmri", [("001", "02")])]


def test_qneuro_rejects_duplicate_aliases_before_creating_outputs(tmp_path):
    config = tmp_path / "study.yaml"
    output = tmp_path / "derivatives"
    config.write_text(f"bids_dir: {tmp_path}\noutput_dir: {output}\npipelines: [dmri, diffusion]\n")
    result = CliRunner().invoke(qneuro.app, ["run", "--config", str(config)])

    assert result.exit_code != 0
    assert "duplicate workflows" in result.output
    assert not output.exists()


def test_fmri_rejects_unimplemented_native_mode_and_runs_once_per_participant(tmp_path, monkeypatch):
    from qmri_neuropipe.core import ConfigurationError, PipelineConfig
    from qmri_neuropipe.workflows.pipelines.fmri_workflow import (
        FmriPrepStep,
        FmriWorkflow,
    )

    with pytest.raises(ConfigurationError, match="fmriprep.enabled"):
        FmriWorkflow(PipelineConfig(output_dir=tmp_path))

    subjects = []
    monkeypatch.setattr(FmriPrepStep, "run", lambda self, context, **kwargs: subjects.append(context["subject"]))
    config = PipelineConfig(output_dir=tmp_path, config_data={"fmriprep": {"enabled": True}})
    stats = FmriWorkflow(config).run(pairs=[("001", "01"), ("001", "02"), ("002", "01")])
    assert stats["n_success"] == 2
    assert subjects == ["001", "002"]


def test_qneuro_exposes_standalone_commands():
    runner = CliRunner()
    for command in (
        ["fit", "noddi"], ["register"], ["convert", "dicom-to-bids"], ["workbench"],
        ["diffusion", "degibbs"], ["diffusion", "topup"],
    ):
        result = runner.invoke(qneuro.app, [*command, "--help"])
        assert result.exit_code == 0, result.output


def test_qneuro_topup_reuses_current_outputs_and_refreshes_changed_metadata(tmp_path, monkeypatch):
    from pathlib import Path

    from qmri_neuropipe.interfaces import fsl

    inputs = []
    for label, phase in (("AP", "j"), ("PA", "j-")):
        image = tmp_path / f"sub-01_dir-{label}_epi.nii.gz"
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4)), image)
        sidecar = image.with_name(image.name.replace(".nii.gz", ".json"))
        sidecar.write_text(json.dumps({"PhaseEncodingDirection": phase, "TotalReadoutTime": 0.05}))
        inputs.append(image)

    prefix = tmp_path / "field map" / "sub-01"
    calls = []

    def fake_run(command, *, label):
        calls.append((command, label))
        if label == "topup":
            for suffix in ("_fieldcoef.nii.gz", "_field.nii.gz", "_movpar.txt"):
                Path(f"{prefix}{suffix}").write_text("test output")

    monkeypatch.setattr(fsl, "run_cmd", fake_run)
    runner = CliRunner()
    args = ["diffusion", "topup", *map(str, inputs), "-o", str(prefix)]
    result = runner.invoke(qneuro.app, args)
    assert result.exit_code == 0, result.output
    datain = Path(f"{prefix}_topup_datain.txt")
    assert datain.read_text().splitlines() == ["0 1 0 0.050000", "0 -1 0 0.050000"]
    assert len(calls) == 2
    result = runner.invoke(qneuro.app, args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 2

    sidecar.write_text(json.dumps({"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.06}))
    result = runner.invoke(qneuro.app, args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 4
    assert datain.read_text().splitlines()[-1] == "0 -1 0 0.060000"


def test_qneuro_diffusion_steps_share_workflow_outputs_and_resume(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import fsl

    dwi = tmp_path / "sub-01_run-1_dwi.nii.gz"
    stem = dwi.name.removesuffix(".nii.gz")
    signal = np.arange(250, dtype=np.float32).reshape(5, 5, 5, 2)
    nib.save(nib.Nifti1Image(signal, np.eye(4)), dwi)
    dwi.with_name(stem + ".bval").write_text("0 1000\n")
    dwi.with_name(stem + ".bvec").write_text("0 1\n0 0\n0 0\n")
    dwi.with_name(stem + ".json").write_text('{"PhaseEncodingDirection": "j"}')
    mask = tmp_path / "mask.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((5, 5, 5), dtype=np.uint8), np.eye(4)), mask)

    runner = CliRunner()
    denoise_args = ["diffusion", "denoise", "-i", str(dwi), "-o", str(tmp_path), "-m", str(mask), "--method", "gaussian"]
    result = runner.invoke(qneuro.app, denoise_args)
    assert result.exit_code == 0, result.output
    base = tmp_path / "denoising" / "sub-01_run-1_desc-denoised_dwi"
    denoised = base.with_suffix(".nii.gz")
    assert denoised.is_file()
    assert base.with_suffix(".bvec").read_text() == "0 1\n0 0\n0 0\n"
    assert json.loads(base.with_suffix(".json").read_text())["PhaseEncodingDirection"] == "j"

    original_mtime = denoised.stat().st_mtime_ns
    result = runner.invoke(qneuro.app, denoise_args)
    assert result.exit_code == 0, result.output
    assert denoised.stat().st_mtime_ns == original_mtime
    denoised.write_bytes(b"incomplete result")
    result = runner.invoke(qneuro.app, denoise_args)
    assert result.exit_code == 0, result.output
    assert nib.load(denoised).shape == (5, 5, 5, 2)

    from qmri_neuropipe.interfaces import mrtrix

    def fake_degibbs(in_file, out_file, **kwargs):
        assert kwargs["force"]
        shutil.copyfile(in_file, out_file)
        return out_file

    monkeypatch.setattr(mrtrix, "mrdegibbs", fake_degibbs)
    result = runner.invoke(qneuro.app, ["diffusion", "degibbs", "-i", str(denoised), "-o", str(tmp_path)])
    assert result.exit_code == 0, result.output
    gibbs = tmp_path / "gibbs" / "sub-01_run-1_desc-denoisedGibbs_dwi.bvec"
    assert gibbs.read_bytes() == base.with_suffix(".bvec").read_bytes()

    calls = []

    def fake_eddy(in_file, out_file, **kwargs):
        calls.append(kwargs)
        assert in_file.img == denoised
        shutil.copyfile(in_file.img, out_file)
        gradient = out_file.with_name(out_file.name.replace(".nii.gz", ".bvec"))
        gradient.write_text("0 0\n0 1\n0 0\n")
        gradient.with_suffix(".eddy_rotated_bvecs").write_bytes(gradient.read_bytes())
        return type(in_file)(in_file.entities, out_file, in_file.json, in_file.bval, gradient)

    monkeypatch.setattr(fsl, "eddy", fake_eddy)
    eddy_args = ["diffusion", "eddy", "-i", str(denoised), "-o", str(tmp_path), "-m", str(mask)]
    result = runner.invoke(qneuro.app, eddy_args)
    assert result.exit_code == 0, result.output
    assert calls[0]["mask"] == mask
    base = tmp_path / "eddy" / "sub-01_run-1_desc-eddycorrected_dwi"
    assert base.with_suffix(".bvec").read_text() == "0 0\n0 1\n0 0\n"
    assert base.with_suffix(".bval").read_text() == "0 1000\n"
    result = runner.invoke(qneuro.app, eddy_args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1

    newer = base.with_suffix(".nii.gz").stat().st_mtime_ns + 1
    os.utime(mask, ns=(newer, newer))
    result = runner.invoke(qneuro.app, eddy_args)
    assert result.exit_code == 0, result.output
    assert len(calls) == 2


def test_qneuro_lists_diffusion_and_relaxometry_fits():
    result = CliRunner().invoke(qneuro.app, ["fit", "--help"])
    assert result.exit_code == 0, result.output
    for command in (
        "dti", "dki", "noddi", "fwe-dti", "sandi", "microglia", "dmipy", "nexi", "mapmri", "csd",
        "despot1", "despot1-hifi", "despot2", "despot2-fm", "mcdespot", "jsr",
    ):
        assert command in result.output


def test_qneuro_mcdespot_routes_pool_and_gpu_options(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import relaxometry

    input_file = tmp_path / "input.nii.gz"
    input_file.touch()
    params = tmp_path / "params.json"
    params.write_text("{}")
    output = tmp_path / "map.nii.gz"
    calls = []

    def fit(**kwargs):
        calls.append(kwargs)
        output.touch()
        return {"vfm": output}

    monkeypatch.setattr(relaxometry, "fit_mcdespot", fit)
    result = CliRunner().invoke(qneuro.app, [
        "fit", "mcdespot", "--spgr", str(input_file), "--ssfp", str(input_file),
        "--b1", str(input_file), "--params", str(params), "-o", str(tmp_path),
        "--cuda", "--n-gpus", "2", "--model", "3pool",
    ])
    assert result.exit_code == 0, result.output
    assert calls[0]["cuda"] is True
    assert calls[0]["extra_options"] == {"model": "3pool", "ngpu": 2}
    assert calls[0]["t1_file"] is None
