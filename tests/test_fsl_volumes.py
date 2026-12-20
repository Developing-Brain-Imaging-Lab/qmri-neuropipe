"""FSL FAST/FIRST volume step (FSL commands mocked)."""

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from qmri_neuropipe.interfaces import fsl
from qmri_neuropipe.lib.anat.fsl_volumes import FSLVolumesStep, volumes_table
from qmri_neuropipe.workflows.pipelines.anat_config import parse_anatomical_config

AFFINE = np.diag([2.0, 2.0, 2.0, 1.0])  # 8 mm³ voxels


def _save(path, data):
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), AFFINE), str(path))
    return path


@pytest.fixture
def fake_fsl(monkeypatch):
    calls = {"fast": [], "first": []}

    def fake_fast(in_files, out_base, img_type=1, num_classes=3, **_):
        calls["fast"].append((str(in_files), img_type, num_classes))
        for i, value in enumerate((0.25, 0.5, 1.0)):  # CSF, GM, WM
            _save(f"{out_base}_pve_{i}.nii.gz", np.full((4, 4, 4), value))
        _save(f"{out_base}_seg.nii.gz", np.ones((4, 4, 4)))

    def fake_first(in_file, out_dir, structures="all", method="auto", **_):
        calls["first"].append((str(in_file), structures, method))
        out_dir.mkdir(parents=True, exist_ok=True)
        seg = np.zeros((4, 4, 4))
        seg[0, 0, :2] = 17  # Left_Hippocampus: 2 voxels
        seg[1, 1, 0] = 53   # Right_Hippocampus: 1 voxel
        stem = in_file.name.removesuffix(".nii.gz")
        combined = _save(out_dir / f"{stem}_all_fast_firstseg.nii.gz", seg)
        return {"combined": combined}

    monkeypatch.setattr(fsl, "fast", fake_fast)
    monkeypatch.setattr(fsl, "first", fake_first)
    return calls


def _context(tmp_path, with_mask=True):
    t1 = _save(tmp_path / "sub-01_ses-1_desc-preproc_T1w.nii.gz", np.ones((4, 4, 4)))
    ctx = {"subject": "01", "session": "1", "preprocessed_t1w": t1}
    if with_mask:
        mask = np.zeros((4, 4, 4))
        mask[:2] = 1
        ctx["brain_mask"] = _save(tmp_path / "mask.nii.gz", mask)
    return ctx


def test_step_writes_fast_and_first_tables(tmp_path, fake_fsl):
    ctx = _context(tmp_path)
    out = tmp_path / "out"
    ctx = FSLVolumesStep({}, fast_img_type="T1").run(ctx, out)

    # FAST ran on the masked T1w; FIRST on the whole-head T1w.
    fast_input = fake_fsl["fast"][0][0]
    assert fast_input.endswith("_brain.nii.gz")
    assert nib.load(fast_input).get_fdata().sum() == 32
    assert fake_fsl["first"][0][0] == str(ctx["preprocessed_t1w"])

    assert ctx["fast_volumes"] == {
        "CSF_Volume_mm3": 128.0, "GM_Volume_mm3": 256.0, "WM_Volume_mm3": 512.0, "TIV_mm3": 896.0,
    }
    assert ctx["first_volumes"]["Left_Hippocampus_Volume_mm3"] == 16.0
    assert ctx["first_volumes"]["Right_Hippocampus_Volume_mm3"] == 8.0

    fast_tsv = ctx["roi_stats_files"]["fast"]
    assert fast_tsv.name == "sub-01_ses-1_desc-fast_stats.tsv"
    assert fast_tsv.with_suffix(".json").is_file()
    table = pd.read_csv(fast_tsv, sep="\t")
    assert set(table["roi_name"]) == {"CSF", "GM", "WM", "TIV"}
    assert set(table["metric"]) == {"Volume"}
    assert ctx["roi_stats_files"]["first"].name == "sub-01_ses-1_desc-first_stats.tsv"


def test_step_prefers_skull_stripped_t1w_and_honours_switches(tmp_path, fake_fsl):
    ctx = _context(tmp_path, with_mask=False)
    ctx["preprocessed_t1w_brain"] = _save(tmp_path / "brain.nii.gz", np.ones((4, 4, 4)))
    FSLVolumesStep({}, first=False, fast_num_classes=2).run(ctx, tmp_path / "out")
    assert fake_fsl["fast"] == [(str(tmp_path / "brain.nii.gz"), 1, 2)]
    assert fake_fsl["first"] == []
    assert "first" not in ctx["roi_stats_files"]


def test_first_options_are_passed(tmp_path, fake_fsl):
    ctx = _context(tmp_path)
    FSLVolumesStep({}, fast=False, first_structures="L_Hipp,R_Hipp", first_method="none").run(ctx, tmp_path / "o")
    assert fake_fsl["first"][0][1:] == ("L_Hipp,R_Hipp", "none")
    assert fake_fsl["fast"] == []


def test_missing_t1w_and_bad_image_type_are_rejected(tmp_path):
    from qmri_neuropipe.core import ValidationError

    with pytest.raises(ValidationError, match="preprocessed T1w"):
        FSLVolumesStep({}).run({}, tmp_path)
    with pytest.raises(ValueError, match="fast_img_type"):
        FSLVolumesStep({}, fast_img_type="flair")


def test_volumes_table_strips_units():
    table = volumes_table({"GM_Volume_mm3": 1.0, "TIV_mm3": 2.0})
    assert list(table["roi_name"]) == ["GM", "TIV"]


def test_config_and_workflow_add_the_step():
    cfg = parse_anatomical_config({"anat": {"fsl_volumes": {"enabled": True, "first": False}}})
    assert cfg.fsl_volumes == {"enabled": True, "first": False}
    assert parse_anatomical_config({}).fsl_volumes == {}
    with pytest.raises(ValueError, match="fsl_volumes"):
        parse_anatomical_config({"anat": {"fsl_volumes": ["fast"]}})


def test_anat_workflow_skips_step_in_per_image_loop():
    from qmri_neuropipe.workflows.pipelines import anat

    assert anat.FSLVolumesStep in anat.T1W_SKIP and anat.FSLVolumesStep in anat.T2W_SKIP


def test_anat_workflow_runs_fsl_volumes_stage(tmp_path, fake_fsl):
    import logging

    from qmri_neuropipe.core.config import PipelineConfig
    from qmri_neuropipe.workflows.pipelines.anat import AnatPreprocessingWorkflow

    config = PipelineConfig(
        bids_dir=tmp_path / "bids", output_dir=tmp_path / "derivatives", skip_existing=False,
        config_data={"anat": {"fsl_volumes": {"enabled": True, "first_method": "fast"}}},
    )
    workflow = AnatPreprocessingWorkflow(config, logging.getLogger(__name__), None)
    step = next(s for s in workflow.steps if isinstance(s, FSLVolumesStep))
    assert step.first_method == "fast"

    context, metrics = workflow._run_fsl_volumes(tmp_path / "work", _context(tmp_path), None, [])
    assert metrics[-1]["Step"] == "FSLVolumes" and metrics[-1]["Status"] == "Completed"
    assert context["roi_stats_files"]["fast"].is_file()
    assert context["roi_stats_files"]["first"].is_file()
    assert not context.get("errors")
