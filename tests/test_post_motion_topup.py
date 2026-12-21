"""TOPUP after non-Eddy motion correction, and model-based two-pass correction."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.interfaces import fsl
from qmri_neuropipe.lib.dmri.ants_motion import AntsDiffusionMotionCorrectionStep
from qmri_neuropipe.lib.dmri.apply_topup import PostMotionTopupStep
from qmri_neuropipe.lib.dmri.eddy import EddyCorrectionStep
from qmri_neuropipe.lib.dmri.motion import (
    NiFreezeMotionCorrectionStep,
    ShardMotionCorrectionStep,
)
from qmri_neuropipe.lib.dmri.qc import EddyQuadStep
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)


def _config(tmp_path: Path, preprocessing: dict | None = None) -> PipelineConfig:
    return PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        config_data={"dmri": {"preprocessing": preprocessing or {}}},
    )


def _steps(tmp_path: Path, preprocessing: dict, context: dict) -> list:
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing))
    workflow._add_motion_correction_step(preprocessing, context)
    return workflow.steps


# -- workflow wiring --------------------------------------------------------
@pytest.mark.parametrize(
    ("method", "step_type"),
    [
        ("nifreeze", NiFreezeMotionCorrectionStep),
        ("shoreline", NiFreezeMotionCorrectionStep),
        ("shard", ShardMotionCorrectionStep),
        ("ants", AntsDiffusionMotionCorrectionStep),
        ("ants_native", AntsDiffusionMotionCorrectionStep),
    ],
)
def test_topup_is_applied_after_non_eddy_motion_correction(tmp_path, method, step_type):
    preprocessing = {"motion_correction": {"method": method}, "distcorr": {"method": "topup"}}
    steps = _steps(tmp_path, preprocessing, {"do_topup": True})
    assert [type(step) for step in steps] == [step_type, PostMotionTopupStep]


def test_topup_is_applied_after_eddy_method_nifreeze(tmp_path):
    preprocessing = {"eddy": {"enabled": True, "method": "nifreeze"}}
    steps = _steps(tmp_path, preprocessing, {"do_topup": True})
    assert [type(step) for step in steps] == [NiFreezeMotionCorrectionStep, PostMotionTopupStep]


def test_no_topup_step_without_a_topup_field(tmp_path):
    preprocessing = {"motion_correction": {"method": "nifreeze"}}
    assert [type(s) for s in _steps(tmp_path, preprocessing, {})] == [NiFreezeMotionCorrectionStep]


def test_fsl_eddy_keeps_applying_topup_itself(tmp_path):
    preprocessing = {"motion_correction": {"method": "eddy"}, "eddy": {"method": "eddy"}}
    steps = _steps(tmp_path, preprocessing, {"do_topup": True})
    assert [type(step) for step in steps] == [EddyCorrectionStep, EddyQuadStep]


def test_two_pass_default_second_pass_is_unchanged(tmp_path):
    preprocessing = {"motion_correction": {"method": "eddy"}, "eddy": {"method": "two-pass"}}
    steps = _steps(tmp_path, preprocessing, {"do_topup": True})
    assert [type(step) for step in steps] == [EddyCorrectionStep]
    assert steps[0].method == "two-pass"


@pytest.mark.parametrize(
    ("second_pass", "step_type", "expected"),
    [
        ("nifreeze", NiFreezeMotionCorrectionStep, "nifreeze"),
        ("niifreeze", NiFreezeMotionCorrectionStep, "nifreeze"),
        ("shoreline", NiFreezeMotionCorrectionStep, "shoreline"),
        ("shard", ShardMotionCorrectionStep, None),
    ],
)
def test_two_pass_with_model_based_second_pass(tmp_path, second_pass, step_type, expected):
    preprocessing = {
        "motion_correction": {"method": "eddy", "nifreeze": {"models": ["dti"]}},
        "eddy": {"method": "two-pass", "second_pass": second_pass},
    }
    steps = _steps(tmp_path, preprocessing, {"do_topup": True})
    # FSL Eddy (applies TOPUP) then the model-based stage; no extra TOPUP step.
    assert [type(step) for step in steps] == [EddyCorrectionStep, step_type]
    assert steps[0].method == "eddy"
    if expected:
        assert steps[1].method == expected
    if second_pass == "nifreeze":
        assert steps[1].models == ["dti"]


def test_two_pass_rejects_unknown_second_pass(tmp_path):
    preprocessing = {"eddy": {"enabled": True, "method": "two-pass", "second_pass": "mcflirt"}}
    with pytest.raises(ValueError, match="eddy.second_pass"):
        _steps(tmp_path, preprocessing, {})


# -- PostMotionTopupStep ----------------------------------------------------
def _dwi(tmp_path: Path, n_volumes: int, pe: str = "j-", readout: float = 0.05) -> DWIFile:
    data = np.stack([np.full((3, 4, 5), float(v)) for v in range(n_volumes)], axis=-1)
    img = tmp_path / "sub-01_desc-nifreeze_dwi.nii.gz"
    nib.save(nib.Nifti1Image(data.astype(np.float32), np.eye(4)), img)
    bval = tmp_path / "sub-01_desc-nifreeze_dwi.bval"
    bvec = tmp_path / "sub-01_desc-nifreeze_dwi.bvec"
    sidecar = tmp_path / "sub-01_desc-nifreeze_dwi.json"
    bval.write_text(" ".join(["0"] + ["1000"] * (n_volumes - 1)) + "\n")
    bvec.write_text("\n".join(" ".join(["0.5"] * n_volumes) for _ in range(3)) + "\n")
    sidecar.write_text(json.dumps({"PhaseEncodingDirection": pe, "TotalReadoutTime": readout}))
    return DWIFile(entities={"sub": "01", "desc": "nifreeze", "suffix": "dwi"},
                   img=img, bval=bval, bvec=bvec, json=sidecar)


def _topup(tmp_path: Path, rows: str) -> Path:
    base = tmp_path / "topup" / "topup_group0"
    base.parent.mkdir()
    base.with_name(base.name + "_topup_datain.txt").write_text(rows)
    nib.save(nib.Nifti1Image(np.zeros((3, 4, 5)), np.eye(4)), base.with_name(base.name + "_fieldcoef.nii.gz"))
    base.with_name(base.name + "_movpar.txt").write_text("0 0 0 0 0 0\n")
    return base


@pytest.fixture
def applytopup_calls(monkeypatch):
    calls = []

    def fake(in_file, out_file, *, in_index, **kwargs):
        source = nib.load(str(getattr(in_file, "img", in_file)))
        # Mark each output volume with its row so reassembly order is visible.
        data = np.asarray(source.dataobj, dtype=np.float32) + 100 * in_index
        nib.save(nib.Nifti1Image(data, source.affine), str(out_file))
        calls.append((in_index, source.shape[-1] if source.ndim == 4 else 1))
        return out_file

    monkeypatch.setattr(fsl, "applytopup", fake)
    return calls


def _step(tmp_path):
    return PostMotionTopupStep(_config(tmp_path), logging.getLogger(__name__))


def test_single_pe_series_uses_its_sidecar_row(tmp_path, applytopup_calls):
    dwi = _dwi(tmp_path, 4, pe="j-", readout=0.05)
    base = _topup(tmp_path, "0 1 0 0.05\n0 -1 0 0.05\n")
    result = _step(tmp_path)({"current_image": dwi, "topup_base": str(base)}, output_dir=tmp_path / "work")
    corrected = result["current_image"]
    assert applytopup_calls == [(2, 4)]
    assert corrected.entities["desc"] == "topupcorrected"
    assert corrected.bvec.read_text() == dwi.bvec.read_text()
    meta = json.loads(corrected.json.read_text())
    assert meta["TopupReferenceRows"] == [2]


def test_mixed_pe_series_is_unwarped_per_row_in_acquisition_order(tmp_path, applytopup_calls):
    dwi = _dwi(tmp_path, 4)
    base = _topup(tmp_path, "0 1 0 0.05\n0 -1 0 0.05\n")
    acqp = tmp_path / "acqp.txt"
    index = tmp_path / "index.txt"
    acqp.write_text("0 -1 0 0.05\n0 1 0 0.05\n")
    index.write_text("1 2 1 2\n")
    context = {"current_image": dwi, "topup_map": {str(tmp_path / "other.nii.gz"): str(base)},
               "acqp": acqp, "index": index}
    result = _step(tmp_path)(context, output_dir=tmp_path / "work")
    data = np.asarray(nib.load(str(result["current_image"].img)).dataobj)
    # Volumes 0 and 2 are PE j- (datain row 2), volumes 1 and 3 are j (row 1).
    assert sorted(applytopup_calls) == [(1, 2), (2, 2)]
    assert [float(data[0, 0, 0, v]) for v in range(4)] == [200.0, 101.0, 202.0, 103.0]


def test_synb0_pair_uses_the_acquired_row(tmp_path, applytopup_calls):
    dwi = _dwi(tmp_path, 3, pe="j-", readout=0.0751)
    base = _topup(tmp_path, "0 -1 0 0.075\n0 -1 0 0.000\n")
    _step(tmp_path)({"current_image": dwi, "topup_base": str(base)}, output_dir=tmp_path / "work")
    assert applytopup_calls == [(1, 3)]


def test_missing_topup_result_is_reported(tmp_path, applytopup_calls):
    dwi = _dwi(tmp_path, 3)
    from qmri_neuropipe.core import ProcessingError

    with pytest.raises(ProcessingError, match="No TOPUP result"):
        _step(tmp_path)({"current_image": dwi}, output_dir=tmp_path / "work")
