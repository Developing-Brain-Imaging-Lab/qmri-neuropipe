import logging
from pathlib import Path

import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import ImageFile
from qmri_neuropipe.workflows.pipelines.relaxometry import RelaxometryWorkflow
from qmri_neuropipe.workflows.pipelines.relaxometry_config import RelaxometryConfig


def _workflow(tmp_path: Path, select=None) -> RelaxometryWorkflow:
    data = {"relaxometry": {"inputs": {"select": select}}} if select else {}
    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        config_data=data,
    )
    return RelaxometryWorkflow(
        config, logging.getLogger("test-relax-select"), {}, RelaxometryConfig()
    )


def _file(name: str, **entities) -> ImageFile:
    return ImageFile(img=Path(name), entities={"sub": "01", **entities}, json={})


def _inputs():
    return [
        _file("sub-01_acq-SPGR_run-01_VFA.nii.gz", acq="SPGR", run="01", suffix="VFA"),
        _file("sub-01_acq-SPGR_run-02_VFA.nii.gz", acq="SPGR", run="02", suffix="VFA"),
        _file("sub-01_acq-SSFP_run-01_VFA.nii.gz", acq="SSFP", run="01", suffix="VFA"),
        _file("sub-01_acq-SSFP_run-02_VFA.nii.gz", acq="SSFP", run="02", suffix="VFA"),
        _file("sub-01_acq-afi_TB1AFI.nii.gz", acq="afi", suffix="TB1AFI"),
    ]


def test_selection_keeps_matching_run_and_runless_b1(tmp_path):
    workflow = _workflow(tmp_path, {"run": "02"})
    spgr, ssfp, ir, b1 = workflow._parse_inputs({"relax_files": _inputs()})
    assert [f.entities["run"] for f in spgr] == ["02"]
    assert [f.entities["run"] for f in ssfp] == ["02"]
    assert ir == []
    assert len(b1) == 1  # B1 has no run entity, so it still serves run-02


def test_selection_without_spgr_match_stops(tmp_path):
    workflow = _workflow(tmp_path, {"run": "09"})
    with pytest.raises(ValueError, match="No SPGR inputs matched"):
        workflow._parse_inputs({"relax_files": _inputs()})


def test_pooled_runs_warn_without_selection(tmp_path, caplog):
    workflow = _workflow(tmp_path)
    with caplog.at_level(logging.WARNING, logger="test-relax-select"):
        spgr, ssfp, _, _ = workflow._parse_inputs({"relax_files": _inputs()})
    assert len(spgr) == 2 and len(ssfp) == 2  # unchanged behavior
    assert "SPGR inputs include runs 01, 02" in caplog.text


def test_selection_writes_to_its_own_group_folder(tmp_path):
    workflow = _workflow(tmp_path, {"run": "02"})
    dirs = workflow._setup_directories(
        tmp_path / "out" / "sub-01",
        {"subject": "01"},
        final_output_dir=tmp_path / "out" / "sub-01",
    )
    assert dirs["anat_out_dir"] == tmp_path / "out" / "sub-01" / "anat" / "group-run-02"
    assert dirs["fmap_out_dir"] == tmp_path / "out" / "sub-01" / "fmap" / "group-run-02"
    assert "group-run-02" in dirs["intermediate_dir"].parts


def test_no_selection_keeps_existing_layout(tmp_path):
    workflow = _workflow(tmp_path)
    dirs = workflow._setup_directories(
        tmp_path / "out" / "sub-01",
        {"subject": "01"},
        final_output_dir=tmp_path / "out" / "sub-01",
    )
    assert dirs["anat_out_dir"] == tmp_path / "out" / "sub-01" / "anat"
