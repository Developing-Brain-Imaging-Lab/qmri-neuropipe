"""Eddy acqparams/index for mixed phase-encoding inputs (single file and merged runs)."""

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.io.bids import parse_bids_filename
from qmri_neuropipe.io.dmri.bids import build_acqp_index
from qmri_neuropipe.lib.dmri import merge as merge_module
from qmri_neuropipe.lib.dmri.merge import MergeStep


def _dwi(directory: Path, name: str, n_vols: int, meta: dict, shape=(4, 6, 3)) -> DWIFile:
    img = directory / f"{name}_dwi.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((*shape, n_vols), np.float32), np.eye(4)), img)
    bval = img.with_name(f"{name}_dwi.bval")
    bvec = img.with_name(f"{name}_dwi.bvec")
    np.savetxt(bval, np.r_[0, [1000] * (n_vols - 1)][None], fmt="%g")
    np.savetxt(bvec, np.zeros((3, n_vols)), fmt="%g")
    sidecar = img.with_name(f"{name}_dwi.json")
    sidecar.write_text(json.dumps(meta))
    return DWIFile(img=img, entities=parse_bids_filename(img), bval=bval, bvec=bvec, json=sidecar)


@pytest.fixture
def dwi_dir(tmp_path):
    directory = tmp_path / "sub-01" / "dwi"
    directory.mkdir(parents=True)
    return directory


def _merge(tmp_path, monkeypatch, files):
    def fake_merge(in_files, out_file, **kwargs):
        nib.save(nib.concat_images([nib.load(f) for f in in_files], axis=3), out_file)

    monkeypatch.setattr(merge_module.fsl, "merge", fake_merge)
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "out", config_data={})
    context = MergeStep(config, logging.getLogger(__name__)).run({"dwi_files": files}, tmp_path / "out")
    acqp = Path(context["acqp"]).read_text().split("\n")
    index = Path(context["index"]).read_text().split()
    return context, acqp, index


def test_merged_runs_get_one_acqp_row_per_distinct_pe_and_readout(tmp_path, monkeypatch, dwi_dir):
    files = [
        _dwi(dwi_dir, "sub-01_dir-AP_run-1", 3, {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}),
        _dwi(dwi_dir, "sub-01_dir-PA_run-1", 2, {"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}),
        _dwi(dwi_dir, "sub-01_dir-AP_run-2", 4, {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.06}),
        _dwi(dwi_dir, "sub-01_dir-AP_run-3", 2, {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}),
    ]
    _, acqp, index = _merge(tmp_path, monkeypatch, files)
    assert acqp == ["0 -1 0 0.050000", "0 1 0 0.050000", "0 -1 0 0.060000"]
    assert index == ["1"] * 3 + ["2"] * 2 + ["3"] * 4 + ["1"] * 2


def test_merged_readout_falls_back_to_echo_spacing_on_pe_axis(tmp_path, monkeypatch, dwi_dir):
    files = [
        _dwi(dwi_dir, "sub-01_dir-LR_run-1", 2, {"PhaseEncodingDirection": "i-", "EffectiveEchoSpacing": 0.0005}),
        _dwi(dwi_dir, "sub-01_dir-RL_run-1", 2, {"PhaseEncodingDirection": "i", "EffectiveEchoSpacing": 0.0005}),
    ]
    _, acqp, index = _merge(tmp_path, monkeypatch, files)
    assert acqp == ["-1 0 0 0.001500", "1 0 0 0.001500"]  # 0.0005 * (4 - 1)
    assert index == ["1", "1", "2", "2"]


def test_merged_index_length_matches_merged_volumes(tmp_path, monkeypatch, dwi_dir):
    files = [
        _dwi(dwi_dir, "sub-01_dir-AP_run-1", 5, {"PhaseEncodingDirection": "j-", "TotalReadoutTime": 0.05}),
        _dwi(dwi_dir, "sub-01_dir-PA_run-1", 3, {"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}),
    ]
    context, _, index = _merge(tmp_path, monkeypatch, files)
    assert len(index) == nib.load(context["dwi_files"][0].img).shape[3] == 8


@pytest.mark.parametrize(
    "ped, expected",
    [("j", "0 1 0"), ("j-", "0 -1 0"), ("i", "1 0 0"), ("i-", "-1 0 0")],
)
def test_single_file_acqp_follows_json_direction(tmp_path, dwi_dir, ped, expected):
    dwi = _dwi(dwi_dir, "sub-01_dir-AP_run-1", 3, {"PhaseEncodingDirection": ped, "TotalReadoutTime": 0.04})
    acqp, index = build_acqp_index(dwi.json, dwi.img, dwi.entities, support_dir=tmp_path / "support")
    assert acqp.read_text() == f"{expected} 0.040000\n"
    assert index.read_text().split() == ["1", "1", "1"]


def test_single_file_readout_from_echo_spacing(tmp_path, dwi_dir):
    dwi = _dwi(dwi_dir, "sub-01_dir-AP_run-1", 2, {"PhaseEncodingDirection": "j-", "EffectiveEchoSpacing": 0.0006})
    acqp, _ = build_acqp_index(dwi.json, dwi.img, dwi.entities, support_dir=tmp_path / "support")
    assert acqp.read_text() == "0 -1 0 0.003000\n"  # 0.0006 * (6 - 1)
