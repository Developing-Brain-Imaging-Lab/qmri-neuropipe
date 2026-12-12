"""Tests for dmri.preprocessing.distcorr.topup_inputs (TOPUP input selection)."""

import json
import logging
import shlex
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.interfaces import fsl
from qmri_neuropipe.io.dmri.bids import (
    bids_find_epi_fieldmaps,
    find_reversed_phase_groups,
)
from qmri_neuropipe.lib.dmri.topup import TopupStep
from qmri_neuropipe.lib.dmri.topup_inputs import (
    TOPUP_INPUT_MODES,
    prepare_topup_inputs,
    resolve_topup_input_mode,
)

SUB, SES = "sub-28774", "ses-05"
DWI_NAME = f"{SUB}_{SES}_acq-dsi_dwi"
INTENDED = f"bids::{SUB}/{SES}/dwi/{DWI_NAME}.nii.gz"


def _write(path, data, affine, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), path)
    sidecar = path.with_name(path.name.replace(".nii.gz", ".json"))
    sidecar.write_text(json.dumps({"TotalReadoutTime": 0.07, **metadata}))
    return sidecar


def _volumes(values, shape=(4, 4, 4)):
    return np.stack([np.full(shape, value) for value in values], axis=-1)


def _dsi_session(tmp_path, *, reference=True, reversed_shift=0.0, reversed_shape=(4, 4, 4)):
    """DSI DWI (PE j) plus fmap b=0s with the same (j) and opposite (j-) PE."""
    session = tmp_path / SUB / SES
    img = session / "dwi" / f"{DWI_NAME}.nii.gz"
    sidecar = _write(img, _volumes([1, 2, 3, 4, 5]), np.eye(4), PhaseEncodingDirection="j")
    bval = img.with_name(f"{DWI_NAME}.bval")
    bval.write_text("0 1000 5 2000 3000\n")
    bvec = img.with_name(f"{DWI_NAME}.bvec")
    bvec.write_text("0 1 0 1 0\n0 0 0 0 1\n0 0 1 0 0\n")
    dwi = DWIFile({"sub": "28774", "ses": "05", "acq": "dsi", "suffix": "dwi"}, img, sidecar, bval, bvec)
    fmap = session / "fmap"
    if reference:
        _write(
            fmap / f"{SUB}_{SES}_acq-dsi_dir-reference_epi.nii.gz", _volumes([10, 11]), np.eye(4),
            PhaseEncodingDirection="j", IntendedFor=INTENDED,
        )
    affine = np.eye(4)
    affine[0, 3] = reversed_shift
    _write(
        fmap / f"{SUB}_{SES}_acq-dsi_dir-reversed_epi.nii.gz", _volumes([20, 21], reversed_shape), affine,
        PhaseEncodingDirection="j-", IntendedFor=INTENDED,
    )
    epis = bids_find_epi_fieldmaps(fmap)
    return dwi, epis


def _group(dwi, epis, **kwargs):
    groups = find_reversed_phase_groups([dwi], epi_files=epis, **kwargs)
    assert len(groups) == 1
    return groups[0]


def _run_topup(inputs, base):
    fsl.topup(inputs, base)
    imain = nib.load(str(base.with_name(base.name + "_topup_imain.nii.gz"))).get_fdata()
    datain = base.with_name(base.name + "_topup_datain.txt").read_text().splitlines()
    return [float(imain[0, 0, 0, i]) for i in range(imain.shape[-1])], datain


@pytest.fixture(autouse=True)
def _no_fsl(monkeypatch):
    monkeypatch.setattr(fsl, "run_cmd", lambda *args, **kwargs: None)


def test_mode_defaults_to_all_and_rejects_unknown_values():
    assert TOPUP_INPUT_MODES == ("all", "fmap_only", "fmap_align_b0", "fmap_register")
    assert resolve_topup_input_mode(None) == "all"
    assert resolve_topup_input_mode({}) == "all"
    assert resolve_topup_input_mode({"topup_inputs": " FMAP_Only "}) == "fmap_only"
    with pytest.raises(ValueError, match="topup_inputs must be one of"):
        resolve_topup_input_mode({"topup_inputs": "fmap"})


def test_all_mode_keeps_the_dwi_b0s_and_both_fieldmaps(tmp_path):
    dwi, epis = _dsi_session(tmp_path)
    group = _group(dwi, epis)
    inputs = prepare_topup_inputs(group["inputs"], group["targets"], "all", tmp_path / "work")
    assert inputs == group["inputs"]
    values, datain = _run_topup(inputs, tmp_path / "topup")
    # DWI b0s (vol 0 and the b=5 vol 2), then the j and j- fieldmaps.
    assert values == [1, 3, 10, 11, 20, 21]
    assert datain == ["0 1 0 0.070000"] * 4 + ["0 -1 0 0.070000"] * 2


def test_fmap_only_uses_just_the_dedicated_b0s_same_pe_first(tmp_path, caplog):
    dwi, epis = _dsi_session(tmp_path)
    group = _group(dwi, epis)
    group["inputs"] = [group["inputs"][0], *reversed(group["inputs"][1:])]  # j- listed first
    with caplog.at_level(logging.WARNING):
        inputs = prepare_topup_inputs(group["inputs"], group["targets"], "fmap_only", tmp_path / "work")
    assert "not corrected" in caplog.text
    values, datain = _run_topup(inputs, tmp_path / "topup")
    assert values == [10, 11, 20, 21]
    assert datain == ["0 1 0 0.070000"] * 2 + ["0 -1 0 0.070000"] * 2


def test_fmap_align_b0_replaces_the_same_pe_volume_when_balanced(tmp_path):
    dwi, epis = _dsi_session(tmp_path)
    group = _group(dwi, epis)
    inputs = prepare_topup_inputs(group["inputs"], group["targets"], "fmap_align_b0", tmp_path / "work")
    values, datain = _run_topup(inputs, tmp_path / "topup")
    # The first DWI b0 (value 1) replaces the first dir-reference volume and leads.
    assert values == [1, 11, 20, 21]
    assert datain == ["0 1 0 0.070000"] * 2 + ["0 -1 0 0.070000"] * 2


def test_fmap_align_b0_prepends_when_only_reversed_fieldmaps_exist(tmp_path, caplog):
    dwi, epis = _dsi_session(tmp_path, reference=False)
    group = _group(dwi, epis)
    with caplog.at_level(logging.WARNING):
        inputs = prepare_topup_inputs(group["inputs"], group["targets"], "fmap_align_b0", tmp_path / "work")
    assert "not balanced" in caplog.text  # one j volume against two j- volumes
    values, datain = _run_topup(inputs, tmp_path / "topup")
    assert values == [1, 20, 21]
    assert datain == ["0 1 0 0.070000", "0 -1 0 0.070000", "0 -1 0 0.070000"]


def test_fmap_modes_warn_when_contrast_differs(tmp_path, caplog):
    dwi, epis = _dsi_session(tmp_path)
    dwi.json.write_text(json.dumps({"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.07, "EchoTime": 0.09}))
    for epi in epis:
        meta = json.loads(epi.json.read_text())
        epi.json.write_text(json.dumps({**meta, "EchoTime": 0.06}))
    group = _group(dwi, epis)
    with caplog.at_level(logging.WARNING):
        prepare_topup_inputs(group["inputs"], group["targets"], "fmap_align_b0", tmp_path / "work")
    assert "EchoTime differs" in caplog.text


def test_fieldmap_on_another_grid_is_grouped_only_for_fmap_register(tmp_path):
    dwi, epis = _dsi_session(tmp_path, reversed_shift=2.0, reversed_shape=(5, 5, 4))
    # Default: the j- fieldmap is off-grid, so no opposite-PE partner is left.
    assert find_reversed_phase_groups([dwi], epi_files=epis) == []
    resampled = _group(dwi, epis, resample_epi=True)
    assert len(resampled["inputs"]) == 3


def test_fmap_register_aligns_the_same_pe_fieldmap_and_applies_it_to_both(tmp_path, monkeypatch):
    dwi, epis = _dsi_session(tmp_path, reversed_shift=2.0, reversed_shape=(5, 5, 4))
    group = _group(dwi, epis, resample_epi=True)
    calls = []

    def fake_flirt(in_file, ref_file, out_file, omat=None, dof=6, cost="normmi", extra_args="", **kwargs):
        calls.append({"in": Path(in_file.img).name, "ref": Path(ref_file.img), "omat": omat,
                      "dof": dof, "cost": cost, "args": shlex.split(extra_args)})
        source = nib.load(str(in_file.img)).get_fdata()
        ref = nib.load(str(ref_file.img))
        # Resample onto the reference grid; one negative voxel checks clamping.
        data = np.full(ref.shape, source.mean())
        data[0, 0, 1] = -1
        nib.save(nib.Nifti1Image(data, ref.affine), str(out_file))
        if omat:
            Path(omat).write_text("1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n")
        return out_file, omat

    monkeypatch.setattr(fsl, "flirt", fake_flirt)
    inputs = prepare_topup_inputs(
        group["inputs"], group["targets"], "fmap_register", tmp_path / "work",
        registration={"cost": "normcorr"},
    )

    register, *applies = calls
    assert register["in"].endswith("dir-reference_epi_vol-000.nii.gz")
    assert register["ref"].name.startswith("dwi_")  # the first DWI b0
    assert (register["omat"], register["dof"], register["cost"]) == (
        tmp_path / "work" / "fmap_to_dwi_b0.mat", 6, "normcorr",
    )
    assert len(applies) == 4
    for call in applies:
        assert call["args"][:3] == ["-applyxfm", "-init", str(tmp_path / "work" / "fmap_to_dwi_b0.mat")]
        assert call["args"][3:] == ["-interp", "spline"]
    for item in inputs:
        image = nib.load(str(item.img))
        assert image.shape == (4, 4, 4)  # DWI grid
        assert image.get_fdata().min() >= 0
    values, datain = _run_topup(inputs, tmp_path / "topup")
    assert values == [10, 11, 20, 21]
    assert datain == ["0 1 0 0.070000"] * 2 + ["0 -1 0 0.070000"] * 2


def test_fmap_register_needs_a_same_pe_fieldmap(tmp_path):
    dwi, epis = _dsi_session(tmp_path, reference=False)
    group = _group(dwi, epis)
    with pytest.raises(ValueError, match="fmap_align_b0"):
        prepare_topup_inputs(group["inputs"], group["targets"], "fmap_register", tmp_path / "work")


def test_effective_echo_spacing_readout_survives_resampling(tmp_path):
    dwi, epis = _dsi_session(tmp_path)
    for epi in epis:
        meta = json.loads(epi.json.read_text())
        del meta["TotalReadoutTime"]
        epi.json.write_text(json.dumps({**meta, "EffectiveEchoSpacing": 0.01}))
    group = _group(dwi, epis)
    inputs = prepare_topup_inputs(group["inputs"], group["targets"], "fmap_only", tmp_path / "work")
    for item in inputs:
        meta = json.loads(item.json.read_text())
        assert meta["TotalReadoutTime"] == pytest.approx(0.03)  # 0.01 * (4 - 1)
        assert "IntendedFor" not in meta


def test_group_without_dedicated_fieldmaps_is_unchanged(tmp_path):
    dwi, _ = _dsi_session(tmp_path)
    reverse_img = tmp_path / "rev.nii.gz"
    reverse_json = _write(reverse_img, _volumes([7, 8]), np.eye(4), PhaseEncodingDirection="j-")
    reverse_bval = tmp_path / "rev.bval"
    reverse_bval.write_text("0 1000\n")
    reverse = DWIFile({"sub": "28774", "ses": "05", "acq": "dsi"}, reverse_img, reverse_json, reverse_bval)
    inputs = [dwi, reverse]
    for mode in TOPUP_INPUT_MODES:
        assert prepare_topup_inputs(inputs, inputs, mode, tmp_path / mode) == inputs


def test_dwis_merged_into_the_target_are_not_field_sources(tmp_path):
    dwi, epis = _dsi_session(tmp_path)
    group = _group(dwi, epis)
    merged = tmp_path / "merged_dwi.nii.gz"
    inputs = prepare_topup_inputs(group["inputs"], [merged, dwi.img], "fmap_only", tmp_path / "work")
    assert all("dir-" in Path(item.img).name for item in inputs)


def _topup_step(tmp_path, distcorr):
    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        config_data={"dmri": {"preprocessing": {"distcorr": {"method": "topup", **distcorr}}}},
    )
    return TopupStep(config, logging.getLogger(__name__))


@pytest.mark.parametrize(("distcorr", "expected"), [
    ({}, [1, 3, 10, 11, 20, 21]),
    ({"topup_inputs": "all"}, [1, 3, 10, 11, 20, 21]),
    ({"topup_inputs": "fmap_align_b0"}, [1, 11, 20, 21]),
    ({"topup_inputs": "fmap_only", "coregister_inputs": True}, [10, 11, 20, 21]),
])
def test_topup_step_passes_the_selected_inputs(tmp_path, monkeypatch, distcorr, expected):
    dwi, epis = _dsi_session(tmp_path)
    group = _group(dwi, epis)
    seen = {}

    def fake_topup(inputs, out_base, **kwargs):
        inputs = list(inputs)
        seen["values"] = [
            float(value)
            for item in inputs
            for value in np.atleast_1d(
                nib.load(str(item.img)).get_fdata()[0, 0, 0]
            )[_b0_mask(item)]
        ]
        return out_base

    monkeypatch.setattr(fsl, "topup", fake_topup)
    step = _topup_step(tmp_path, distcorr)
    context = {"do_topup": True, "topup_groups": [group], "native_fieldmap_plan": True}
    result = step.run(context, output_dir=tmp_path / "work")

    assert seen["values"] == expected
    assert set(result["topup_map"]) == {dwi.img}


def _b0_mask(item):
    if item.bval and Path(item.bval).is_file():
        return np.atleast_1d(np.loadtxt(item.bval)) < 50
    return slice(None)


def test_topup_step_leaves_merged_acquisition_rows_alone(tmp_path, monkeypatch):
    dwi, epis = _dsi_session(tmp_path)
    group = {**_group(dwi, epis), "acqp": tmp_path / "acqp.txt", "index": tmp_path / "index.txt"}
    step = _topup_step(tmp_path, {"topup_inputs": "fmap_only"})
    assert step._select_topup_inputs(group, group["inputs"], group["targets"], {}, {"topup_inputs": "fmap_only"},
                                     tmp_path / "work") is None
