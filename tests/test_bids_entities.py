"""BIDS entity parsing, naming order, input ordering and merged DWI names."""

import json
import logging

import nibabel as nib
import numpy as np

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.io.bids import (
    BIDS_ENTITY_ORDER,
    bids_collect_series,
    bids_find,
    build_bids_name,
    parse_bids_filename,
)
from qmri_neuropipe.io.dmri.bids import bids_find_dwi
from qmri_neuropipe.lib.dmri import merge as merge_module
from qmri_neuropipe.lib.dmri.merge import MergeStep

# rules.entities from the BIDS 1.11.2 schema.
SPEC_ORDER = (
    "sub", "tpl", "ses", "cohort", "sample", "task", "tracksys", "acq", "nuc",
    "voi", "ce", "trc", "stain", "rec", "dir", "run", "mod", "echo", "flip",
    "inv", "mt", "part", "proc", "hemi", "space", "split", "recording", "chunk",
    "atlas", "seg", "scale", "res", "den", "label",
)


def _rename(name, **changes):
    entities = parse_bids_filename(name)
    entities.update(changes)
    return build_bids_name(entities)


def test_entity_order_matches_bids_schema():
    assert BIDS_ENTITY_ORDER == SPEC_ORDER


def test_desc_is_written_last_and_spec_order_kept():
    assert (
        _rename("sub-01_ses-1_acq-spgr_flip-3_run-2_VFA.nii.gz", desc="preproc")
        == "sub-01_ses-1_acq-spgr_run-2_flip-3_desc-preproc_VFA.nii.gz"
    )
    assert (
        _rename("sub-01_dir-AP_run-1_space-T1w_model-DTI_desc-FA_dwimap.nii.gz")
        == "sub-01_dir-AP_run-1_space-T1w_model-DTI_desc-FA_dwimap.nii.gz"
    )


def test_source_entities_are_kept_so_outputs_do_not_collide():
    mag = _rename("sub-01_acq-mp2rage_inv-1_part-mag_MP2RAGE.nii.gz", desc="preproc")
    phase = _rename("sub-01_acq-mp2rage_inv-1_part-phase_MP2RAGE.nii.gz", desc="preproc")
    assert mag == "sub-01_acq-mp2rage_inv-1_part-mag_desc-preproc_MP2RAGE.nii.gz"
    assert mag != phase


def test_absent_optional_entities_are_not_added():
    assert _rename("sub-01_dwi.nii.gz", desc="preproc") == "sub-01_desc-preproc_dwi.nii.gz"


def test_non_bids_keys_are_dropped():
    assert _rename("sub-01_foo-bar_run-1_dwi.nii.gz") == "sub-01_run-1_dwi.nii.gz"


def _touch_dwi(directory, names):
    directory.mkdir(parents=True, exist_ok=True)
    for name in names:
        (directory / f"{name}_dwi.nii.gz").touch()


def test_inputs_are_found_in_bids_order_with_numeric_runs(tmp_path):
    names = ["sub-01_dir-AP_run-10", "sub-01_dir-PA_run-1", "sub-01_dir-AP_run-2", "sub-01_dir-AP_run-1"]
    _touch_dwi(tmp_path / "dwi", names)
    found = [d.img.name for d in bids_find_dwi(tmp_path / "dwi", derive_timing_sidecars=False)]
    assert found == [
        "sub-01_dir-AP_run-1_dwi.nii.gz",
        "sub-01_dir-AP_run-2_dwi.nii.gz",
        "sub-01_dir-AP_run-10_dwi.nii.gz",
        "sub-01_dir-PA_run-1_dwi.nii.gz",
    ]


def test_bids_find_order_is_fixed_by_entities_not_filesystem(tmp_path):
    _touch_dwi(tmp_path, ["sub-01_run-3", "sub-01_run-1", "sub-01_run-2"])
    assert [e["run"] for e in bids_find(tmp_path, suffix="dwi")] == ["1", "2", "3"]


def test_series_differing_only_by_echo_or_part_are_kept_apart(tmp_path):
    anat = tmp_path / "sub-01" / "anat"
    anat.mkdir(parents=True)
    for name in ("echo-1_part-mag", "echo-1_part-phase", "echo-2_part-mag"):
        (anat / f"sub-01_{name}_MEGRE.nii.gz").touch()
    series = bids_collect_series(tmp_path, suffix="MEGRE")
    assert [(s["entities"]["echo"], s["entities"]["part"]) for s in series] == [
        ("1", "mag"), ("1", "phase"), ("2", "mag"),
    ]


def _dwi(directory, name, ped):
    img = directory / f"{name}_dwi.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 6, 3, 2), np.float32), np.eye(4)), img)
    bval, bvec, sidecar = (img.with_name(f"{name}_dwi{ext}") for ext in (".bval", ".bvec", ".json"))
    np.savetxt(bval, [[0, 1000]], fmt="%g")
    np.savetxt(bvec, np.zeros((3, 2)), fmt="%g")
    sidecar.write_text(json.dumps({"PhaseEncodingDirection": ped, "TotalReadoutTime": 0.05}))
    return DWIFile(img=img, entities=parse_bids_filename(img), bval=bval, bvec=bvec, json=sidecar)


def _merged_name(tmp_path, monkeypatch, names):
    directory = tmp_path / "dwi"
    directory.mkdir()
    files = [_dwi(directory, name, "j-" if "AP" in name else "j") for name in names]
    monkeypatch.setattr(
        merge_module.fsl,
        "merge",
        lambda in_files, out_file, **kw: nib.save(
            nib.concat_images([nib.load(f) for f in in_files], axis=3), out_file
        ),
    )
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "out", config_data={})
    context = MergeStep(config, logging.getLogger(__name__)).run({"dwi_files": files}, tmp_path / "out")
    return context["dwi_files"][0].img.name


def test_merged_name_drops_entities_that_differ(tmp_path, monkeypatch):
    name = _merged_name(
        tmp_path, monkeypatch,
        ["sub-01_acq-b1000_dir-AP_run-1", "sub-01_acq-b2000_dir-PA_run-2"],
    )
    assert name == "sub-01_desc-merged_dwi.nii.gz"


def test_merged_name_keeps_entities_shared_by_all_inputs(tmp_path, monkeypatch):
    name = _merged_name(
        tmp_path, monkeypatch,
        ["sub-01_ses-1_acq-multishell_dir-AP_run-1", "sub-01_ses-1_acq-multishell_dir-PA_run-1"],
    )
    assert name == "sub-01_ses-1_acq-multishell_run-1_desc-merged_dwi.nii.gz"
