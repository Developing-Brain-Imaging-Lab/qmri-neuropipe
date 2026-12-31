"""Tests for reference_selection.reorder (best b0 moved to volume 0)."""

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
from qmri_neuropipe.io.bids import parse_bids_filename
from qmri_neuropipe.io.dmri.bids import find_reversed_phase_groups
from qmri_neuropipe.lib.dmri import eddy as eddy_module
from qmri_neuropipe.lib.dmri import merge as merge_module
from qmri_neuropipe.lib.dmri.b0_first import VOLUME_ORDER_KEY, OptimalB0FirstStep
from qmri_neuropipe.lib.dmri.synb0 import Synb0EstimationStep
from qmri_neuropipe.lib.dmri.tortoise_v4 import TortoiseV4CorrectionStep
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)

SHAPE = (13, 13, 9)
_grid = np.indices(SHAPE, dtype=float)
BRAIN = 100 * np.exp(-sum((_grid[i] - (6, 6, 4)[i]) ** 2 for i in range(3)) / 18.0)


def _dwi(directory: Path, name: str, bvals, bad=(), pe="j-", tag=0.0, seed=0, suffix="dwi", **meta):
    """DWI whose volume v has mean offset ``tag + v``; ``bad`` b0s are noise."""
    rng = np.random.default_rng(seed)
    volumes = [
        (rng.normal(40, 40, SHAPE) if v in bad else BRAIN * (1 if b < 50 else 0.4) + rng.normal(0, 0.3, SHAPE))
        for v, b in enumerate(bvals)
    ]
    data = np.stack(volumes, axis=-1).astype(np.float32)
    data[0, 0, 0] = tag + np.arange(len(bvals))  # labels each volume
    directory.mkdir(parents=True, exist_ok=True)
    img = directory / f"{name}_{suffix}.nii.gz"
    nib.save(nib.Nifti1Image(data, np.eye(4)), img)
    base = directory / f"{name}_{suffix}"
    np.savetxt(f"{base}.bval", np.asarray(bvals, float)[None], fmt="%g")
    np.savetxt(f"{base}.bvec", np.tile(np.arange(len(bvals)) / 10, (3, 1)), fmt="%g")
    np.savetxt(f"{base}.bigdelta", 0.04 + np.arange(len(bvals))[None] / 1000, fmt="%g")
    Path(f"{base}.json").write_text(
        json.dumps({"PhaseEncodingDirection": pe, "TotalReadoutTime": 0.05, **meta})
    )
    return DWIFile(
        parse_bids_filename(img), img, Path(f"{base}.json"), Path(f"{base}.bval"), Path(f"{base}.bvec"),
        Delta=Path(f"{base}.bigdelta"),
    )


def _labels(path) -> list[float]:
    return np.asarray(nib.load(path).dataobj)[0, 0, 0].round().astype(int).tolist()


def _config(tmp_path, preprocessing):
    return PipelineConfig(
        bids_dir=tmp_path, output_dir=tmp_path / "out", config_data={"dmri": {"preprocessing": preprocessing}},
    )


def _step(tmp_path, **kwargs):
    return OptimalB0FirstStep(_config(tmp_path, {}), logging.getLogger(__name__), **kwargs)


def _reorder(**extra):
    return {"method": "eddy", "reference_selection": {"reorder": True}, **extra}


def test_volume_and_all_sidecars_move_together(tmp_path):
    dwi = _dwi(
        tmp_path, "sub-01", [0, 1000, 0, 2000, 0], bad=(0,),
        Delta=[0.040, 0.041, 0.042, 0.043, 0.044], SliceTiming=[0, 1, 2, 3, 4],
    )
    out = _step(tmp_path).run({"dwi_files": [dwi]}, tmp_path / "work")
    result = out["dwi_files"][0]
    order = [2, 0, 1, 3, 4]

    assert _labels(result.img) == order
    np.testing.assert_allclose(np.loadtxt(result.bval), [0, 0, 1000, 2000, 0])
    np.testing.assert_allclose(np.loadtxt(result.bvec)[0], np.array(order) / 10)
    np.testing.assert_allclose(np.loadtxt(result.Delta), 0.04 + np.array(order) / 1000)
    meta = json.loads(result.json.read_text())
    assert meta["Delta"] == [0.042, 0.040, 0.041, 0.043, 0.044]
    assert meta["SliceTiming"] == [0, 1, 2, 3, 4]  # per slice, not per volume
    assert meta[VOLUME_ORDER_KEY] == order
    assert out["dwi_volume_order"] == {str(result.img): order}
    assert result.entities == dwi.entities
    assert _labels(dwi.img) == [0, 1, 2, 3, 4]  # raw data untouched

    # An unchanged input is not rewritten, so later steps keep their caches.
    before = result.img.stat().st_mtime_ns
    again = _step(tmp_path).run({"dwi_files": [dwi]}, tmp_path / "work")
    assert again["dwi_files"][0].img.stat().st_mtime_ns == before
    assert _labels(again["dwi_files"][0].img) == order


def test_series_already_starting_with_the_best_b0_is_not_copied(tmp_path):
    dwi = _dwi(tmp_path, "sub-01", [0, 1000, 0])
    out = _step(tmp_path).run({"dwi_files": [dwi]}, tmp_path / "work")
    assert out["dwi_files"] == [dwi]


def test_integer_data_keep_their_type_and_scaled_data_their_values(tmp_path):
    dwi = _dwi(tmp_path, "sub-01", [0, 1000, 0, 0], bad=(0,))
    values = np.asarray(nib.load(dwi.img).dataobj)
    for dtype, slope in ((np.int16, None), (np.int16, 0.5)):
        image = nib.Nifti1Image(np.round(values).astype(dtype), np.eye(4))
        if slope:
            image = nib.Nifti1Image(np.round(values).astype(np.float32) * slope, np.eye(4))
            image.header.set_data_dtype(dtype)
        nib.save(image, dwi.img)
        source = nib.load(dwi.img).get_fdata()
        result = _step(tmp_path).run({"dwi_files": [dwi]}, tmp_path / "work")["dwi_files"][0]
        loaded = nib.load(result.img)
        np.testing.assert_allclose(loaded.get_fdata(), source[..., [2, 0, 1, 3]], rtol=1e-6)
        if slope is None:
            assert loaded.get_data_dtype() == np.int16


def test_manual_outlier_is_never_chosen(tmp_path):
    dwi = _dwi(tmp_path, "sub-01", [0, 0, 0, 0, 1000], bad=(0,))
    step = _step(tmp_path, manual_outliers={"manual_indices": [1]})
    assert _labels(step.run({"dwi_files": [dwi]}, tmp_path / "work")["dwi_files"][0].img)[0] == 2


@pytest.fixture
def fake_fsl(monkeypatch):
    """Record TOPUP and Eddy inputs without FSL."""
    calls = {}

    def merge(in_files, out_file, **_):
        nib.save(nib.concat_images([nib.load(f) for f in in_files], axis=3), out_file)

    def run_cmd(cmd, label=None, **_):
        args = shlex.split(cmd)
        options = dict(a[2:].split("=", 1) for a in args if a.startswith("--") and "=" in a)
        calls[label] = options
        if label == "topup_smooth":
            Path(args[-1]).write_bytes(Path(args[1]).read_bytes())
        elif label == "topup":
            for suffix in ("_movpar.txt", "_fieldcoef.nii.gz", "_field.nii.gz"):
                Path(options["out"] + suffix).write_text("x")
        elif label == "eddy":
            out = Path(options["out"])
            Path(f"{out}.nii.gz").write_bytes(Path(options["imain"]).read_bytes())
            Path(f"{out}.eddy_rotated_bvecs").write_bytes(Path(options["bvecs"]).read_bytes())

    monkeypatch.setattr(merge_module.fsl, "merge", merge)
    monkeypatch.setattr(fsl, "run_cmd", run_cmd)
    monkeypatch.setattr(fsl, "_check_eddy_supports_nthr", lambda *_: False)

    def mask(self, image, destination, dilation):
        nib.save(nib.Nifti1Image(np.ones(SHAPE, np.uint8), np.eye(4)), destination)
        return destination

    monkeypatch.setattr(eddy_module.EddyCorrectionStep, "_make_mask", mask)
    return calls


def _run(tmp_path, files, preprocessing, groups=None):
    config = _config(tmp_path, preprocessing)
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    context = {
        "subject": "01", "session": None, "dwi_files": files,
        "topup_groups": find_reversed_phase_groups(files) if groups is None else groups,
    }
    workflow.build_pipeline(context)
    work = tmp_path / "work"
    work.mkdir(exist_ok=True)
    return workflow.run(work, context)


def _multi_run(tmp_path):
    """AP run-1 (only a bad b0), PA, and AP run-2 (good b0s at 1 and 3)."""
    raw = tmp_path / "raw"
    return [
        _dwi(raw, "sub-01_dir-AP_run-1", [0, 1000], bad=(0,), tag=0),
        _dwi(raw, "sub-01_dir-PA_run-1", [0, 0], pe="j", tag=2, seed=1),
        _dwi(raw, "sub-01_dir-AP_run-2", [1000, 0, 2000, 0], tag=4, seed=2),
    ]


def test_topup_and_eddy_share_the_best_b0_of_a_merged_series(tmp_path, fake_fsl):
    files = _multi_run(tmp_path)
    context = _run(tmp_path, files, {
        "motion_correction": _reorder(), "distcorr": {"method": "topup"},
    })
    # run-2 holds the best b0 (label 5), so it is merged first.
    order = [5, 4, 6, 7, 0, 1, 2, 3]
    eddy = fake_fsl["eddy"]
    assert _labels(eddy["imain"]) == order
    np.testing.assert_allclose(np.loadtxt(eddy["bvals"]), [0, 1000, 2000, 0, 0, 1000, 0, 0])
    assert "ref_scan_no" not in eddy

    topup = np.asarray(nib.load(fake_fsl["topup"]["imain"]).dataobj)
    assert topup[0, 0, 0].round().tolist() == [5, 7, 0, 2, 3]
    rows = Path(fake_fsl["topup"]["datain"]).read_text().split("\n")[:-1]
    assert [r.startswith("0 -1") for r in rows] == [True, True, True, False, False]
    acqp = Path(eddy["acqp"]).read_text().splitlines()
    index = [int(i) for i in Path(eddy["index"]).read_text().split()]
    assert [acqp[i - 1].startswith("0 -1") for i in index] == [True] * 6 + [False] * 2

    starts = [(Path(i["img"]).name, i["start"], i["stop"]) for i in context["merge_source_info"]]
    assert [s[1:] for s in starts] == [(0, 4), (4, 6), (6, 8)]
    merged_json = json.loads((tmp_path / "work/merge/sub-01_desc-merged_dwi.json").read_text())
    assert merged_json[VOLUME_ORDER_KEY] == order


def test_turning_reordering_off_rebuilds_the_merged_series(tmp_path, fake_fsl):
    files = _multi_run(tmp_path)
    merge_only = {"motion_correction": {"method": "none"}}
    _run(tmp_path, files, {"motion_correction": {"method": "none", "reference_selection": {"reorder": True}}})
    merged = tmp_path / "work/merge/sub-01_desc-merged_dwi.nii.gz"
    assert _labels(merged)[0] == 5
    context = _run(tmp_path, files, merge_only)
    assert _labels(merged) == list(range(8))
    assert "b0_first" not in context


def test_dedicated_fieldmap_topup_starts_from_the_merged_lead_file(tmp_path, fake_fsl):
    raw = tmp_path / "raw"
    runs = [
        _dwi(raw, "sub-01_run-1", [0, 1000], bad=(0,)),
        _dwi(raw, "sub-01_run-2", [1000, 0, 0], tag=2, seed=1),
    ]
    epi = _dwi(raw, "sub-01_dir-PA", [0], pe="j", tag=20, suffix="epi")
    epi.bval = epi.bvec = epi.Delta = None
    groups = [{"inputs": [*runs, epi], "targets": runs}]
    _run(tmp_path, runs, {
        "motion_correction": _reorder(), "distcorr": {"method": "topup"},
    }, groups)
    assert _labels(fake_fsl["eddy"]["imain"]) == [3, 2, 4, 0, 1]
    assert _labels(fake_fsl["topup"]["imain"]) == [3, 4, 0, 20]


def test_manual_outliers_keep_their_acquisition_numbering(tmp_path, fake_fsl):
    dwi = _dwi(tmp_path / "raw", "sub-01", [0, 1000, 2000, 0, 0], bad=(0,))
    _run(tmp_path, [dwi], {
        "motion_correction": _reorder(),
        "outliers": {"enabled": True, "method": "manual", "manual_indices": [0, 2]},
    })
    assert _labels(fake_fsl["eddy"]["imain"]) == [3, 1, 4]


def test_manual_outliers_of_a_reordered_merged_series(tmp_path, fake_fsl):
    context = _run(tmp_path, _multi_run(tmp_path), {
        "motion_correction": _reorder(),
        "outliers": {"enabled": True, "method": "manual", "manual_indices": [2, 6]},
    })
    eddy = fake_fsl["eddy"]
    assert _labels(eddy["imain"]) == [5, 4, 7, 0, 1, 3]
    assert Path(eddy["index"]).read_text().split() == ["1"] * 5 + ["2"]
    assert [(i["start"], i["stop"]) for i in context["merge_source_info"]] == [(0, 3), (3, 5), (5, 6)]


def test_synb0_topup_uses_only_the_first_b0(tmp_path):
    dwi = _dwi(tmp_path, "sub-01", [0, 1000, 0])
    step = Synb0EstimationStep(_config(tmp_path, {}), logging.getLogger(__name__))
    first = step._extract_mean_b0(dwi, tmp_path / "first.nii.gz", first_only=True)
    mean = step._extract_mean_b0(dwi, tmp_path / "mean.nii.gz")
    assert _labels(first) == [0]
    assert _labels(mean) == [1]


def _steps(tmp_path, preprocessing):
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing), logging.getLogger(__name__), None)
    workflow.build_pipeline({"dwi_files": [], "topup_groups": []})
    return workflow.steps


def test_step_is_opt_in_and_runs_first(tmp_path):
    enabled = {"method": "eddy", "reference_selection": {"enabled": True}}
    assert not any(isinstance(s, OptimalB0FirstStep) for s in _steps(tmp_path, {"motion_correction": enabled}))
    assert isinstance(_steps(tmp_path, {"motion_correction": _reorder()})[0], OptimalB0FirstStep)


@pytest.mark.parametrize("method", ["ants", "ants_native", "nifreeze"])
def test_other_backends_use_volume_zero(tmp_path, method):
    steps = _steps(tmp_path, {"motion_correction": _reorder(method=method)})
    assert steps[1].reference_selection["index"] == 0


def test_tortoise_uses_volume_zero(tmp_path):
    steps = _steps(tmp_path, {"tortoise_v4": {"reference_selection": {"reorder": True}}})
    assert isinstance(steps[1], TortoiseV4CorrectionStep)
    assert steps[1].options["b0_id"] == 0
    assert steps[1].options["reference_selection"] == {"enabled": False}


def test_conflicting_reference_settings_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="ref_scan_no"):
        _steps(tmp_path, {"motion_correction": _reorder(), "eddy": {"options": {"ref_scan_no": 4}}})
