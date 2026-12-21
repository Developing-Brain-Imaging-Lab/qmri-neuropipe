"""NiFreeze, SHORELine and SHARD motion-correction backends."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.interfaces import shard
from qmri_neuropipe.interfaces.nifreeze import (
    auto_model,
    normalize_model_name,
    shelling_scheme,
)
from qmri_neuropipe.interfaces.shoreline import (
    fit_radial_order,
    shore_coefficient_count,
    shore_prediction_weights,
)
from qmri_neuropipe.lib.dmri.motion import (
    NiFreezeMotionCorrectionStep,
    NiiFreezeStep,
    ShardMotionCorrectionStep,
    b0_split,
    framewise_displacement,
    gradient_rotation,
    motion_parameters,
    rotate_fsl_bvecs,
    world_rotation_to_fsl,
)
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)


def _rot_z(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_y(degrees: float) -> np.ndarray:
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def _directions(count: int, seed: int = 4) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(count, 3))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _config(tmp_path: Path, preprocessing: dict | None = None) -> PipelineConfig:
    return PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        config_data={"dmri": {"preprocessing": preprocessing or {}}},
    )


# -- gradient frames and motion summaries ----------------------------------
def test_fsl_frame_rotation_is_the_same_for_ras_and_las_storage():
    rotation = _rot_y(10.0) @ _rot_z(20.0)
    ras = world_rotation_to_fsl(rotation, np.diag([2.0, 2.0, 2.0, 1.0]))
    las = world_rotation_to_fsl(rotation, np.diag([-2.0, 2.0, 2.0, 1.0]))
    flip = np.diag([-1.0, 1.0, 1.0])
    # FSL b-vectors do not change when the x storage order flips.
    np.testing.assert_allclose(ras, las, atol=1e-12)
    np.testing.assert_allclose(las, flip @ rotation @ flip, atol=1e-12)


def test_gradient_follows_the_inverse_motion_and_ignores_shear():
    motion = np.eye(4)
    motion[:3, :3] = _rot_z(15.0) @ np.array([[1.0, 0.05, 0.0], [0.0, 1.02, 0.0], [0.0, 0.0, 1.0]])
    motion[:3, 3] = [1.0, -2.0, 0.5]
    rotation = gradient_rotation(motion, np.diag([-2.0, 2.0, 2.0, 1.0]))
    assert np.allclose(rotation @ rotation.T, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1.0)
    expected = world_rotation_to_fsl(_rot_z(-15.0), np.diag([-2.0, 2.0, 2.0, 1.0]))
    # A small shear moves the polar rotation by about half the shear angle (~1.4 deg).
    residual = np.degrees(np.arccos(np.clip((np.trace(rotation @ expected.T) - 1) / 2, -1, 1)))
    assert residual < 2.0


def test_rotate_fsl_bvecs_keeps_b0_columns_and_unit_norm():
    bvecs = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]])
    rotated = rotate_fsl_bvecs(bvecs, {1: _rot_z(90.0), 2: _rot_z(90.0)})
    np.testing.assert_allclose(rotated[:, 0], 0.0)
    np.testing.assert_allclose(rotated[:, 1], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rotated[:, 2], [-1.0, 0.0, 0.0], atol=1e-12)


def test_motion_parameters_and_framewise_displacement():
    first, second = np.eye(4), np.eye(4)
    second[:3, :3] = _rot_z(np.rad2deg(0.01))
    second[:3, 3] = [0.5, 0.0, -0.25]
    params = motion_parameters(np.stack([first, second]))
    np.testing.assert_allclose(params[1], [0.5, 0.0, -0.25, 0.0, 0.0, 0.01], atol=1e-9)
    np.testing.assert_allclose(framewise_displacement(params), [0.0, 0.75 + 50 * 0.01])


def test_b0_split_never_goes_below_nifreeze_threshold():
    b0, dwi = b0_split(np.array([0, 5, 30, 1000, 2000]), threshold=5)
    assert b0.tolist() == [0, 1, 2] and dwi.tolist() == [3, 4]


def test_model_names_and_automatic_choice():
    assert normalize_model_name("B0") == "trivial"
    assert normalize_model_name("3dSHORE") == "shoreline"
    with pytest.raises(ValueError):
        normalize_model_name("tensorflow")
    assert shelling_scheme([0, 1000, 1005, 995]) == "single-shell"
    assert auto_model([0, 1000, 2000]) == "dki"
    assert auto_model(np.linspace(0, 4000, 60)) == "gqi"


# -- SHORELine predictor ----------------------------------------------------
def test_shore_order_shrinks_to_the_available_samples():
    assert [shore_coefficient_count(order) for order in (2, 4, 6, 8)] == [7, 22, 50, 95]
    assert fit_radial_order(6, 60) == 6
    assert fit_radial_order(6, 30) == 4
    assert fit_radial_order(7, 200) == 6


def test_shore_weights_predict_a_held_out_isotropic_signal():
    directions = _directions(60)
    bvals = np.repeat([1000.0, 2000.0, 3000.0], 20)
    gradients = np.column_stack([directions, bvals])
    signal = np.exp(-bvals * 0.8e-3)
    fit = np.vstack([gradients[1:], [0.0, 0.0, 0.0, 0.0]])
    samples = np.concatenate([signal[1:], [1.0]])
    weights = shore_prediction_weights(fit, gradients[0])
    assert weights.shape == (60,)
    assert abs(weights @ samples - signal[0]) / signal[0] < 0.02


def test_shoreline_model_predicts_inside_the_mask_only():
    pytest.importorskip("nifreeze")
    from qmri_neuropipe.interfaces.shoreline import ShoreLineModel

    directions = _directions(40)
    bvals = np.repeat([1000.0, 2000.0], 20)
    shape = (4, 4, 3)
    mask = np.zeros(shape, dtype=bool)
    mask[1:3, 1:3, :] = True
    s0 = np.full(shape, 100.0)
    volumes = np.stack([s0 * np.exp(-b * 0.7e-3) for b in bvals])
    class FakeDWI(SimpleNamespace):
        def __len__(self):
            return len(self.dataobj)

    dataset = FakeDWI(
        dataobj=volumes,
        gradients=np.column_stack([directions, bvals]),
        bzero=s0,
        brainmask=mask,
        shape3d=shape,
    )
    model = ShoreLineModel(dataset)
    predicted = model.fit_predict(5)
    assert predicted.shape == shape
    assert np.all(predicted[~mask] == 0)
    np.testing.assert_allclose(predicted[mask], volumes[5][mask], rtol=0.03)
    assert model.fit_predict(None) is None


# -- NiFreeze step, with ANTs replaced by known transforms ------------------
def _phantom_dwi(tmp_path: Path, affine: np.ndarray) -> tuple[DWIFile, np.ndarray, np.ndarray]:
    grid = np.indices((14, 14, 10), dtype=float)
    center = (6.5, 6.5, 4.5)
    blob = np.exp(-sum((grid[i] - center[i]) ** 2 for i in range(3)) / 12.0)
    directions = _directions(12, seed=11)
    bvals = np.array([0, 1000, 1000, 1000, 1000, 0, 1000, 1000, 1000, 1000, 1000, 1000, 1000, 0, 1000.0])
    bvecs = np.zeros((3, bvals.size))
    bvecs[:, bvals > 0] = directions.T
    volumes = []
    for index, b in enumerate(bvals):
        if b == 0:
            volumes.append(1000.0 * blob + 50.0)
        else:
            g = bvecs[:, index]
            adc = 0.4e-3 + 1.2e-3 * g[0] ** 2
            volumes.append(1000.0 * blob * np.exp(-b * adc) + 50.0)
    data = np.stack(volumes, axis=-1).astype(np.float32)
    image = tmp_path / "sub-01_dwi.nii.gz"
    nib.save(nib.Nifti1Image(data, affine), image)
    bval = tmp_path / "sub-01_dwi.bval"
    bvec = tmp_path / "sub-01_dwi.bvec"
    np.savetxt(bval, bvals[None, :], fmt="%g")
    np.savetxt(bvec, bvecs, fmt="%.8f")
    sidecar = tmp_path / "sub-01_dwi.json"
    sidecar.write_text(json.dumps({"PhaseEncodingDirection": "j-"}))
    dwi = DWIFile(entities={"sub": "01", "suffix": "dwi"}, img=image, json=sidecar, bval=bval, bvec=bvec)
    return dwi, bvals, bvecs


def _mock_registration(monkeypatch, dwi_motion: np.ndarray):
    pytest.importorskip("nifreeze")
    import nifreeze.estimator as estimator

    calls = []

    def fake_run_registration(fixed, moving, index, workdir, **kwargs):
        calls.append(kwargs.get("ants_config"))
        matrix = np.eye(4) if kwargs.get("ants_config") == "b0-to-b0_level0" else dwi_motion
        return SimpleNamespace(matrix=matrix)

    monkeypatch.setattr(estimator, "_run_registration", fake_run_registration)
    return calls


@pytest.mark.parametrize("method", ["nifreeze", "shoreline"])
def test_model_step_keeps_series_order_and_rotates_dw_bvecs(tmp_path: Path, monkeypatch, method):
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [14.0, -14.0, -10.0]
    dwi, bvals, bvecs = _phantom_dwi(tmp_path, affine)
    motion = np.eye(4)
    motion[:3, :3] = _rot_z(3.0)
    calls = _mock_registration(monkeypatch, motion)

    options = {"seed": 7, "n_jobs": 1}
    if method == "shoreline":
        options["iterations"] = 1
    step = NiFreezeMotionCorrectionStep(
        _config(tmp_path), method=method, options=options,
        reference_selection={"b0_threshold": 50},
    )
    context = step.run({"current_image": dwi}, tmp_path / "out", nthreads=1)

    result = context["current_image"]
    assert result.entities["desc"] == method
    corrected = nib.load(str(result.img))
    assert corrected.shape == nib.load(str(dwi.img)).shape
    assert np.allclose(corrected.affine, affine)
    assert Path(result.bval).read_text() == Path(dwi.bval).read_text()

    out_bvecs = np.loadtxt(result.bvec)
    expected = gradient_rotation(motion, affine)
    for index, b in enumerate(bvals):
        if b == 0:
            np.testing.assert_allclose(out_bvecs[:, index], 0.0)
        else:
            np.testing.assert_allclose(out_bvecs[:, index], expected @ bvecs[:, index], atol=1e-6)
    # b0 volumes are only realigned (identity here), so they stay unchanged.
    original = np.asarray(nib.load(str(dwi.img)).dataobj)
    np.testing.assert_allclose(np.asarray(corrected.dataobj)[..., 0], original[..., 0], rtol=1e-4, atol=1e-2)

    table = Path(str(result.img).split(".nii")[0] + "_motion.tsv").read_text().splitlines()
    assert len(table) == bvals.size + 1 and table[0].startswith("volume\tbval")
    sidecar = json.loads(Path(result.json).read_text())
    assert sidecar["PhaseEncodingDirection"] == "j-"
    assert sidecar["MotionCorrectionModels"][0] == "b0"
    assert sidecar["MotionCorrectionModels"][1:] == (["dti"] if method == "nifreeze" else ["shoreline"])
    assert "b0-to-b0_level0" in calls and "dwi-to-dwi_level1" in calls
    assert context["spatial_transform"]["method"] == method

    # A second run reuses the outputs without calling the registration again.
    calls.clear()
    again = step.run({"current_image": dwi}, tmp_path / "out", nthreads=1)
    assert again["current_image"].img == result.img and not calls


def test_model_step_rejects_unknown_options(tmp_path: Path):
    with pytest.raises(ValueError, match="Unknown nifreeze option"):
        NiFreezeMotionCorrectionStep(_config(tmp_path), options={"modle": "dti"})
    with pytest.raises(ValueError, match="transform"):
        NiFreezeMotionCorrectionStep(_config(tmp_path), method="shoreline", options={"transform": "syn"})
    assert NiiFreezeStep is NiFreezeMotionCorrectionStep


# -- SHARD ------------------------------------------------------------------
def test_shard_multiband_from_bids_metadata():
    assert shard.multiband_factor({"MultibandAccelerationFactor": 3}, 60) == 3
    timing = list(np.tile(np.arange(20) * 0.1, 3))
    assert shard.multiband_factor({"SliceTiming": timing}, 60) == 3
    assert shard.multiband_factor({}, 60) == 1
    shard.check_slice_axis({"SliceEncodingDirection": "k-"})
    with pytest.raises(ValueError, match="third image axis"):
        shard.check_slice_axis({"SliceEncodingDirection": "j"})


def test_dwimotioncorrect_command_lists_options():
    command = shard.build_dwimotioncorrect_command(
        Path("in.mif"), Path("out.mif"), mask=Path("mask.mif"), multiband=2,
        slice_order=[2, 1], lmax=[0, 4, 6], reg=0.01, drift_filter=True,
        export_motion=Path("motion.txt"), nthreads=4,
    )
    assert command[:3] == ["dwimotioncorrect", "in.mif", "out.mif"]
    for pair in (["-mask", "mask.mif"], ["-mb", "2"], ["-sorder", "2,1"], ["-lmax", "0,4,6"],
                 ["-reg", "0.01"], ["-export_motion", "motion.txt"], ["-nthreads", "4"]):
        index = command.index(pair[0])
        assert command[index: index + 2] == pair
    assert "-driftfilter" in command and command[-1] == "-force"


def test_run_shard_samples_on_the_acquired_scheme(tmp_path: Path, monkeypatch):
    dwi, _, _ = _phantom_dwi(tmp_path, np.diag([2.0, 2.0, 2.0, 1.0]))
    commands = []
    monkeypatch.setattr(shard, "missing_shard_commands", lambda: [])
    monkeypatch.setattr(shard, "_run_mrtrix", lambda parts, **kwargs: commands.append(parts))
    outputs = shard.run_shard(
        dwi.img, dwi.bval, dwi.bvec, tmp_path / "shard", "sub-01_desc-shard_dwi",
        sidecar={"MultibandAccelerationFactor": 2}, options={"lmax": "0,4"}, nthreads=2,
    )
    names = [parts[0] for parts in commands]
    assert names == ["mrconvert", "dwimotioncorrect", "mrinfo", "mssh2amp", "mrconvert"]
    assert commands[1][commands[1].index("-mb") + 1] == "2"
    assert "-nonnegative" in commands[3]
    assert outputs.bvec.read_text() == Path(dwi.bvec).read_text()


def test_run_shard_reports_missing_module(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(shard, "missing_shard_commands", lambda: ["dwimotioncorrect"])
    with pytest.raises(RuntimeError, match="shard-recon"):
        shard.run_shard(tmp_path / "a.nii.gz", tmp_path / "a.bval", tmp_path / "a.bvec", tmp_path, "x")


def test_shard_step_updates_context(tmp_path: Path, monkeypatch):
    dwi, _, _ = _phantom_dwi(tmp_path, np.diag([2.0, 2.0, 2.0, 1.0]))

    def fake_run_shard(img, bval, bvec, out_dir, stem, **kwargs):
        outputs = shard.ShardOutputs(
            out_dir / f"{stem}.nii.gz", out_dir / f"{stem}.bval", out_dir / f"{stem}.bvec",
            out_dir / f"{stem}_shard-sh.mif", out_dir / f"{stem}_shard-motion.txt",
            out_dir / f"{stem}_shard-sliceweights.txt",
        )
        nib.save(nib.load(str(img)), outputs.dwi)
        outputs.bval.write_text(Path(bval).read_text())
        outputs.bvec.write_text(Path(bvec).read_text())
        return outputs

    monkeypatch.setattr(shard, "run_shard", fake_run_shard)
    step = ShardMotionCorrectionStep(_config(tmp_path), options={"mb": 1})
    context = step.run({"current_image": dwi}, tmp_path / "out")
    result = context["current_image"]
    assert result.entities["desc"] == "shard" and Path(result.img).exists()
    assert context["spatial_transform"] == {
        "type": "motion_eddy_correction", "method": "shard",
        "slice_to_volume": True, "usable_for_gnl_mapping": False,
    }
    assert json.loads(Path(result.json).read_text())["SliceToVolumeCorrection"] is True
    with pytest.raises(ValueError, match="Unknown shard option"):
        ShardMotionCorrectionStep(_config(tmp_path), options={"multiband": 2})


# -- workflow wiring --------------------------------------------------------
@pytest.mark.parametrize(
    ("method", "step_type", "expected"),
    [
        ("nifreeze", NiFreezeMotionCorrectionStep, "nifreeze"),
        ("niifreeze", NiFreezeMotionCorrectionStep, "nifreeze"),
        ("shoreline", NiFreezeMotionCorrectionStep, "shoreline"),
        ("shard", ShardMotionCorrectionStep, None),
    ],
)
def test_workflow_selects_model_based_backends(tmp_path: Path, method, step_type, expected):
    preprocessing = {
        "motion_correction": {
            "method": method,
            "nifreeze": {"models": ["avgdwi", "dti"]},
            "shoreline": {"iterations": 3},
            "shard": {"mb": 2},
        }
    }
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing))
    workflow._add_motion_correction_step(preprocessing, {})
    steps = workflow.steps
    assert len(steps) == 1 and isinstance(steps[0], step_type)
    if expected:
        assert steps[0].method == expected
    if method == "shoreline":
        assert steps[0].models == ["shoreline"] * 3
    elif expected == "nifreeze":
        assert steps[0].models == ["avgdwi", "dti"]


@pytest.mark.parametrize(
    ("eddy_block", "motion_block", "step_type", "expected"),
    [
        ({"method": "nifreeze", "nifreeze": {"models": ["dti"]}}, {"method": "eddy"},
         NiFreezeMotionCorrectionStep, "nifreeze"),
        ({"enabled": True, "method": "niifreeze"}, None, NiFreezeMotionCorrectionStep, "nifreeze"),
        ({"enabled": True, "method": "SHORELine"}, None, NiFreezeMotionCorrectionStep, "shoreline"),
        ({"method": "shard", "shard": {"mb": 2}}, {"method": "eddy"}, ShardMotionCorrectionStep, None),
    ],
)
def test_eddy_method_selects_model_based_backends(tmp_path: Path, eddy_block, motion_block, step_type, expected):
    preprocessing = {"eddy": eddy_block}
    if motion_block is not None:
        preprocessing["motion_correction"] = motion_block
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing))
    workflow._add_motion_correction_step(preprocessing, {})
    steps = workflow.steps
    assert len(steps) == 1 and isinstance(steps[0], step_type)
    if expected:
        assert steps[0].method == expected
    if eddy_block.get("nifreeze"):
        assert steps[0].models == ["dti"]


def test_motion_correction_method_still_wins_over_eddy_method(tmp_path: Path):
    from qmri_neuropipe.lib.dmri.ants_motion import AntsDiffusionMotionCorrectionStep

    preprocessing = {"motion_correction": {"method": "ants"}, "eddy": {"method": "nifreeze"}}
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing))
    workflow._add_motion_correction_step(preprocessing, {})
    assert [type(step) for step in workflow.steps] == [AntsDiffusionMotionCorrectionStep]


def test_eddy_method_disabled_eddy_block_adds_nothing(tmp_path: Path):
    preprocessing = {"eddy": {"enabled": False, "method": "nifreeze"}}
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing))
    workflow._add_motion_correction_step(preprocessing, {})
    assert workflow.steps == []


def test_workbench_shows_model_based_eddy_method():
    from qmri_neuropipe.lib.workbench_config import CONTROLS, control_values

    document = (
        "pipeline: dmri\n"
        "dmri:\n  preprocessing:\n    motion_correction:\n      method: eddy\n"
        "    eddy:\n      method: nifreeze\n"
    )
    keys = [control.path for control in CONTROLS]
    values = control_values(document)
    assert values[keys.index("dmri.preprocessing.motion_correction.method")] == "nifreeze"
