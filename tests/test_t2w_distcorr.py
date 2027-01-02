"""distcorr.method: registration, EPI distortion correction from a T2w."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from qmri_neuropipe.core import PipelineConfig, ProcessingError, ValidationError
from qmri_neuropipe.core.step_control import step_matches
from qmri_neuropipe.core.types import DWIFile, ImageFile
from qmri_neuropipe.lib.common.registration import CoregistrationStep
from qmri_neuropipe.lib.dmri import t2w_distcorr
from qmri_neuropipe.lib.dmri.b0_first import OptimalB0FirstStep
from qmri_neuropipe.lib.dmri.eddy import EddyCorrectionStep
from qmri_neuropipe.lib.dmri.t2w_distcorr import (
    T2wDistortionCorrectionStep,
    match_contrast,
    unwarp_volume,
)
from qmri_neuropipe.utils.execution_engine import ExecutionEngine
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)

LOGGER = logging.getLogger(__name__)
SHAPE = (12, 24, 10)


def _config(tmp_path, preprocessing=None):
    return PipelineConfig(
        bids_dir=tmp_path, output_dir=tmp_path,
        config_data={"dmri": {"preprocessing": preprocessing or {}}},
    )


def _build(tmp_path, preprocessing, **context):
    workflow = PreprocessingWorkflow(_config(tmp_path, preprocessing), LOGGER, None)
    workflow.build_pipeline({"dwi_files": [], "topup_groups": [], **context})
    return workflow.steps


@pytest.mark.parametrize("method", ["registration", "t2wreg", "T2Wreg"])
def test_step_runs_between_eddy_and_coregistration(tmp_path, method):
    steps = _build(
        tmp_path,
        {
            "eddy": {"enabled": True},
            "coregistration": {"enabled": True},
            "distcorr": {
                "method": method,
                "skull_strip": {"enabled": True},
                "registration": {"interpolator": "linear"},
            },
        },
        t2w_files=[object()],
    )
    kinds = [type(step) for step in steps]
    assert kinds.index(EddyCorrectionStep) < kinds.index(T2wDistortionCorrectionStep) < kinds.index(CoregistrationStep)
    step = steps[kinds.index(T2wDistortionCorrectionStep)]
    assert step.interpolator == "linear"
    assert step.options["skull_strip"] == {"enabled": True}


@pytest.mark.parametrize("method", ["none", "topup", "synb0", "drbuddi", "topup+drbuddi"])
def test_other_methods_do_not_add_the_step(tmp_path, method):
    steps = _build(
        tmp_path, {"eddy": {"enabled": True}, "distcorr": {"method": method}}, t2w_files=[object()]
    )
    assert not any(isinstance(step, T2wDistortionCorrectionStep) for step in steps)


def test_missing_anatomy_or_tortoise_stops_early(tmp_path):
    distcorr = {"method": "registration"}
    with pytest.raises(ValueError, match="requires a T2w"):
        _build(tmp_path, {"distcorr": distcorr})
    with pytest.raises(ValueError, match="tortoise_v4.epi: T2Wreg"):
        _build(tmp_path, {"distcorr": distcorr, "tortoise_v4": {"epi": "off"}}, t2w_files=[object()])


def test_rerun_from_step_names(tmp_path):
    step = T2wDistortionCorrectionStep(_config(tmp_path))
    assert step_matches(step, "distcorr")
    assert not step_matches(step, "coregistration")
    assert not step_matches(step, "eddy")


def test_unwarp_restores_shape_and_intensity():
    y = np.arange(64, dtype=float)
    truth = np.exp(-((y - 30) ** 2) / 50)
    displacement = 3 * np.sin(y / 10)
    # distorted(x) = truth(inverse(x)) / jacobian, with inverse of x = y + displacement(y)
    jacobian = np.gradient(y + displacement)
    distorted = np.interp(y, y + displacement, truth / jacobian)
    volume = np.broadcast_to(distorted[None, :, None], (4, 64, 4)).astype(np.float32)
    field = np.broadcast_to(displacement[None, :, None], volume.shape)
    scale = np.broadcast_to(jacobian[None, :, None], volume.shape)
    result = unwarp_volume(volume, field, 1, 3, scale)
    np.testing.assert_allclose(result[2, 8:56, 2], truth[8:56], atol=0.01)


def _subject(tmp_path, direction="j-"):
    rng = np.random.default_rng(0)
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    data = rng.uniform(10, 100, (*SHAPE, 4)).astype(np.float32)
    paths = {ext: tmp_path / f"sub-01_dwi{ext}" for ext in (".nii.gz", ".bval", ".bvec", ".json")}
    nib.save(nib.Nifti1Image(data, affine), paths[".nii.gz"])
    np.savetxt(paths[".bval"], [[0, 1000, 0, 1000]], fmt="%d")
    np.savetxt(paths[".bvec"], np.eye(3, 4), fmt="%g")
    paths[".json"].write_text(json.dumps({"PhaseEncodingDirection": direction}))
    dwi = DWIFile(
        img=paths[".nii.gz"], entities={"sub": "01", "suffix": "dwi"},
        json=paths[".json"], bval=paths[".bval"], bvec=paths[".bvec"],
    )
    t2w = tmp_path / "sub-01_T2w.nii.gz"
    nib.save(nib.Nifti1Image(data[..., 0], affine), t2w)
    mask = tmp_path / "mask.nii.gz"
    block = np.zeros(SHAPE, np.uint8)
    block[:, 10:14] = 1
    nib.save(nib.Nifti1Image(block, affine), mask)
    context = {
        "current_image": dwi,
        "current_mask": ImageFile(img=mask, entities={"suffix": "mask"}),
        "t2w_files": [ImageFile(img=t2w, entities={"suffix": "T2w"})],
    }
    return context, data


@pytest.fixture
def fake_registration(monkeypatch):
    """Rigid alignment copies the T2w; SyN returns a constant 4 mm (2 voxel) shift."""
    calls = []

    def rigid(fixed_file, moving_file, out_prefix, **kwargs):
        assert kwargs["transform_type"] == "Rigid"
        warped = Path(f"{out_prefix}Warped.nii.gz")
        nib.save(nib.load(str(moving_file)), str(warped))
        return warped, []

    def syn(fixed, moving, spacing, axis, out_prefix, **kwargs):
        calls.append({"axis": axis, "spacing": spacing, **kwargs})
        return np.full(fixed.shape, 4.0, np.float32)

    monkeypatch.setattr(t2w_distcorr.ants, "registration", rigid)
    monkeypatch.setattr(t2w_distcorr.ants, "phase_encode_displacement", syn)
    return calls


@pytest.mark.parametrize(("direction", "axis"), [("j-", 1), ("i", 0)])
def test_run_moves_series_and_mask_along_phase_encoding(tmp_path, fake_registration, direction, axis):
    context, data = _subject(tmp_path, direction)
    result = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER).run(context, tmp_path / "work")

    output = result["current_image"]
    corrected = nib.load(str(output.img)).get_fdata()
    keep = [slice(None)] * 4
    source = [slice(None)] * 4
    keep[axis], source[axis] = slice(0, -2), slice(2, None)
    np.testing.assert_allclose(corrected[tuple(keep)], data[tuple(source)], rtol=1e-3)
    assert fake_registration[0]["axis"] == axis
    assert output.bvec.read_text() == context["current_image"].bvec.read_text()
    metadata = json.loads(output.json.read_text())
    assert metadata["T2wDistortionCorrection"]["T2wSource"] == "acquired"
    assert metadata["T2wDistortionCorrection"]["MaxAbsDisplacementMm"] == 4.0
    if axis == 1:
        mask = nib.load(str(result["current_mask"].img)).get_fdata()
        assert mask[:, 8:12].all() and mask.sum() == mask[:, 8:12].size


def test_rerun_reuses_output_until_options_change(tmp_path, fake_registration):
    context, _ = _subject(tmp_path)
    for options, expected_runs in (({}, 1), ({}, 1), ({"interpolator": "linear"}, 2)):
        T2wDistortionCorrectionStep(_config(tmp_path), LOGGER, options=options).run(context, tmp_path / "work")
        assert len(fake_registration) == expected_runs


def test_t1w_is_synthesized_not_used_directly(tmp_path, fake_registration, monkeypatch):
    context, _ = _subject(tmp_path)
    t2w = context.pop("t2w_files")[0]
    context["t1w_files"] = [ImageFile(img=tmp_path / "sub-01_T1w.nii.gz", entities={"suffix": "T1w"})]
    seen = []

    def synthesize(_context, *args, **kwargs):
        seen.append(_context["t1w_files"][0].img.name)
        return t2w.img

    monkeypatch.setattr(t2w_distcorr, "synthesize_t2w", synthesize)
    result = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER).run(context, tmp_path / "work")
    assert seen == ["sub-01_T1w.nii.gz"]
    metadata = json.loads(result["current_image"].json.read_text())
    assert metadata["T2wDistortionCorrection"]["T2wSource"] == "mri_super_synth"


def test_mixed_phase_encoding_is_rejected(tmp_path, fake_registration):
    context, _ = _subject(tmp_path)
    context["merge_source_info"] = [{"phase_encoding_direction": "j"}, {"phase_encoding_direction": "j-"}]
    with pytest.raises(ProcessingError, match="mixes phase-encoding directions"):
        T2wDistortionCorrectionStep(_config(tmp_path), LOGGER).run(context, tmp_path / "work")


def test_real_registration_follows_the_voxel_axis_of_an_oblique_scan(tmp_path):
    """Real ANTs run on a tilted acquisition: rigid, SyN and resampling together."""
    pytest.importorskip("ants")
    context, _ = _subject(tmp_path, "j")
    rng = np.random.default_rng(1)
    shape = (40, 48, 36)
    truth = gaussian_filter(rng.normal(size=shape), 3)
    window = np.zeros(shape)
    window[6:-6, 6:-6, 6:-6] = 1
    truth = (truth / truth.std() + 4) * gaussian_filter(window, 1.5) * 100
    index = np.arange(shape[1])
    shift = 2.0 * np.exp(-((index - 24) ** 2) / 60)
    distorted = unwarp_volume(truth, np.broadcast_to(shift[None, :, None], shape), 1, 3)
    affine = np.eye(4)
    affine[:3, :3] = Rotation.from_euler("x", 25, degrees=True).as_matrix() * 2
    series = np.repeat(distorted[..., None], 4, axis=3).astype(np.float32)
    nib.save(nib.Nifti1Image(series, affine), context["current_image"].img)
    nib.save(nib.Nifti1Image(truth.astype(np.float32), affine), context["t2w_files"][0].img)
    context.pop("current_mask")

    options = {"registration_options": {"reg_iterations": [40, 20, 10]}, "jacobian": False}
    result = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER, options=options).run(context, tmp_path / "work")

    inside = (slice(8, -8),) * 3
    corrected = nib.load(str(result["current_image"].img)).get_fdata()[..., 0]
    before = np.abs(distorted - truth)[inside].mean()
    assert np.abs(corrected - truth)[inside].mean() < 0.5 * before


def _plan(tmp_path):
    preprocessing = {
        "eddy": {"enabled": True, "reference_selection": {"reorder": True}},
        "distcorr": {"method": "registration"},
        "coregistration": {"enabled": True},
    }
    return _build(tmp_path, preprocessing, t2w_files=[object()])


def test_best_b0_first_and_t2w_correction_are_planned_together(tmp_path):
    kinds = [type(step) for step in _plan(tmp_path)]
    expected = [OptimalB0FirstStep, EddyCorrectionStep, T2wDistortionCorrectionStep, CoregistrationStep]
    assert [kind for kind in kinds if kind in expected] == expected


def test_t2w_correction_keeps_the_best_b0_first(tmp_path, fake_registration):
    """Image, b-values and recorded order still match after both steps run."""
    context, data = _subject(tmp_path)
    dwi = context["current_image"]
    # Volume 0 is a corrupted b0; volumes 2 and 4 are a matching pair.
    good = gaussian_filter(np.random.default_rng(3).normal(size=SHAPE), 1.5) * 200 + 100
    series = np.stack([data[..., 0], data[..., 1], good, data[..., 3], good + 1], axis=-1)
    nib.save(nib.Nifti1Image(series.astype(np.float32), nib.load(str(dwi.img)).affine), dwi.img)
    np.savetxt(dwi.bval, [[0, 1000, 0, 2000, 0]], fmt="%d")
    np.savetxt(dwi.bvec, np.eye(3, 5), fmt="%g")
    config = _config(tmp_path)
    steps = [
        OptimalB0FirstStep(config, LOGGER),
        T2wDistortionCorrectionStep(config, LOGGER, options={"jacobian": False}),
    ]
    result = ExecutionEngine(config, LOGGER).execute_steps(
        steps, {"dwi_files": [dwi], "t2w_files": context["t2w_files"]}, tmp_path / "work"
    )

    output = result["preprocessed_dwis"][0]
    order = [2, 0, 1, 3, 4]
    assert json.loads(output.json.read_text())["B0FirstVolumeOrder"] == order
    np.testing.assert_array_equal(np.loadtxt(output.bval), np.array([0, 1000, 0, 2000, 0])[order])
    np.testing.assert_allclose(np.loadtxt(output.bvec), np.eye(3, 5)[:, order])
    corrected = nib.load(str(output.img)).get_fdata()
    np.testing.assert_allclose(corrected[:, :-2], series[:, 2:][..., order], rtol=1e-3)


def _with_image(context, tmp_path, suffix, key):
    path = tmp_path / f"sub-01_{suffix}.nii.gz"
    path.write_bytes(context["t2w_files"][0].img.read_bytes())
    context.setdefault(key, []).append(ImageFile(img=path, entities={"suffix": suffix}))
    return path


@pytest.mark.parametrize(
    ("reference", "image", "contrast"),
    [
        ("T1w", "sub-01_T1w.nii.gz", "T1w"),
        ("flair", "sub-01_FLAIR.nii.gz", "FLAIR"),
        ("{root}/sub-{subject}_FLAIR.nii.gz", "sub-01_FLAIR.nii.gz", "file"),
    ],
)
def test_reference_image_uses_any_structural_image(tmp_path, fake_registration, monkeypatch, reference, image, contrast):
    context, _ = _subject(tmp_path)
    context["subject"] = "01"
    _with_image(context, tmp_path, "T1w", "t1w_files")
    _with_image(context, tmp_path, "FLAIR", "anatomical_files")
    monkeypatch.setattr(t2w_distcorr, "synthesize_t2w", lambda *args, **kwargs: pytest.fail("synthesized a T2w"))
    options = {"reference_image": reference.replace("{root}", str(tmp_path))}
    step = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER, options=options)
    step.check_reference(context)
    for _ in range(2):  # the second run reuses the output
        result = step.run(dict(context), tmp_path / "work")
    assert len(fake_registration) == 1
    metadata = json.loads(result["current_image"].json.read_text())["T2wDistortionCorrection"]
    assert (metadata["ReferenceImage"], metadata["ReferenceContrast"]) == (image, contrast)
    assert metadata["ContrastMatchedToB0"] is True


def test_only_other_contrasts_are_matched(tmp_path, fake_registration, monkeypatch):
    context, _ = _subject(tmp_path)
    monkeypatch.setattr(t2w_distcorr, "match_contrast", lambda *args: pytest.fail("matched a T2w"))
    for reference in ("auto", "T2w"):
        step = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER, options={"reference_image": reference})
        step.run(dict(context), tmp_path / reference)


@pytest.mark.parametrize(
    ("registration", "message"),
    [
        ({"reference_image": "FLAIR"}, "FLAIR was not found.*images found: T1w"),
        ({"reference_image": "PDw"}, "PDw was not found"),
        ({"reference_image": "/missing/T1w.nii.gz"}, "not found: /missing/T1w.nii.gz"),
        ({"t2w_fallback": {"source": "acquired"}}, "no T2w.*reference_image"),
    ],
)
def test_missing_reference_stops_before_processing(tmp_path, registration, message):
    distcorr = {"method": "registration", "registration": registration}
    with pytest.raises(ValidationError, match=message):
        _build(tmp_path, {"distcorr": distcorr}, t1w_files=[object()])


def test_match_contrast_gives_a_t1w_the_b0_contrast():
    """CSF is dark in the T1w and bright in the b0; the background stays zero."""
    tissue = np.zeros((40, 40, 40), int)
    tissue[4:36, 4:36, 4:36], tissue[8:32, 8:32, 8:32], tissue[13:27, 13:27, 13:27] = 1, 2, 3
    noise = np.random.default_rng(0).normal(0, 2, tissue.shape) * (tissue > 0)
    t1w = np.array([0, 30, 60, 100.0])[tissue] + noise
    b0 = np.array([0, 300, 150, 100.0])[tissue]
    matched = match_contrast(t1w, np.roll(b0, 1, axis=1))  # the b0 is still distorted
    assert not matched[tissue == 0].any()
    for label, expected in ((1, 300), (2, 150), (3, 100)):
        assert np.median(matched[tissue == label]) == pytest.approx(expected, abs=5)


def test_acquired_reference_is_chosen_per_subject(tmp_path, fake_registration, monkeypatch):
    """T2w, else T1w, else FLAIR; only a T2w is used without contrast matching."""
    context, _ = _subject(tmp_path)
    _with_image(context, tmp_path, "T1w", "t1w_files")
    _with_image(context, tmp_path, "FLAIR", "anatomical_files")
    monkeypatch.setattr(t2w_distcorr, "synthesize_t2w", lambda *args, **kwargs: pytest.fail("synthesized a T2w"))
    step = T2wDistortionCorrectionStep(_config(tmp_path), LOGGER, options={"reference_image": "acquired"})
    for unavailable, used, matched in (
        (None, "sub-01_T2w.nii.gz", False),
        ("t2w_files", "sub-01_T1w.nii.gz", True),
        ("t1w_files", "sub-01_FLAIR.nii.gz", True),
    ):
        context.pop(unavailable, None)
        step.check_reference(context)
        result = step.run(dict(context), tmp_path / "work")
        metadata = json.loads(result["current_image"].json.read_text())["T2wDistortionCorrection"]
        assert metadata.get("ReferenceImage", metadata.get("T2wImage")) == used
        assert metadata.get("ContrastMatchedToB0", False) is matched
    assert len(fake_registration) == 3
    context.pop("anatomical_files")
    with pytest.raises(ValidationError, match="T2w, T1w or FLAIR was not found"):
        step.check_reference(context)
