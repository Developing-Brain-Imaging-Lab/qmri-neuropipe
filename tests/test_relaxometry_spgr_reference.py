import json
import logging
from pathlib import Path
from unittest.mock import Mock

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import ImageFile
from qmri_neuropipe.lib.relax.motion import RelaxometryMotionCorrectionStep
from qmri_neuropipe.workflows.pipelines.relaxometry import RelaxometryWorkflow
from qmri_neuropipe.workflows.pipelines.relaxometry_config import (
    RelaxometryConfig,
    RelaxometryModelingConfig,
    RelaxometryPreprocConfig,
)


def _workflow(
    tmp_path: Path,
    *,
    spgr_reference=None,
    motion_correction=None,
    skip_existing=False,
):
    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        skip_existing=skip_existing,
    )
    preprocessing = RelaxometryPreprocConfig(
        spgr_reference=spgr_reference or {"mode": "max_flip"},
        motion_correction=motion_correction
        or {"enabled": False, "method": "fsl"},
    )
    return RelaxometryWorkflow(
        config,
        logging.getLogger("test-spgr-reference"),
        {},
        RelaxometryConfig(preprocessing=preprocessing),
    )


def _spgr(tmp_path: Path, values, flip_angles) -> ImageFile:
    data = np.stack(
        [np.full((3, 3, 3), value, dtype=np.float32) for value in values],
        axis=3,
    )
    image_path = tmp_path / "sub-01_VFA.nii.gz"
    json_path = tmp_path / "sub-01_VFA.json"
    nib.save(nib.Nifti1Image(data, np.eye(4)), image_path)
    json_path.write_text(json.dumps({"FlipAngle": flip_angles}))
    return ImageFile(
        img=image_path,
        json=json_path,
        entities={"sub": "01", "suffix": "VFA"},
    )


def test_acquisition_params_refresh_after_metadata_changes(tmp_path):
    workflow = _workflow(tmp_path, skip_existing=True)
    image = _spgr(tmp_path, [2, 3], [5, 10])
    path = workflow._generate_params([image], [], [], tmp_path, "sub-01")
    initial = path.stat().st_mtime_ns
    workflow._generate_params([image], [], [], tmp_path, "sub-01")
    assert path.stat().st_mtime_ns == initial

    image.json.write_text('{"FlipAngle": [7, 15]}')
    workflow._generate_params([image], [], [], tmp_path, "sub-01")
    assert json.loads(path.read_text())["SPGR"][0]["FlipAngle"] == [7, 15]

    path.write_text("{")
    workflow._generate_params([image], [], [], tmp_path, "sub-01")
    assert json.loads(path.read_text())["SPGR"][0]["FlipAngle"] == [7, 15]


def test_max_flip_materializes_the_actual_4d_volume(tmp_path):
    source = _spgr(tmp_path, values=[1, 2, 3], flip_angles=[2, 18, 7])
    workflow = _workflow(tmp_path)

    reference = workflow._build_spgr_reference(
        [source], tmp_path / "anat", {"subject": "01", "session": None}
    )

    result = nib.load(reference.img)
    assert result.shape == (3, 3, 3)
    np.testing.assert_array_equal(result.get_fdata(), 2)
    metadata = json.loads(Path(reference.json).read_text())
    assert metadata["SPGRReferenceGeneration"] == {
        "mode": "max_flip",
        "selected_volume_index": 1,
        "selected_flip_angle": 18.0,
    }


def test_motion_reference_volume_selects_shared_zero_based_volume(tmp_path):
    source = _spgr(tmp_path, values=[10, 20, 30], flip_angles=[2, 8, 18])
    workflow = _workflow(
        tmp_path,
        spgr_reference={"mode": "max_flip"},
        motion_correction={
            "enabled": False,
            "method": "fsl",
            "reference_volume": 0,
        },
    )

    reference = workflow._build_spgr_reference(
        [source], tmp_path / "anat", {"subject": "01", "session": None}
    )

    np.testing.assert_array_equal(nib.load(reference.img).get_fdata(), 10)
    metadata = json.loads(Path(reference.json).read_text())
    assert metadata["SPGRReferenceGeneration"] == {
        "mode": "index",
        "selected_volume_index": 0,
    }


def test_reference_index_out_of_range_is_rejected(tmp_path):
    source = _spgr(tmp_path, values=[1, 2], flip_angles=[2, 18])
    workflow = _workflow(
        tmp_path,
        motion_correction={
            "enabled": True,
            "method": "fsl",
            "reference_volume": 2,
        },
    )

    with pytest.raises(ValueError, match="out of range for 2 logical SPGR"):
        workflow._build_spgr_reference(
            [source], tmp_path / "anat", {"subject": "01", "session": None}
        )


def test_reference_volume_is_not_forwarded_to_registration_backend(tmp_path):
    workflow = _workflow(
        tmp_path,
        motion_correction={
            "enabled": True,
            "method": "fsl",
            "reference_volume": 1,
            "dof": 6,
        },
    )

    motion_step = next(
        step
        for step in workflow.steps
        if step.__class__.__name__ == "RelaxometryMotionCorrectionStep"
    )
    assert motion_step.options == {"dof": 6}


@pytest.mark.parametrize("acquisition", ["SPGR", "SSFP", "IRSPGR"])
def test_recognized_acquisition_uses_nonredundant_preproc_desc(acquisition):
    image = ImageFile(
        img=Path(f"sub-01_acq-{acquisition}_VFA.nii.gz"),
        entities={"sub": "01", "acq": acquisition, "suffix": "VFA"},
    )

    entities = RelaxometryMotionCorrectionStep._preprocessed_entities(
        image, acquisition
    )

    assert entities["desc"] == "preproc"


def test_missing_sequence_acquisition_retains_qualified_desc():
    image = ImageFile(
        img=Path("sub-01_VFA.nii.gz"),
        entities={"sub": "01", "suffix": "VFA"},
    )

    entities = RelaxometryMotionCorrectionStep._preprocessed_entities(
        image, "SSFP"
    )

    assert entities["desc"] == "SSFPpreproc"


def test_existing_series_discovery_accepts_new_and_legacy_names(tmp_path):
    anat_dir = tmp_path / "anat"
    anat_dir.mkdir()
    names = [
        "sub-01_acq-SPGR_desc-preproc_VFA.nii.gz",
        "sub-01_acq-SSFP_desc-preproc_VFA.nii.gz",
        "sub-01_acq-legacy_desc-SPGRpreproc_VFA.nii.gz",
    ]
    for name in names:
        nib.save(
            nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.float32), np.eye(4)),
            anat_dir / name,
        )

    workflow = _workflow(tmp_path, skip_existing=True)
    found = workflow._find_existing_preprocessed_series(
        anat_dir,
        modality_label="SPGR",
        context={"subject": "01", "session": None},
    )

    assert {item.img.name for item in found} == {
        "sub-01_acq-SPGR_desc-preproc_VFA.nii.gz",
        "sub-01_acq-legacy_desc-SPGRpreproc_VFA.nii.gz",
    }


def test_motion_and_downstream_receive_the_same_materialized_reference(
    tmp_path, monkeypatch
):
    source = _spgr(tmp_path, values=[1, 7, 3], flip_angles=[2, 18, 7])
    workflow = _workflow(
        tmp_path,
        motion_correction={"enabled": True, "method": "fsl"},
    )
    captured = {}

    def fake_motion(spgr, ssfp, ir, intermediate_dir, reference):
        captured["reference"] = reference
        return spgr, ssfp, ir

    monkeypatch.setattr(workflow, "_run_motion_correction", fake_motion)
    context = {"subject": "01", "session": None}
    spgr_inputs, _, _, downstream_reference = workflow._prepare_modeling_inputs(
        [source],
        [],
        [],
        tmp_path / "anat",
        tmp_path / "work",
        context,
        set(),
        set(),
    )

    assert captured["reference"] is downstream_reference
    assert spgr_inputs[0].img.parent == tmp_path / "anat"
    assert context["processed_spgr"] == spgr_inputs
    np.testing.assert_array_equal(
        nib.load(downstream_reference.img).get_fdata(), 7
    )


def test_motion_correction_writes_all_sequences_to_intermediate_dir(
    tmp_path, monkeypatch
):
    workflow = _workflow(
        tmp_path,
        motion_correction={"enabled": True, "method": "fsl"},
    )
    motion_step = next(
        step
        for step in workflow.steps
        if isinstance(step, RelaxometryMotionCorrectionStep)
    )
    output_dirs = []

    def fake_run(images, output_dir, **kwargs):
        output_dirs.append(output_dir)
        return images

    monkeypatch.setattr(motion_step, "run", fake_run)
    image = ImageFile(
        img=tmp_path / "input.nii.gz",
        entities={"sub": "01", "suffix": "VFA"},
    )
    intermediate_dir = tmp_path / "work" / "anat" / "intermediate"

    workflow._run_motion_correction(
        [image], [image], [image], intermediate_dir, image
    )

    assert output_dirs == [intermediate_dir, intermediate_dir, intermediate_dir]


def test_two_stage_motion_passes_aligned_spgr_template_to_ssfp(tmp_path, monkeypatch):
    workflow = _workflow(
        tmp_path,
        motion_correction={
            "enabled": True,
            "method": "ants",
            "ssfp_two_stage": {
                "enabled": True,
                "aligned_templates": {
                    "enabled": True,
                    "mode": "median",
                    "normalize": True,
                },
            },
        },
    )
    motion_step = next(
        step
        for step in workflow.steps
        if isinstance(step, RelaxometryMotionCorrectionStep)
    )
    spgr = _spgr(tmp_path, values=[1, 10], flip_angles=[2, 18])
    ssfp_path = tmp_path / "sub-01_acq-SSFP_VFA.nii.gz"
    nib.save(
        nib.Nifti1Image(np.ones((3, 3, 3, 2), dtype=np.float32), np.eye(4)),
        ssfp_path,
    )
    ssfp = ImageFile(
        img=ssfp_path,
        entities={"sub": "01", "acq": "SSFP", "suffix": "VFA"},
    )
    reference_path = tmp_path / "spgr_reference.nii.gz"
    nib.save(
        nib.Nifti1Image(np.ones((3, 3, 3), dtype=np.float32), np.eye(4)),
        reference_path,
    )
    reference = ImageFile(
        img=reference_path,
        entities={"sub": "01", "desc": "spgrref", "suffix": "VFA"},
    )
    captured = {}

    def fake_run(images, output_dir, **kwargs):
        if kwargs["modality"] == "SSFP":
            captured["cross_reference"] = kwargs["cross_reference_image"]
        return images

    monkeypatch.setattr(motion_step, "run", fake_run)
    intermediate_dir = tmp_path / "work" / "anat" / "intermediate"

    workflow._run_motion_correction(
        [spgr], [ssfp], [], intermediate_dir, reference
    )

    template = captured["cross_reference"]
    assert template.img == intermediate_dir / "spgr_aligned_template.nii.gz"
    np.testing.assert_allclose(nib.load(template.img).get_fdata(), 1.0)


@pytest.mark.parametrize("modality", ["SPGR", "SSFP"])
def test_final_preprocessed_series_are_published_to_anat(tmp_path, modality):
    workflow = _workflow(tmp_path)
    intermediate_dir = tmp_path / "work" / "anat" / "intermediate"
    intermediate_dir.mkdir(parents=True)
    source = intermediate_dir / f"sub-01_acq-{modality}_desc-preproc_VFA.nii.gz"
    source_json = source.with_suffix("").with_suffix(".json")
    nib.save(
        nib.Nifti1Image(np.full((2, 2, 2), 7, dtype=np.float32), np.eye(4)),
        source,
    )
    source_json.write_text(json.dumps({"FlipAngle": [3, 9]}))
    image = ImageFile(
        img=source,
        json=source_json,
        entities={
            "sub": "01",
            "acq": modality,
            "desc": "preproc",
            "suffix": "VFA",
        },
    )

    published = workflow._publish_preprocessed_series(
        [image],
        anat_out_dir=tmp_path / "derivatives" / "anat",
        modality_label=modality,
    )

    assert published[0].img == (
        tmp_path
        / "derivatives"
        / "anat"
        / f"sub-01_acq-{modality}_desc-preproc_VFA.nii.gz"
    )
    assert published[0].img.exists()
    assert published[0].json is not None and published[0].json.exists()
    np.testing.assert_array_equal(nib.load(published[0].img).get_fdata(), 7)
    assert json.loads(published[0].json.read_text()) == {"FlipAngle": [3, 9]}


def test_published_preprocessed_series_refreshes_existing_derivative(tmp_path):
    workflow = _workflow(tmp_path)
    source = tmp_path / "work" / "sub-01_acq-SPGR_desc-preproc_VFA.nii.gz"
    source.parent.mkdir()
    destination_dir = tmp_path / "derivatives" / "anat"
    destination_dir.mkdir(parents=True)
    destination = destination_dir / source.name
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2)), np.eye(4)), source)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2)), np.eye(4)), destination)
    image = ImageFile(
        img=source,
        entities={
            "sub": "01",
            "acq": "SPGR",
            "desc": "preproc",
            "suffix": "VFA",
        },
    )

    workflow._publish_preprocessed_series(
        [image], anat_out_dir=destination_dir, modality_label="SPGR"
    )

    np.testing.assert_array_equal(nib.load(destination).get_fdata(), 1)


def test_spgr_and_b1_fit_despot1_and_skip_ssfp_models(
    tmp_path, monkeypatch, caplog
):
    from qmri_neuropipe.workflows.pipelines import relaxometry as relax

    modeling = RelaxometryModelingConfig(
        despot1={"enabled": True},
        despot2={"enabled": True},
        despot2fm={"enabled": True},
        mcdespot={"enabled": True},
    )
    workflow = RelaxometryWorkflow(
        PipelineConfig(
            bids_dir=tmp_path / "bids",
            output_dir=tmp_path / "derivatives",
        ),
        logging.getLogger("test-spgr-only-model-checks"),
        {},
        RelaxometryConfig(modeling=modeling),
    )
    spgr = _spgr(tmp_path, values=[1, 2], flip_angles=[3, 12])

    def fake_despot1(**kwargs):
        t1 = kwargs["out_dir"] / "T1.nii.gz"
        m0 = kwargs["out_dir"] / "M0.nii.gz"
        t1.touch()
        m0.touch()
        return {"t1": t1, "m0": m0}

    monkeypatch.setattr(relax, "fit_despot1", fake_despot1)
    context = {}
    b1_map = ImageFile(
        img=tmp_path / "B1.nii.gz",
        entities={"sub": "01", "suffix": "TB1map"},
    )
    _, results = workflow._run_model_fitting(
        context,
        [spgr],
        [],
        [],
        tmp_path / "params.json",
        tmp_path / "models",
        None,
        b1_map,
        "sub-01",
    )

    assert set(results) == {"DESPOT1"}
    assert context["model_fit_capabilities"]["DESPOT1"]["can_fit"] is True
    assert context["model_fit_capabilities"]["DESPOT2"]["can_fit"] is False
    assert set(context["models_skipped"]) == {
        "DESPOT2",
        "DESPOT2FM",
        "mcDESPOT",
    }
    assert "SSFP" in context["models_skipped"]["DESPOT2"]
    assert "Skipping DESPOT2 fitting" in caplog.text


def test_spgr_without_b1_skips_despot1(tmp_path, monkeypatch, caplog):
    from qmri_neuropipe.workflows.pipelines import relaxometry as relax

    workflow = RelaxometryWorkflow(
        PipelineConfig(
            bids_dir=tmp_path / "bids",
            output_dir=tmp_path / "derivatives",
        ),
        logging.getLogger("test-spgr-without-b1-model-check"),
        {},
        RelaxometryConfig(
            modeling=RelaxometryModelingConfig(despot1={"enabled": True})
        ),
    )
    spgr = _spgr(tmp_path, values=[1, 2], flip_angles=[3, 12])
    fit_despot1_mock = Mock()
    monkeypatch.setattr(relax, "fit_despot1", fit_despot1_mock)
    context = {}

    _, results = workflow._run_model_fitting(
        context,
        [spgr],
        [],
        [],
        tmp_path / "params.json",
        tmp_path / "models",
        None,
        None,
        "sub-01",
    )

    assert results == {}
    assert fit_despot1_mock.call_count == 0
    assert context["model_fit_capabilities"]["DESPOT1"] == {
        "requested": True,
        "can_fit": False,
        "missing_inputs": ["B1"],
        "status": "skipped",
    }
    assert context["models_skipped"] == {"DESPOT1": ["B1"]}
    assert "Skipping DESPOT1 fitting" in caplog.text


def test_reference_builder_supports_separate_3d_spgr_images(tmp_path):
    images = []
    for index, (value, flip_angle) in enumerate(((4, 4), (12, 12))):
        image_path = tmp_path / f"sub-01_flip-{index + 1}_VFA.nii.gz"
        json_path = tmp_path / f"sub-01_flip-{index + 1}_VFA.json"
        nib.save(
            nib.Nifti1Image(np.full((3, 3, 3), value, dtype=np.float32), np.eye(4)),
            image_path,
        )
        json_path.write_text(json.dumps({"FlipAngle": flip_angle}))
        images.append(
            ImageFile(
                img=image_path,
                json=json_path,
                entities={"sub": "01", "flip": str(index + 1), "suffix": "VFA"},
            )
        )

    reference = _workflow(tmp_path)._build_spgr_reference(
        images, tmp_path / "anat", {"subject": "01", "session": None}
    )

    np.testing.assert_array_equal(nib.load(reference.img).get_fdata(), 12)


def test_cached_spgr_still_registers_new_irspgr(tmp_path, monkeypatch):
    source = _spgr(tmp_path, values=[1, 7, 3], flip_angles=[2, 18, 7])
    workflow = _workflow(
        tmp_path, skip_existing=True,
        motion_correction={"enabled": True, "method": "fsl"},
    )
    monkeypatch.setattr(
        workflow, "_find_existing_preprocessed_series",
        lambda *args, modality_label, **kwargs: [source] if modality_label == "SPGR" else [],
    )
    ir = ImageFile(img=tmp_path / "ir.nii.gz", entities={"acq": "IRSPGR"})
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2)), np.diag([2., 2., 2., 1.])), ir.img)
    calls = []

    def fake_run(self, images, output_dir, reference_image, modality, **kwargs):
        calls.append((images, reference_image, modality))
        return images

    monkeypatch.setattr(RelaxometryMotionCorrectionStep, "run", fake_run)
    _, _, ir_final, reference = workflow._prepare_modeling_inputs(
        [source], [], [ir], tmp_path / "anat", tmp_path / "work",
        {"subject": "01", "session": None}, set(), set(),
    )
    assert calls == [([ir], reference, "IR-SPGR")]
    assert len(ir_final) == 1
    assert ir_final[0].img.parent == tmp_path / "anat"
    np.testing.assert_array_equal(nib.load(ir_final[0].img).get_fdata(), nib.load(ir.img).get_fdata())


@pytest.mark.parametrize("wrong_grid", [False, True])
def test_irspgr_registration_and_cache_use_shared_reference_grid(tmp_path, monkeypatch, wrong_grid):
    workflow = _workflow(tmp_path, motion_correction={"enabled": True, "method": "fsl"})
    step = next(s for s in workflow.steps if isinstance(s, RelaxometryMotionCorrectionStep))
    reference = ImageFile(img=tmp_path / "ref.nii.gz", entities={})
    affine = np.diag([1.2, 1.3, 1.4, 1.])
    nib.save(nib.Nifti1Image(np.ones((4, 5, 6)), affine), reference.img)
    source = ImageFile(
        img=tmp_path / "sub-01_acq-IRSPGR_T1w.nii.gz",
        entities={"sub": "01", "acq": "IRSPGR", "suffix": "T1w"},
    )
    nib.save(nib.Nifti1Image(np.ones((2, 3, 4)), np.eye(4)), source.img)
    output_dir = tmp_path / "corrected"
    output_dir.mkdir()
    if wrong_grid:
        nib.save(nib.load(source.img), output_dir / "sub-01_acq-IRSPGR_desc-preproc_T1w.nii.gz")
    registered = []

    def fake_register(moving, fixed, output):
        registered.append((moving, fixed))
        nib.save(nib.load(fixed), output)

    monkeypatch.setattr(step, "_register", fake_register)
    result = step.run([source], output_dir, reference_image=reference, modality="IR-SPGR")
    assert registered == [(source.img, reference.img)]
    nii = nib.load(result[0].img)
    assert nii.shape == (4, 5, 6)
    np.testing.assert_allclose(nii.affine, affine)
    step.run([source], output_dir, reference_image=reference, modality="IR-SPGR")
    assert len(registered) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_irspgr_preprocessing_is_published_with_metadata(tmp_path, monkeypatch, enabled):
    from qmri_neuropipe.workflows.pipelines import relaxometry as module

    workflow = RelaxometryWorkflow(
        PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out"),
        logging.getLogger("test-ir-preproc"), {},
        RelaxometryConfig(preprocessing=RelaxometryPreprocConfig(
            reorient={"enabled": enabled},
            denoising={"enabled": enabled, "method": "mrtrix"},
            degibbs={"enabled": enabled, "method": "mrtrix"},
        )),
    )
    spgr = _spgr(tmp_path, values=[1, 7, 3], flip_angles=[2, 18, 7])
    ir = ImageFile(
        img=tmp_path / "sub-01_desc-IRSPGR_T1w.nii.gz",
        json=tmp_path / "sub-01_desc-IRSPGR_T1w.json",
        entities={"sub": "01", "desc": "IRSPGR", "suffix": "T1w"},
    )
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3)), np.eye(4)), ir.img)
    ir.json.write_text(json.dumps({"InversionTime": 0.45, "FlipAngle": 5}))
    calls = []

    def fake_run(self, image, **kwargs):
        calls.append((type(self).__name__, image.img))
        return image

    for cls in (module.ReorientStep, module.DenoisingStep, module.GibbsUnringingStep):
        monkeypatch.setattr(cls, "run", fake_run)
    context = {"subject": "01", "session": None}
    _, _, outputs, _ = workflow._prepare_modeling_inputs(
        [spgr], [], [ir], tmp_path / "anat", tmp_path / "work", context, set(), set(),
    )
    ir_calls = [name for name, path in calls if path == ir.img]
    assert ir_calls == (["ReorientStep", "DenoisingStep", "GibbsUnringingStep"] if enabled else [])
    assert context["processed_irspgr"] == outputs
    assert outputs[0].img.parent == tmp_path / "anat"
    assert outputs[0].img.name == "sub-01_desc-IRSPGRpreproc_T1w.nii.gz"
    assert json.loads(outputs[0].json.read_text())["InversionTime"] == 0.45
    np.testing.assert_array_equal(nib.load(outputs[0].img).get_fdata(), 1)
