import logging
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np

from qmri_neuropipe.core import ProcessingError
from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile, ImageFile
from qmri_neuropipe.interfaces import freesurfer, fsl
from qmri_neuropipe.interfaces.fsl import rotate_bvecs
from qmri_neuropipe.lib.anat.super_synth import extract_mean_b0_for_supersynth
from qmri_neuropipe.lib.common.registration import (
    CoregistrationStep,
    _bbregister_contrast,
    _coregistration_output_reference,
    _ensure_fsl_registration_nifti,
    _mrtrix_coregistration_grid_options,
    _mrtrix_header_alignment_matches,
    _spatial_grids_match,
    _synthmorph_coregistration_model,
    _write_header_registered_image,
)
from qmri_neuropipe.utils.execution_engine import ExecutionEngine
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)


def _config(
    tmp_path: Path,
    reference_image: str,
    method: str = "fsl",
    **coreg_options,
) -> PipelineConfig:
    return PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "derivatives",
        config_data={
            "dmri": {
                "preprocessing": {
                    "coregistration": {
                        "enabled": True,
                        "method": method,
                        "reference_image": reference_image,
                        **coreg_options,
                    }
                }
            }
        },
    )


def _context(tmp_path: Path) -> tuple[dict, DWIFile, ImageFile]:
    dwi_path = tmp_path / "sub-01_dwi.nii.gz"
    bval_path = tmp_path / "sub-01_dwi.bval"
    anat_path = tmp_path / "sub-01_T1w.nii.gz"
    for path in (dwi_path, bval_path, anat_path):
        path.touch()

    dwi = DWIFile(
        img=dwi_path,
        bval=bval_path,
        entities={"sub": "01", "suffix": "dwi"},
    )
    anat = ImageFile(
        img=anat_path,
        entities={"sub": "01", "suffix": "T1w"},
    )
    return {
        "current_image": dwi,
        "dwi_files": [dwi],
        "t1w_files": [anat],
        "t2w_files": [],
        "_execution_output_dir": tmp_path / "work",
    }, dwi, anat


def _fake_supersynth_outputs(input_image, output_dir, *args, **kwargs):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    synth_t1w = output_dir / "SynthT1.mgz"
    synth_t2w = output_dir / "SynthT2.mgz"
    synth_t1w.touch()
    synth_t2w.touch()
    return {"synth_t1w": synth_t1w, "synth_t2w": synth_t2w}


def _fake_mean_b0(input_dwi, output_path, *args, **kwargs):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.touch()
    return output_path


def test_dmri_supersynth_coregistration_prepares_synthetic_pair(tmp_path: Path):
    config = _config(
        tmp_path,
        "supersynth",
        skull_strip_registration=True,
        skull_strip_method="synthstrip",
    )
    context, _, anat = _context(tmp_path)
    engine = ExecutionEngine(config, logging.getLogger(__name__))
    step = CoregistrationStep(config, logging.getLogger(__name__), method="ants")

    with patch(
        "qmri_neuropipe.lib.anat.super_synth.extract_mean_b0_for_supersynth",
        side_effect=_fake_mean_b0,
    ), patch(
        "qmri_neuropipe.lib.anat.super_synth.ensure_supersynth_outputs_for_image",
        side_effect=_fake_supersynth_outputs,
    ):
        kwargs = engine._prepare_step_kwargs(step, context)

    assert kwargs["target"] == anat.img
    assert kwargs["target_modality"] == "T1w"
    assert kwargs["options"]["registration_fixed"].name == "SynthT1.mgz"
    assert kwargs["options"]["registration_moving"].name == "SynthT1.mgz"
    assert kwargs["options"]["application_fixed"] == anat.img
    assert kwargs["options"]["skull_strip_registration"] is True
    assert kwargs["options"]["skull_strip_method"] == "synthstrip"
    assert "registration_fixed_extras" not in kwargs["options"]


def test_dmri_supersynth_multivariate_adds_t2w_channel(tmp_path: Path):
    config = _config(tmp_path, "supersynth_multivariate")
    context, _, _ = _context(tmp_path)
    engine = ExecutionEngine(config, logging.getLogger(__name__))
    step = CoregistrationStep(config, logging.getLogger(__name__), method="ants")

    with patch(
        "qmri_neuropipe.lib.anat.super_synth.extract_mean_b0_for_supersynth",
        side_effect=_fake_mean_b0,
    ), patch(
        "qmri_neuropipe.lib.anat.super_synth.ensure_supersynth_outputs_for_image",
        side_effect=_fake_supersynth_outputs,
    ):
        kwargs = engine._prepare_step_kwargs(step, context)

    assert kwargs["options"]["registration_fixed_extras"][0].name == "SynthT2.mgz"
    assert kwargs["options"]["registration_moving_extras"][0].name == "SynthT2.mgz"


def test_dmri_supersynth_coregistration_preserves_fsl_backend(tmp_path: Path):
    config = _config(tmp_path, "supersynth")
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)

    workflow._add_coregistration_step(
        config.get("dmri.preprocessing"),
        {},
    )

    assert len(workflow.steps) == 1
    assert workflow.steps[0].method == "fsl"


def test_fsl_multivariate_request_falls_back_to_single_synthetic_pair(tmp_path: Path):
    config = _config(tmp_path, "supersynth_multivariate")
    context, _, _ = _context(tmp_path)
    engine = ExecutionEngine(config, logging.getLogger(__name__))
    step = CoregistrationStep(config, logging.getLogger(__name__), method="fsl")

    with patch(
        "qmri_neuropipe.lib.anat.super_synth.extract_mean_b0_for_supersynth",
        side_effect=_fake_mean_b0,
    ), patch(
        "qmri_neuropipe.lib.anat.super_synth.ensure_supersynth_outputs_for_image",
        side_effect=_fake_supersynth_outputs,
    ):
        kwargs = engine._prepare_step_kwargs(step, context)

    assert "registration_fixed_extras" not in kwargs["options"]
    assert "registration_moving_extras" not in kwargs["options"]


def test_dmri_supersynth_coregistration_preserves_freesurfer_backend(tmp_path: Path):
    config = _config(tmp_path, "supersynth", method="freesurfer")
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)

    workflow._add_coregistration_step(
        config.get("dmri.preprocessing"),
        {},
    )

    assert len(workflow.steps) == 1
    assert workflow.steps[0].method == "freesurfer"


def test_dmri_supersynth_coregistration_preserves_synthmorph_backend(tmp_path: Path):
    config = _config(tmp_path, "supersynth", method="synthmorph")
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)

    workflow._add_coregistration_step(
        config.get("dmri.preprocessing"),
        {},
    )

    assert len(workflow.steps) == 1
    assert workflow.steps[0].method == "synthmorph"


def test_synthmorph_coregistration_applies_proxy_transform_to_original_dwi(
    tmp_path: Path,
    monkeypatch,
):
    config = _config(tmp_path, "supersynth", method="synthmorph")
    dwi_path = tmp_path / "sub-01_dwi.nii.gz"
    bval_path = tmp_path / "sub-01_dwi.bval"
    bvec_path = tmp_path / "sub-01_dwi.bvec"
    original_fixed = tmp_path / "sub-01_T1w.nii.gz"
    proxy_moving = tmp_path / "moving_SynthT1.mgz"
    proxy_fixed = tmp_path / "fixed_SynthT1.mgz"
    dwi_data = np.ones((4, 5, 6, 2), dtype=np.float32)
    nib.save(nib.Nifti1Image(dwi_data, np.eye(4)), dwi_path)
    nib.save(
        nib.Nifti1Image(np.ones((7, 8, 9), dtype=np.float32), np.diag([2, 2, 2, 1])),
        original_fixed,
    )
    nib.save(nib.MGHImage(np.ones((4, 5, 6), dtype=np.float32), np.eye(4)), proxy_moving)
    nib.save(nib.MGHImage(np.ones((7, 8, 9), dtype=np.float32), np.eye(4)), proxy_fixed)
    bval_path.write_text("0 1000\n")
    bvec_path.write_text("1 0\n0 1\n0 0\n")
    dwi = DWIFile(
        img=dwi_path,
        bval=bval_path,
        bvec=bvec_path,
        entities={"sub": "01", "suffix": "dwi"},
    )
    calls = []

    def fake_register(**kwargs):
        calls.append(("register", kwargs))
        Path(kwargs["transform_out"]).touch()
        return kwargs["transform_out"]

    def fake_lta_to_fsl(in_lta, out_file, src, trg, force=False):
        calls.append(("lta_to_fsl", in_lta, out_file, src, trg, force))
        np.savetxt(out_file, np.eye(4))
        return out_file

    def fake_apply_xfm_4d(**kwargs):
        calls.append(("apply", kwargs))
        source = nib.load(str(kwargs["in_file"]))
        reference = nib.load(str(kwargs["ref_file"]))
        shape = (*reference.shape[:3], source.shape[3])
        nib.save(
            nib.Nifti1Image(np.zeros(shape, dtype=np.float32), reference.affine),
            kwargs["out_file"],
        )
        return kwargs["out_file"]

    def fake_rotate_bvecs(in_bvec, mat, out_bvec):
        calls.append(("rotate", in_bvec, mat, out_bvec))
        Path(out_bvec).write_text(Path(in_bvec).read_text())
        return out_bvec

    monkeypatch.setattr(freesurfer, "mri_synthmorph_register", fake_register)
    monkeypatch.setattr(freesurfer, "lta_to_fsl", fake_lta_to_fsl)
    monkeypatch.setattr(fsl, "apply_xfm_4d", fake_apply_xfm_4d)
    monkeypatch.setattr(fsl, "rotate_bvecs", fake_rotate_bvecs)

    result = CoregistrationStep(
        config,
        logging.getLogger(__name__),
        method="synthmorph",
    ).run(
        dwi,
        tmp_path / "work",
        target=proxy_fixed,
        target_modality="T1w",
        options={
            "registration_moving": proxy_moving,
            "registration_fixed": proxy_fixed,
            "application_fixed": original_fixed,
            "output_resolution": "anatomical",
            "synthmorph_model": "rigid",
        },
        force=True,
    )

    register_call = next(call[1] for call in calls if call[0] == "register")
    conversion_call = next(call for call in calls if call[0] == "lta_to_fsl")
    apply_call = next(call[1] for call in calls if call[0] == "apply")
    assert register_call["moving"] == proxy_moving
    assert register_call["target"] == proxy_fixed
    assert register_call["model"] == "rigid"
    assert conversion_call[3] == dwi_path
    assert conversion_call[4] == original_fixed
    assert apply_call["in_file"] == dwi_path
    assert apply_call["ref_file"] == original_fixed
    assert nib.load(str(result.img)).shape == (7, 8, 9, 2)
    assert result.bvec is not None and Path(result.bvec).exists()


def test_synthmorph_coregistration_rejects_deformable_models():
    with np.testing.assert_raises_regex(ProcessingError, "linear model"):
        _synthmorph_coregistration_model({"synthmorph_model": "deform"})


def test_supersynth_mean_b0_uses_all_low_b_volumes(tmp_path: Path):
    dwi_path = tmp_path / "sub-01_dwi.nii.gz"
    bval_path = tmp_path / "sub-01_dwi.bval"
    output_path = tmp_path / "mean_b0.nii.gz"
    data = np.stack([
        np.full((2, 2, 2), 2.0),
        np.full((2, 2, 2), 8.0),
        np.full((2, 2, 2), 100.0),
    ], axis=3)
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(dwi_path))
    np.savetxt(bval_path, np.array([[0, 25, 1000]]), fmt="%g")
    dwi = DWIFile(
        img=dwi_path,
        bval=bval_path,
        entities={"sub": "01", "suffix": "dwi"},
    )

    result = extract_mean_b0_for_supersynth(
        dwi,
        output_path,
        logging.getLogger(__name__),
    )

    mean_b0 = np.asarray(nib.load(str(result)).dataobj)
    assert mean_b0.shape == (2, 2, 2)
    assert np.allclose(mean_b0, 5.0)


def test_fsl_registration_converts_mgz_input_to_nifti(tmp_path: Path):
    mgz_path = tmp_path / "SynthT1.mgz"
    data = np.arange(24, dtype=np.float32).reshape((2, 3, 4))
    affine = np.array(
        [
            [1.5, 0.0, 0.0, 10.0],
            [0.0, 2.0, 0.0, -5.0],
            [0.0, 0.0, 2.5, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    nib.save(nib.MGHImage(data, affine), mgz_path)

    result = _ensure_fsl_registration_nifti(
        mgz_path,
        tmp_path,
        "moving",
        logging.getLogger(__name__),
    )

    converted = nib.load(result)
    assert result.name == "fsl_moving_SynthT1.nii.gz"
    np.testing.assert_allclose(np.asarray(converted.dataobj), data)
    np.testing.assert_allclose(converted.affine, affine)


def test_native_coregistration_uses_exact_input_dwi_grid(tmp_path: Path):
    dwi = tmp_path / "dwi_128x128x70.nii.gz"
    synthetic_fixed = tmp_path / "SynthT1.mgz"
    anatomical = tmp_path / "T1w_256x256x256.nii.gz"

    assert _coregistration_output_reference(
        dwi,
        synthetic_fixed,
        anatomical,
        "native",
    ) == dwi
    assert _coregistration_output_reference(
        dwi,
        synthetic_fixed,
        anatomical,
        "dwi",
    ) == dwi
    assert _coregistration_output_reference(
        dwi,
        synthetic_fixed,
        anatomical,
        "anatomical",
    ) == anatomical


def test_bbregister_defaults_to_dti_contrast_for_dwi():
    assert _bbregister_contrast({}, is_dwi=True, target_modality="T1w") == "dti"
    assert (
        _bbregister_contrast(
            {"contrast_type": "t1"},
            is_dwi=True,
            target_modality="T1w",
        )
        == "t1"
    )


def test_native_mrtrix_application_omits_template(tmp_path: Path):
    dwi = tmp_path / "dwi.nii.gz"

    native_options = _mrtrix_coregistration_grid_options(dwi, "native")
    assert native_options == {"strides": dwi}

    anatomical_options = _mrtrix_coregistration_grid_options(dwi, "anatomical")
    assert anatomical_options == {"strides": dwi, "template": dwi}


def test_spatial_grid_check_rejects_same_resolution_with_changed_matrix(tmp_path: Path):
    original = tmp_path / "original.nii.gz"
    changed = tmp_path / "changed.nii.gz"
    same = tmp_path / "same.nii.gz"
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(np.zeros((128, 128, 70)), affine), original)
    nib.save(nib.Nifti1Image(np.zeros((129, 129, 129)), affine), changed)
    nib.save(nib.Nifti1Image(np.zeros((128, 128, 70)), affine), same)

    assert _spatial_grids_match(original, same)
    assert not _spatial_grids_match(original, changed)


def test_mrtrix_native_header_alignment_accepts_expected_changed_affine(tmp_path: Path):
    source_path = tmp_path / "source_dwi.nii.gz"
    output_path = tmp_path / "coreg_dwi.nii.gz"
    transform_path = tmp_path / "transform_mrtrix.txt"
    data = np.arange(5 * 6 * 7 * 2, dtype=np.float32).reshape((5, 6, 7, 2))
    source_affine = np.diag([2.0, 2.0, 2.5, 1.0])
    transform = np.eye(4)
    transform[:3, :3] = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    transform[:3, 3] = [4.0, -3.0, 2.0]
    output_affine = np.linalg.inv(transform) @ source_affine

    nib.save(nib.Nifti1Image(data, source_affine), source_path)
    nib.save(nib.Nifti1Image(data, output_affine), output_path)
    np.savetxt(transform_path, transform)

    assert not _spatial_grids_match(output_path, source_path)
    assert _mrtrix_header_alignment_matches(
        output_path,
        source_path,
        transform_path,
    )


def test_mrtrix_native_header_alignment_rejects_resampled_or_wrong_output(tmp_path: Path):
    source_path = tmp_path / "source_dwi.nii.gz"
    wrong_shape_path = tmp_path / "wrong_shape.nii.gz"
    wrong_affine_path = tmp_path / "wrong_affine.nii.gz"
    transform_path = tmp_path / "transform_mrtrix.txt"
    source_affine = np.diag([2.0, 2.0, 2.5, 1.0])
    transform = np.eye(4)
    transform[:3, 3] = [4.0, -3.0, 2.0]

    nib.save(nib.Nifti1Image(np.zeros((5, 6, 7, 2)), source_affine), source_path)
    nib.save(nib.Nifti1Image(np.zeros((6, 6, 7, 2)), source_affine), wrong_shape_path)
    nib.save(nib.Nifti1Image(np.zeros((5, 6, 7, 2)), source_affine), wrong_affine_path)
    np.savetxt(transform_path, transform)

    assert not _mrtrix_header_alignment_matches(
        wrong_shape_path,
        source_path,
        transform_path,
    )
    assert not _mrtrix_header_alignment_matches(
        wrong_affine_path,
        source_path,
        transform_path,
    )


def test_header_registration_preserves_voxels_matrix_and_resolution(tmp_path: Path):
    source_path = tmp_path / "source_dwi.nii.gz"
    output_path = tmp_path / "header_coreg_dwi.nii.gz"
    data = np.arange(5 * 6 * 7 * 2, dtype=np.int16).reshape((5, 6, 7, 2))
    source_affine = np.diag([2.0, 2.0, 2.0, 1.0])
    nib.save(nib.Nifti1Image(data, source_affine), source_path)
    transform = np.eye(4)
    transform[:3, :3] = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    transform[:3, 3] = [10.0, -4.0, 3.0]

    _write_header_registered_image(source_path, output_path, transform)

    source = nib.load(str(source_path))
    output = nib.load(str(output_path))
    assert output.shape == source.shape
    np.testing.assert_array_equal(np.asanyarray(output.dataobj), data)
    np.testing.assert_allclose(
        nib.affines.voxel_sizes(output.affine),
        nib.affines.voxel_sizes(source.affine),
    )
    np.testing.assert_allclose(output.affine, transform @ source.affine)
    np.testing.assert_allclose(output.get_qform(), output.get_sform(), atol=1e-6)


def test_bvec_rotation_uses_only_proper_rotation_component(tmp_path: Path):
    bvec_path = tmp_path / "input.bvec"
    matrix_path = tmp_path / "transform.mat"
    output_path = tmp_path / "output.bvec"
    bvec_path.write_text("1 0 0\n0 1 0\n0 0 0\n")
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([2.0, 3.0, 4.0])
    np.savetxt(matrix_path, affine)

    rotate_bvecs(bvec_path, matrix_path, output_path)

    rotated = np.loadtxt(output_path)
    np.testing.assert_allclose(rotated[:, 0], [0.0, 1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(rotated[:, 1], [-1.0, 0.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(rotated[:, 2], [0.0, 0.0, 0.0], atol=1e-7)


def test_anatomical_sampling_grid_preserves_center_and_sets_requested_spacing(tmp_path):
    from qmri_neuropipe.lib.common.registration import (
        _anatomical_spacing_reference,
        parse_coregistration_resolution,
    )

    anatomy = tmp_path / "anat.nii.gz"
    shape = (5, 10, 15)
    affine = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    nib.save(nib.Nifti1Image(np.zeros(shape), affine), anatomy)
    spacing = parse_coregistration_resolution("2")
    reference = _anatomical_spacing_reference(anatomy, (spacing,) * 3, tmp_path / "grid.nii.gz")
    grid = nib.load(reference)
    assert grid.shape == (3, 5, 8)
    assert grid.header.get_zooms() == (2, 2, 2)
    np.testing.assert_allclose(
        nib.affines.apply_affine(grid.affine, (np.array(grid.shape) - 1) / 2),
        nib.affines.apply_affine(affine, (np.array(shape) - 1) / 2),
    )
    assert _mrtrix_coregistration_grid_options(reference, spacing)["template"] == reference
    assert nib.load(anatomy).shape == shape


# --- moving_image / fixed_image ---------------------------------------------

import pytest  # noqa: E402

from qmri_neuropipe.core import ValidationError  # noqa: E402
from qmri_neuropipe.lib.common.registration import resolve_registration_images  # noqa: E402


@pytest.mark.parametrize(
    ("reference", "options", "expected"),
    [
        ("auto", {}, ("auto", None, "native", False)),
        ("T1w", {}, ("T1w", None, "native", False)),
        ("t2w", {"moving_image": "mean_b0"}, ("T2w", "mean_b0", "native", False)),
        ("T1w", {"fixed_image": "supersynth", "moving_image": "AUTO"}, ("T1w", None, "supersynth", False)),
        ("T1w", {"moving_image": "supersynth"}, ("T1w", "supersynth", "native", False)),
        (
            "T2w",
            {"moving_image": "supersynth", "fixed_image": "supersynth", "supersynth_registration": "multivariate"},
            ("T2w", "supersynth", "supersynth", True),
        ),
        # Deprecated SuperSynth references keep working.
        ("supersynth", {}, ("auto", "supersynth", "supersynth", False)),
        ("supersynth", {"supersynth_input": "t2w"}, ("T2w", "supersynth", "supersynth", False)),
        ("supersynth", {"moving_image": "mean_b0"}, ("auto", "mean_b0", "supersynth", False)),
        ("supersynth_multivariate", {}, ("auto", "supersynth", "supersynth", True)),
        ("synthT1w", {}, ("auto", "supersynth", "supersynth", False)),
    ],
)
def test_resolve_registration_images(reference, options, expected):
    images = resolve_registration_images(reference, options)
    assert (images.reference, images.moving_image, images.fixed_image, images.multivariate) == expected


def test_legacy_supersynth_reference_warns(caplog):
    with caplog.at_level(logging.WARNING):
        resolve_registration_images("supersynth", {}, logger=logging.getLogger("t"))
    assert "deprecated" in caplog.text


def test_anatomical_moving_image_choices():
    images = resolve_registration_images("T1w", {}, modality="anat")
    assert images.moving_image == "native"
    with pytest.raises(ValidationError):
        resolve_registration_images("T1w", {"moving_image": "mean_b0"}, modality="anat")


@pytest.mark.parametrize(
    ("reference", "options"),
    [
        ("T1w", {"moving_image": "b0"}),
        ("T1w", {"fixed_image": "synth"}),
        ("FLAIR", {}),
        ("supersynth_multivariate", {"moving_image": "mean_b0"}),
        ("T1w", {"supersynth_registration": "multivariate"}),
    ],
)
def test_resolve_registration_images_rejects_bad_choices(reference, options):
    with pytest.raises(ValidationError):
        resolve_registration_images(reference, options)


def _prepare(tmp_path, reference, **options):
    config = _config(tmp_path, reference, **options)
    context, _, anat = _context(tmp_path)
    engine = ExecutionEngine(config, logging.getLogger(__name__))
    step = CoregistrationStep(config, logging.getLogger(__name__), method="ants")
    with patch(
        "qmri_neuropipe.lib.anat.super_synth.extract_mean_b0_for_supersynth",
        side_effect=_fake_mean_b0,
    ) as mean_b0, patch(
        "qmri_neuropipe.lib.anat.super_synth.ensure_supersynth_outputs_for_image",
        side_effect=_fake_supersynth_outputs,
    ) as synth:
        kwargs = engine._prepare_step_kwargs(step, context)
    return kwargs, anat, mean_b0, synth


def test_plain_t1w_reference_runs_no_supersynth(tmp_path):
    kwargs, anat, mean_b0, synth = _prepare(tmp_path, "T1w", moving_image="mean_b0")
    assert kwargs["target"] == anat.img
    assert kwargs["options"]["moving_image"] == "mean_b0"
    assert "registration_moving" not in kwargs["options"]
    assert "registration_fixed" not in kwargs["options"]
    assert not mean_b0.called and not synth.called


def test_supersynth_fixed_with_native_mean_b0_moving(tmp_path):
    kwargs, anat, mean_b0, synth = _prepare(tmp_path, "supersynth", moving_image="mean_b0")
    opts = kwargs["options"]
    assert opts["registration_fixed"].parent.name == "fixed_anatomical"
    assert "registration_moving" not in opts
    assert opts["moving_image"] == "mean_b0"
    assert opts["application_fixed"] == anat.img
    assert not mean_b0.called and synth.call_count == 1


def test_supersynth_moving_with_native_anatomical_fixed(tmp_path):
    kwargs, anat, mean_b0, synth = _prepare(tmp_path, "T1w", moving_image="supersynth")
    opts = kwargs["options"]
    assert opts["registration_moving"].parent.name == "moving_dwi"
    assert "registration_fixed" not in opts
    assert kwargs["target"] == anat.img
    assert mean_b0.called and synth.call_count == 1


def _estimation_step(tmp_path, moving_image, target_modality="T1w"):
    from qmri_neuropipe.lib.common.registration import _CoregRun

    config = _config(tmp_path, "T1w")
    step = CoregistrationStep(config, logging.getLogger(__name__), method="ants")
    dwi = DWIFile(img=tmp_path / "dwi.nii.gz", entities={"sub": "01", "suffix": "dwi"})
    run = _CoregRun(
        context=None, input_image=dwi, in_path=dwi.img, is_dwi=True, entities={},
        target=tmp_path / "T1w.nii.gz", target_path=tmp_path / "T1w.nii.gz",
        target_modality=target_modality,
        options={} if moving_image is None else {"moving_image": moving_image},
        kwargs={"force": True}, output_dir=tmp_path,
    )
    return step, run


@pytest.mark.parametrize(
    ("moving_image", "target_modality", "expected"),
    [
        (None, "T1w", "temp_avg_dwi_ref.nii.gz"),
        ("mean_b0", "T1w", "temp_avg_b0_ref.nii.gz"),
        ("mean_dwi", "T2w", "temp_avg_dwi_ref.nii.gz"),
    ],
)
def test_step_builds_requested_moving_image(tmp_path, monkeypatch, moving_image, target_modality, expected):
    from qmri_neuropipe.interfaces import mrtrix

    calls = []
    monkeypatch.setattr(mrtrix, "dwiextract", lambda *a, **k: calls.append(("extract", k)))
    monkeypatch.setattr(mrtrix, "mrmath", lambda *a, **k: calls.append(("mean", k)))
    step, run = _estimation_step(tmp_path, moving_image, target_modality)

    step._prepare_estimation_images(run)

    assert run.moving_for_reg.name == expected
    extract = calls[0][1]
    assert extract.get("bzero", False) is (expected == "temp_avg_b0_ref.nii.gz")


def test_step_rejects_supersynth_moving_without_prepared_image(tmp_path):
    step, run = _estimation_step(tmp_path, "supersynth")
    with pytest.raises(ProcessingError):
        step._prepare_estimation_images(run)


def test_t2w_reference_selects_t2w_and_falls_back_to_t1w(tmp_path):
    config = _config(tmp_path, "T2w")
    context, _, anat = _context(tmp_path)
    engine = ExecutionEngine(config, logging.getLogger(__name__))
    step = CoregistrationStep(config, logging.getLogger(__name__), method="ants")
    kwargs = engine._prepare_step_kwargs(step, context)
    assert kwargs["target"] == anat.img and kwargs["target_modality"] == "T1w"

    t2w_path = tmp_path / "sub-01_T2w.nii.gz"
    t2w_path.touch()
    context["t2w_files"] = [ImageFile(img=t2w_path, entities={"sub": "01", "suffix": "T2w"})]
    kwargs = engine._prepare_step_kwargs(step, context)
    assert kwargs["target"] == t2w_path and kwargs["target_modality"] == "T2w"
