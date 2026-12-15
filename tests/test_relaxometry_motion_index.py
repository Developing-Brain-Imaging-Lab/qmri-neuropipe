import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
from scipy.io import savemat

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import ImageFile
from qmri_neuropipe.interfaces import fsl
from qmri_neuropipe.lib.relax import motion_index as mi
from qmri_neuropipe.lib.relax.motion import RelaxometryMotionCorrectionStep


def _translation(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, 3] = [x, y, z]
    return matrix


def _rotation_z(degrees: float) -> np.ndarray:
    theta = np.radians(degrees)
    matrix = np.eye(4)
    matrix[:2, :2] = [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
    return matrix


def _image(path: Path, shape=(5, 5, 5), affine=None) -> Path:
    nib.save(
        nib.Nifti1Image(np.ones(shape, dtype=np.float32), np.eye(4) if affine is None else affine),
        path,
    )
    return path


# --- measures ---------------------------------------------------------------
def test_rms_is_zero_for_identity_and_translation_magnitude_for_shift():
    assert mi.rms_displacement(np.eye(4), [0, 0, 0]) == pytest.approx(0.0)
    assert mi.rms_displacement(_translation(3, 4, 0), [10, -5, 2]) == pytest.approx(5.0)


def test_rms_matches_sampled_displacement_over_sphere():
    rng = np.random.default_rng(0)
    transform = _rotation_z(2.0) @ _translation(0.5, -0.3, 0.2)
    center = np.array([1.0, 2.0, 3.0])
    radius = 80.0
    directions = rng.normal(size=(200_000, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = center + directions * radius * rng.random((200_000, 1)) ** (1 / 3)
    moved = points @ transform[:3, :3].T + transform[:3, 3]
    sampled = np.sqrt(np.mean(np.sum((moved - points) ** 2, axis=1)))
    assert mi.rms_displacement(transform, center, radius) == pytest.approx(sampled, rel=1e-2)


def test_rigid_rms_is_inverse_invariant():
    transform = _rotation_z(3.0) @ _translation(1.0, 2.0, -1.0)
    center = [5.0, -4.0, 10.0]
    assert mi.rms_displacement(transform, center) == pytest.approx(
        mi.rms_displacement(np.linalg.inv(transform), center)
    )


def test_rotation_angle():
    assert mi.rotation_angle_deg(_rotation_z(4.0)) == pytest.approx(4.0)


# --- readers ------------------------------------------------------------------
def test_ants_mat_is_converted_from_lps_to_ras(tmp_path):
    path = tmp_path / "0GenericAffine.mat"
    parameters = np.array([1, 0, 0, 0, 1, 0, 0, 0, 1, 3.0, 0.0, 1.0])
    savemat(
        path,
        {"AffineTransform_double_3_3": parameters.reshape(12, 1), "fixed": np.zeros((3, 1))},
        format="4",
    )
    np.testing.assert_allclose(mi.ants_affine_to_ras(path), _translation(-3.0, 0.0, 1.0))


def test_fsl_mat_uses_fsl_scaled_voxel_convention(tmp_path):
    image = _image(tmp_path / "image.nii.gz")
    matrix = tmp_path / "flirt.mat"
    np.savetxt(matrix, _translation(2.0, 0.0, 0.0))
    world = mi.fsl_affine_to_ras(matrix, image, image)
    # FSL flips x for images with a positive-determinant affine.
    np.testing.assert_allclose(world, _translation(-2.0, 0.0, 0.0), atol=1e-9)


def test_lta_ras_to_ras_is_read(tmp_path):
    image = _image(tmp_path / "image.nii.gz")
    lta = tmp_path / "transform.lta"
    lta.write_text(
        "type      = 1 # LINEAR_RAS_TO_RAS\nnxforms   = 1\nmean      = 0.0 0.0 0.0\n"
        "sigma     = 1.0\n1 4 4\n1 0 0 1.5\n0 1 0 0\n0 0 1 0\n0 0 0 1\n"
    )
    np.testing.assert_allclose(mi.lta_affine_to_ras(lta, image, image), _translation(1.5))


# --- tables -------------------------------------------------------------------
def test_relative_motion_continues_across_series_and_summary(tmp_path):
    first = mi.motion_rows(
        [np.eye(4), _translation(1.0)], center=[0, 0, 0], modality="SPGR", series="a"
    )
    previous = mi.fill_relative(first, center=[0, 0, 0])
    second = mi.motion_rows([_translation(3.0), None], center=[0, 0, 0], modality="SPGR", series="b")
    mi.fill_relative(second, center=[0, 0, 0], previous=previous)
    rows = first + second

    assert rows[0]["rel_rms_mm"] is None
    assert rows[1]["rel_rms_mm"] == pytest.approx(1.0)
    assert rows[2]["rel_rms_mm"] == pytest.approx(2.0)
    assert rows[3]["abs_rms_mm"] is None

    table = mi.write_motion_table(rows, tmp_path / "motion_timeseries.tsv")
    loaded = mi.read_motion_table(table)
    summary = mi.summarize(loaded)["Overall"]
    assert summary["MeanAbsoluteRMS_mm"] == pytest.approx(4.0 / 3.0)
    assert summary["MeanRelativeRMS_mm"] == pytest.approx(1.5)
    assert summary["MaxAbsoluteRMS_mm"] == pytest.approx(3.0)


# --- step integration -----------------------------------------------------------
def _step(tmp_path: Path, options: dict) -> RelaxometryMotionCorrectionStep:
    config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out")
    return RelaxometryMotionCorrectionStep(
        config, logging.getLogger("test-motion-index"), {}, method="fsl", options=options
    )


def test_motion_index_option_is_not_forwarded_to_backends(tmp_path):
    step = _step(tmp_path, {"dof": 6, "motion_index": {"enabled": True, "radius_mm": 50}})
    assert "motion_index" not in step.options
    assert step.motion_index_enabled
    assert step.motion_index_radius == 50.0


def test_motion_index_disabled_by_default_writes_no_table(tmp_path, monkeypatch):
    def fake_flirt(**kwargs):
        nib.save(nib.load(kwargs["in_file"]), kwargs["out_file"])
        if kwargs.get("omat"):
            np.savetxt(kwargs["omat"], np.eye(4))
        return kwargs["out_file"], kwargs.get("omat")

    monkeypatch.setattr(fsl, "flirt", fake_flirt)
    step = _step(tmp_path, {})
    moving = ImageFile(img=_image(tmp_path / "sub-01_acq-SPGR_flip-1_VFA.nii.gz"),
                       entities={"sub": "01", "acq": "SPGR", "flip": "1", "suffix": "VFA"})
    reference = ImageFile(img=_image(tmp_path / "ref.nii.gz"), entities={"suffix": "VFA"})
    step.run([moving], tmp_path / "moco", reference_image=reference, modality="SPGR")

    assert step.motion_tables == []
    assert not list((tmp_path / "moco").glob("*timeseries.tsv"))


def test_motion_index_writes_per_series_table(tmp_path, monkeypatch):
    shifts = iter([1.0, 2.0])

    def fake_flirt(**kwargs):
        nib.save(nib.load(kwargs["in_file"]), kwargs["out_file"])
        if kwargs.get("omat"):
            np.savetxt(kwargs["omat"], _translation(next(shifts)))
        return kwargs["out_file"], kwargs.get("omat")

    monkeypatch.setattr(fsl, "flirt", fake_flirt)
    step = _step(tmp_path, {"motion_index": True})
    images = [
        ImageFile(
            img=_image(tmp_path / f"sub-01_acq-SPGR_flip-{flip}_VFA.nii.gz"),
            entities={"sub": "01", "acq": "SPGR", "flip": str(flip), "suffix": "VFA"},
        )
        for flip in (1, 2)
    ]
    reference = ImageFile(img=_image(tmp_path / "ref.nii.gz"), entities={"suffix": "VFA"})
    step.run(images, tmp_path / "moco", reference_image=reference, modality="SPGR")

    assert len(step.motion_tables) == 2
    assert step.motion_tables[0].name == "sub-01_acq-SPGR_flip-1_desc-motion_timeseries.tsv"
    rows = [row for table in step.motion_tables for row in mi.read_motion_table(table)]
    assert [row["abs_rms_mm"] for row in rows] == pytest.approx([1.0, 2.0])
    assert rows[0]["rel_rms_mm"] is None
    assert rows[1]["rel_rms_mm"] == pytest.approx(1.0)
