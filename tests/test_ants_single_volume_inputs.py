"""Inputs that make ANTsPy segfault reach it in a form it can read.

A one-volume 4D image is read as 3D, and a stray NIfTI VECTOR intent is
cleared; the data and voxel grid are unchanged.
"""

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.interfaces import ants as ants_interface


class _FakeAnts:
    """Records the shape and affine of every file ANTsPy is asked to read."""

    def __init__(self):
        self.read = []

    def image_read(self, path):
        image = nib.load(path)
        self.read.append((image.shape, image.affine.copy(), np.asanyarray(image.dataobj).copy()))
        self.intents = [*getattr(self, "intents", []), int(image.header["intent_code"])]
        return path


def _save(path, shape, intent=None):
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = [-10, 5, 7]
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    image = nib.Nifti1Image(data, affine)
    if intent:
        image.header.set_intent(intent)
    nib.save(image, path)
    return affine, data


def test_one_volume_4d_image_is_read_as_3d_with_the_same_grid(tmp_path):
    affine, data = _save(tmp_path / "real_b0.nii.gz", (6, 5, 4, 1))
    fake = _FakeAnts()
    ants_interface._read_image(fake, tmp_path / "real_b0.nii.gz")
    shape, read_affine, read_data = fake.read[0]
    assert shape == (6, 5, 4)
    np.testing.assert_allclose(read_affine, affine)
    np.testing.assert_array_equal(read_data, data[..., 0])


@pytest.mark.parametrize("shape", [(6, 5, 4), (6, 5, 4, 3)])
def test_other_images_are_read_unchanged(tmp_path, shape):
    _save(tmp_path / "image.nii.gz", shape)
    fake = _FakeAnts()
    assert ants_interface._read_image(fake, tmp_path / "image.nii.gz") == str(tmp_path / "image.nii.gz")
    assert fake.read[0][0] == shape


@pytest.mark.parametrize("shape", [(6, 5, 4, 1), (6, 5, 4), (6, 5, 4, 3)])
def test_stray_vector_intent_is_cleared(tmp_path, shape):
    """The Synb0 real b0 was (X, Y, Z, 1) with a VECTOR intent from the DWI."""
    affine, data = _save(tmp_path / "real_b0.nii.gz", shape, intent="vector")
    assert int(nib.load(tmp_path / "real_b0.nii.gz").header["intent_code"]) == 1007
    fake = _FakeAnts()
    ants_interface._read_image(fake, tmp_path / "real_b0.nii.gz")
    read_shape, read_affine, read_data = fake.read[0]
    expected = data[..., 0] if shape[-1] == 1 and len(shape) == 4 else data
    assert read_shape == expected.shape
    assert fake.intents == [0]
    np.testing.assert_allclose(read_affine, affine)
    np.testing.assert_array_equal(read_data, expected)


def test_synb0_real_b0_is_written_without_vector_intent(tmp_path):
    import logging

    from qmri_neuropipe.core.config import PipelineConfig
    from qmri_neuropipe.core.types import DWIFile
    from qmri_neuropipe.lib.dmri.synb0 import Synb0EstimationStep

    dwi_path = tmp_path / "dwi.nii.gz"
    data = np.ones((4, 4, 3, 3), np.float32)
    image = nib.Nifti1Image(data, np.eye(4))
    image.header.set_intent("vector")
    nib.save(image, dwi_path)
    bval = tmp_path / "dwi.bval"
    bval.write_text("0 1000 0\n")
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "out", config_data={})
    step = Synb0EstimationStep(config, logging.getLogger(__name__))
    b0 = step._extract_mean_b0(DWIFile({}, dwi_path, None, bval), tmp_path / "real_b0.nii.gz")
    written = nib.load(b0)
    assert written.shape == (4, 4, 3, 1)
    assert int(written.header["intent_code"]) == 0


def test_unreadable_by_nibabel_falls_back_to_ants(tmp_path):
    odd = tmp_path / "image.mha"
    odd.write_text("not nifti")
    calls = []

    class _Ants:
        def image_read(self, path):
            calls.append(path)
            return "ants-image"

    assert ants_interface._read_image(_Ants(), odd) == "ants-image"
    assert calls == [str(odd)]
