"""One-volume 4D images reach ANTsPy as 3D (ANTsPy segfaults on them)."""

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
        return path


def _save(path, shape):
    affine = np.diag([2.0, 2.0, 3.0, 1.0])
    affine[:3, 3] = [-10, 5, 7]
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    nib.save(nib.Nifti1Image(data, affine), path)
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
