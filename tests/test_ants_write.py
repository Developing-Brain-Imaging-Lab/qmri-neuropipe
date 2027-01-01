"""ANTs image writes that run out of disk space must not pass silently."""
from __future__ import annotations

from types import SimpleNamespace

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.interfaces.ants import _write_image


def _fake_ants(keep: float):
    """An ANTsPy whose write stops after ``keep`` of the file, without an error."""

    def image_write(image, filename):
        nib.save(image, filename)
        with open(filename, "r+b") as stream:
            size = stream.seek(0, 2)
            stream.truncate(int(size * keep))

    return SimpleNamespace(image_write=image_write)


@pytest.fixture
def image():
    data = np.random.default_rng(0).random((12, 13, 14, 3), dtype=np.float32)
    return nib.Nifti1Image(data, np.eye(4))


@pytest.mark.parametrize("name", ["dwi.nii.gz", "dwi.nii"])
def test_complete_write_is_kept(tmp_path, image, name):
    _write_image(_fake_ants(1), image, tmp_path / name)
    assert nib.load(tmp_path / name).shape == image.shape


@pytest.mark.parametrize("name", ["dwi.nii.gz", "dwi.nii"])
@pytest.mark.parametrize("keep", [0, 0.5])
def test_cut_off_write_names_the_disk_and_is_removed(tmp_path, image, name, keep):
    with pytest.raises(OSError, match="disk or your quota is probably full"):
        _write_image(_fake_ants(keep), image, tmp_path / name)
    assert not (tmp_path / name).exists()
