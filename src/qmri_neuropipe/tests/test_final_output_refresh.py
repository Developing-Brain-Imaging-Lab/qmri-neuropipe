import logging
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core import utils
from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.utils.data_io import DataIOManager


def test_newer_workflow_output_replaces_stale_final_image_with_skip_existing(tmp_path: Path):
    output_dir = tmp_path / "derivatives"
    source = tmp_path / "work" / "registration" / "sub-01_desc-coreg_dwi.nii.gz"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"new-coregistration")
    target = output_dir / "sub-01" / "dwi" / "sub-01_desc-preproc_dwi.nii.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"old-preprocessed")
    os.utime(target, (100, 100))
    os.utime(source, (200, 200))

    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=output_dir,
        config_data={"skip_existing": True},
    )
    dwi = DWIFile(
        img=source,
        entities={"sub": "01", "desc": "coreg", "suffix": "dwi"},
    )

    DataIOManager(config, logging.getLogger(__name__)).save_final_outputs(
        {"subject": "01", "preprocessed_dwis": [dwi], "preprocessed_masks": [None]},
        output_dir,
        skip_existing=True,
    )

    assert target.read_bytes() == b"new-coregistration"


def test_publish_uncompressed_dwi_with_bids_sidecar_names(tmp_path):
    source = tmp_path / "sub-01_ses-01_run-2_dwi.nii"
    data = np.arange(16, dtype=np.int16).reshape(2, 2, 2, 2)
    nib.save(nib.Nifti1Image(data, np.eye(4)), source)
    bval = source.with_suffix(".bval")
    bvec = source.with_suffix(".bvec")
    bval.write_text("0 1000\n")
    bvec.write_text("0 1\n0 0\n0 0\n")
    output_dir = tmp_path / "derivatives"
    config = PipelineConfig(bids_dir=tmp_path, output_dir=output_dir)
    dwi = DWIFile(
        img=source, bval=bval, bvec=bvec,
        entities={"sub": "01", "ses": "01", "run": "2", "suffix": "dwi"},
    )

    DataIOManager(config, logging.getLogger(__name__)).save_final_outputs(
        {
            "subject": "01", "session": "01", "dwi_group": "run-2",
            "preprocessed_dwis": [dwi],
        },
        output_dir,
    )

    target = output_dir / "sub-01" / "ses-01" / "dwi" / "sub-01_ses-01_run-2_desc-preproc_dwi"
    np.testing.assert_array_equal(nib.load(target.with_suffix(".nii.gz")).dataobj, data)
    assert target.with_suffix(".bval").read_text() == bval.read_text()
    assert target.with_suffix(".bvec").read_text() == bvec.read_text()


def test_interrupted_derivative_copy_preserves_existing_file(tmp_path, monkeypatch):
    source = tmp_path / "source.nii.gz"
    source.write_bytes(b"new image")
    target = tmp_path / "target.nii.gz"
    target.write_bytes(b"previous complete image")

    def interrupted_copy(source, staged):
        staged.write_bytes(b"partial")
        raise OSError("interrupted copy")

    monkeypatch.setattr(utils.shutil, "copyfile", interrupted_copy)
    with pytest.raises(OSError, match="interrupted copy"):
        utils.publish_file(source, target)

    assert target.read_bytes() == b"previous complete image"
    assert sorted(tmp_path.iterdir()) == [source, target]


def test_gradient_sidecar_fallback_keeps_acquisition_identity(tmp_path):
    img = tmp_path / "sub-01_desc-preproc_dwi.nii.gz"
    img.touch()
    (tmp_path / "sub-01_run-1_desc-preproc_dwi.bvec").write_text("0 1\n0 0\n0 0\n")
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "derivatives")
    io = DataIOManager(config, logging.getLogger(__name__))

    assert io._find_sidecar_for_image(img, ".bvec") is None
