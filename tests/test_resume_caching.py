"""Resume rules: a step reruns only when needed, and a rerun really recomputes."""

from __future__ import annotations

import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.caching import outputs_current


def _touch(path: Path, mtime_ns: int) -> Path:
    path.write_bytes(b"x" * 200)
    os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def test_outputs_current_requires_outputs_newer_than_every_source(tmp_path):
    src = _touch(tmp_path / "in.nii.gz", 1_000)
    out = _touch(tmp_path / "out.nii.gz", 2_000)
    assert outputs_current([out], [src, None])

    os.utime(src, ns=(3_000, 3_000))
    assert not outputs_current([out], [src])


def test_outputs_current_rejects_missing_outputs_or_sources(tmp_path):
    out = _touch(tmp_path / "out.nii.gz", 2_000)
    assert not outputs_current([out, tmp_path / "missing.nii.gz"], [])
    assert not outputs_current([out], [tmp_path / "gone.nii.gz"])
    assert not outputs_current([], [])


def _write_4d(path: Path, value: float) -> Path:
    rng = np.random.default_rng(0)
    data = (value + rng.random((12, 12, 12, 8))).astype(np.float32)
    nib.Nifti1Image(data, np.eye(4)).to_filename(path)
    return path


@pytest.mark.parametrize("name", ["mppca", "nlmeans", "gibbs_unring"])
def test_dipy_interfaces_recompute_when_forced(tmp_path, name):
    """A step that decided to rerun must not get the stale output back."""
    from qmri_neuropipe.interfaces.dipy import preprocessing

    in_file = _write_4d(tmp_path / "in.nii.gz", 1.0)
    out_file = _write_4d(tmp_path / "out.nii.gz", 99.0)  # stale result
    func = getattr(preprocessing, name)

    # Not forced: the existing output is returned untouched.
    func(in_file=in_file, out_file=out_file)
    assert float(nib.load(out_file).get_fdata().min()) >= 99.0

    # Forced: the output is recomputed from the input.
    func(in_file=in_file, out_file=out_file, force=True)
    assert float(nib.load(out_file).get_fdata().max()) < 99.0


def test_denoise_reuse_hands_on_the_mask_a_fresh_run_used(tmp_path):
    """A resumed run must give eddy the same mask as an uninterrupted run."""
    from qmri_neuropipe.core.utils import get_nifti_stem
    from qmri_neuropipe.lib.common.denoise import DenoisingStep

    step = DenoisingStep.__new__(DenoisingStep)
    step.mask_dilation = 2
    in_file = tmp_path / "sub-01_desc-reor_dwi.nii.gz"
    stem = get_nifti_stem(in_file)
    mask = _touch(tmp_path / f"temp_denoise_mask_dilated_{stem}.nii.gz", 1_000)
    output = _touch(tmp_path / "sub-01_desc-reordenoised_dwi.nii.gz", 2_000)

    assert step._cached_temp_mask(in_file, tmp_path, output) == mask

    # A mask written after the output was not the one that produced it.
    os.utime(mask, ns=(3_000, 3_000))
    assert step._cached_temp_mask(in_file, tmp_path, output) is None
