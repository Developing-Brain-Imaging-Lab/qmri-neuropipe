"""mask.method: ants runs ANTsPyNet brain_extraction (model mocked here)."""

import sys
import types

import nibabel as nib
import numpy as np
import pytest

ants = pytest.importorskip("ants")


def _write_head(path):
    data = np.zeros((24, 24, 24), dtype=np.float32)
    data[6:18, 6:18, 6:18] = 100.0  # "brain"
    data[1, 1, 1] = 50.0            # stray bright voxel outside the brain
    nib.save(nib.Nifti1Image(data, np.eye(4)), str(path))
    return data


def _fake_antspynet(monkeypatch, calls):
    def brain_extraction(image, modality, verbose=False):
        calls.append(modality)
        arr = image.numpy()
        prob = (arr > 0).astype(np.float32)
        prob[11, 11, 11] = 0.0  # a hole the step should fill
        return ants.from_numpy(prob, origin=image.origin, spacing=image.spacing, direction=image.direction)

    monkeypatch.setitem(sys.modules, "antspynet", types.SimpleNamespace(brain_extraction=brain_extraction))


def test_ants_brain_extraction_writes_clean_mask_and_brain(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import ants as ants_if

    calls = []
    _fake_antspynet(monkeypatch, calls)
    src = tmp_path / "t1.nii.gz"
    data = _write_head(src)
    brain, mask = tmp_path / "brain.nii.gz", tmp_path / "mask.nii.gz"

    assert ants_if.ants_brain_extraction(src, brain, mask_out=mask, modality="T2") == (brain, mask)
    assert calls == ["t2"]
    m = nib.load(str(mask)).get_fdata()
    expected = np.zeros_like(data)
    expected[6:18, 6:18, 6:18] = 1
    np.testing.assert_array_equal(m, expected)  # stray voxel dropped, hole filled
    np.testing.assert_allclose(nib.load(str(brain)).get_fdata(), data * expected)


def test_ants_brain_extraction_rejects_unknown_modality(tmp_path):
    from qmri_neuropipe.interfaces import ants as ants_if

    with pytest.raises(ValueError, match="modality"):
        ants_if.ants_brain_extraction(tmp_path / "in.nii.gz", tmp_path / "b.nii.gz", modality="dwi")


def test_ants_brain_extraction_explains_missing_antspynet(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import ants as ants_if

    monkeypatch.setitem(sys.modules, "antspynet", None)
    src = tmp_path / "t1.nii.gz"
    _write_head(src)
    with pytest.raises(ImportError, match="antspynet extra"):
        ants_if.ants_brain_extraction(src, tmp_path / "b.nii.gz")


@pytest.mark.parametrize(("override", "expected"), [(None, "t1"), ("flair", "flair")])
def test_masking_step_passes_ants_modality(tmp_path, monkeypatch, override, expected):
    from qmri_neuropipe.lib.common import mask as mask_mod

    seen = {}

    def fake_extract(in_file, out_file, nthreads=1, mask_out=None, modality="t1"):
        seen["modality"] = modality
        img = nib.load(str(in_file))
        nib.save(nib.Nifti1Image((img.get_fdata() > 0).astype(np.uint8), img.affine), str(mask_out))
        nib.save(img, str(out_file))
        return out_file, mask_out

    monkeypatch.setattr(mask_mod.ants, "ants_brain_extraction", fake_extract)
    src = tmp_path / "sub-01_T1w.nii.gz"
    _write_head(src)
    step = mask_mod.BrainMaskingStep({"n_cpus": 1}, method="ants", ants_modality=override)
    step.run(src, output_dir=tmp_path / "out")
    assert seen["modality"] == expected
