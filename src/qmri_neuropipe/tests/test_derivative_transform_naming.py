import json
import os

import pytest

from qmri_neuropipe.core.types import ImageFile
from qmri_neuropipe.lib.common import registration


@pytest.mark.parametrize("legacy_cache", [False, True])
def test_fsl_normalization_transform_naming(tmp_path, monkeypatch, legacy_cache):
    moving = tmp_path / "sub-01_T1w.nii.gz"
    target = tmp_path / "template.nii.gz"
    moving.touch()
    target.touch()
    image = ImageFile(entities={"sub": "01", "suffix": "T1w"}, img=moving)
    step = registration.NonlinearRegistrationStep(
        {}, template=target, method="fsl", space_entity="InfantTemplate"
    )
    output_dir = step.get_step_output_dir(tmp_path)
    normalized = output_dir / "sub-01_space-InfantTemplate_desc-norm_T1w.nii.gz"
    legacy = output_dir / "sub-01_space-InfantTemplate_desc-norm_transform.mat"
    calls = []
    if legacy_cache:
        normalized.touch()
        legacy.touch()

    def flirt(*, out_file, omat, **kwargs):
        calls.append(omat)
        out_file.touch()
        omat.touch()

    monkeypatch.setattr(registration.fsl, "flirt", flirt)
    result = step.run({"current_image": image}, tmp_path)
    assert result["current_image"].img == normalized
    if legacy_cache:
        assert not calls
        assert result["template_transform"] == legacy
    else:
        expected = output_dir / "sub-01_from-orig_to-InfantTemplate_mode-image_desc-norm_xfm.mat"
        assert calls == [expected]
        assert result["template_transform"] == expected
        metadata = json.loads(expected.with_suffix(".json").read_text())
        assert metadata["From"] == "orig"
        assert metadata["To"] == "InfantTemplate"

    newer = normalized.stat().st_mtime_ns + 1
    os.utime(target, ns=(newer, newer))
    refreshed = step.run({"current_image": image}, tmp_path)
    assert refreshed["template_transform"].name.endswith("_xfm.mat")
    assert len(calls) == (1 if legacy_cache else 2)


def test_ants_normalization_publishes_named_composite_and_reuses_it(tmp_path, monkeypatch):
    moving = tmp_path / "sub-01_T1w.nii.gz"
    template = tmp_path / "template.nii.gz"
    moving.touch()
    template.touch()
    image = ImageFile(entities={"sub": "01", "suffix": "T1w"}, img=moving)
    step = registration.NonlinearRegistrationStep(
        {}, template=template, method="ants", space_entity="InfantTemplate"
    )
    warped = tmp_path / "warped.nii.gz"
    warped.write_bytes(b"normalized image")
    affine = tmp_path / "affine.mat"
    affine.touch()
    calls = []

    def register(**kwargs):
        calls.append(kwargs)
        return warped, [affine]

    def compose(reference, transforms, output, **kwargs):
        assert reference == template
        assert transforms == [affine]
        assert kwargs["collapse"] == "composite"
        output.write_bytes(b"composite transform")

    monkeypatch.setattr(registration.ants, "registration", register)
    monkeypatch.setattr(registration.ants, "collapse_transforms", compose)
    first = step.run({"current_image": image}, tmp_path)
    second = step.run({"current_image": image}, tmp_path)

    transform = first["template_transform"]
    assert transform.name == "sub-01_from-orig_to-InfantTemplate_mode-image_desc-norm_xfm.h5"
    assert transform.with_suffix(".json").is_file()
    assert second["template_transform"] == transform
    assert len(calls) == 1
