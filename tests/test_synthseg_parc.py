"""mri_synthseg passes --parc only when asked."""

import pytest


@pytest.mark.parametrize("parc", [False, True])
def test_mri_synthseg_parc_flag(tmp_path, monkeypatch, parc):
    from qmri_neuropipe.interfaces import freesurfer

    commands = []
    monkeypatch.setattr(freesurfer, "run_cmd", lambda cmd, **_: commands.append(cmd))
    freesurfer.mri_synthseg(tmp_path / "t1.nii.gz", tmp_path / "seg.nii.gz", parc=parc)
    assert ("--parc" in commands[0].split()) is parc
    assert "--robust" in commands[0] and "--cpu" in commands[0]
