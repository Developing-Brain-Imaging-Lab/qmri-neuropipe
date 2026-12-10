"""Paths reach external tools as single arguments (roadmap P5).

``run_cmd`` splits its command string with ``shlex.split``. Every wrapper
must therefore quote interpolated paths; ``quote_arg`` leaves ordinary paths
unchanged, so command strings for normal data are byte-identical to before.
"""

import shlex
from pathlib import Path

import pytest

from qmri_neuropipe.core.run import quote_arg

SPACED = "My Study/sub 01"


def _capture(monkeypatch, module):
    commands = []
    monkeypatch.setattr(module, "run_cmd", lambda cmd, **kwargs: commands.append(cmd))
    return commands


def _spaced(tmp_path, name):
    path = tmp_path / SPACED / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _tokens(command):
    return shlex.split(command)


def test_quote_arg_leaves_ordinary_paths_unchanged():
    path = "/study/derivatives/sub-01/ses-02/dwi/sub-01_ses-02_desc-coreg_dwi.nii.gz"
    assert quote_arg(path) == path
    assert quote_arg(Path(path)) == path
    assert quote_arg("%p_%s") == "%p_%s"


def test_quote_arg_keeps_a_spaced_path_one_argument():
    assert _tokens(f"tool {quote_arg('/a b/c d.nii.gz')} -x") == ["tool", "/a b/c d.nii.gz", "-x"]


def test_ordinary_bet_command_is_unchanged(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import fsl

    commands = _capture(monkeypatch, fsl)
    fsl.bet(tmp_path / "in.nii.gz", tmp_path / "out.nii.gz", frac=0.3)
    assert commands == [f"bet {tmp_path / 'in.nii.gz'} {tmp_path / 'out.nii.gz'} -f 0.3 -R -m"]


@pytest.mark.parametrize("case", ["bet", "merge", "convert_xfm", "reorient", "fast", "split"])
def test_fsl_wrappers_keep_spaced_paths_whole(case, tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import fsl

    commands = _capture(monkeypatch, fsl)
    src, out = _spaced(tmp_path, "in.nii.gz"), _spaced(tmp_path, "out.nii.gz")
    if case == "bet":
        fsl.bet(src, out)
    elif case == "merge":
        fsl.merge([src, _spaced(tmp_path, "in2.nii.gz")], out)
    elif case == "convert_xfm":
        fsl.convert_xfm(_spaced(tmp_path, "a.mat"), _spaced(tmp_path, "b.mat"),
                        concat_mat=_spaced(tmp_path, "c.mat"))
    elif case == "reorient":
        fsl.reorient2std(src, out)
    elif case == "fast":
        fsl.fast(src, _spaced(tmp_path, "fast"))
    elif case == "split":
        monkeypatch.setattr(fsl.Path, "glob", lambda self, pattern: iter(()))
        try:
            fsl.split(src, out)
        except Exception:
            pass
    tokens = _tokens(commands[0])
    assert str(src) in tokens or str(_spaced(tmp_path, "a.mat")) in tokens
    assert not any(token.startswith("Study/") for token in tokens)


def test_flirt_extra_opts_quote_path_values(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import fsl

    commands = []
    out = _spaced(tmp_path, "o.nii.gz")

    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        out.touch()

    monkeypatch.setattr(fsl, "run_cmd", fake_run)
    mat = _spaced(tmp_path, "x.mat")
    fsl.flirt(_spaced(tmp_path, "m.nii.gz"), _spaced(tmp_path, "r.nii.gz"), _spaced(tmp_path, "o.nii.gz"),
              extra_opts={"applyxfm": True, "init": mat}, force=True)
    tokens = _tokens(commands[0])
    assert tokens[tokens.index("-init") + 1] == str(mat)


def test_freesurfer_wrappers_keep_spaced_paths_whole(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import freesurfer

    commands = _capture(monkeypatch, freesurfer)
    moving, reg, fslmat = (_spaced(tmp_path, n) for n in ("b0.nii.gz", "reg.lta", "reg.mat"))
    freesurfer.bbregister(moving, "sub-01", reg, contrast_type="dti", fsl_mat_out=fslmat)
    freesurfer.mri_convert(_spaced(tmp_path, "orig.mgz"), _spaced(tmp_path, "orig.nii.gz"))
    bbr = _tokens(commands[0])
    assert bbr[bbr.index("--mov") + 1] == str(moving)
    assert bbr[bbr.index("--fslmat") + 1] == str(fslmat)
    assert _tokens(commands[1])[1:] == [str(_spaced(tmp_path, "orig.mgz")), str(_spaced(tmp_path, "orig.nii.gz"))]


def test_c3d_and_dcm2niix_keep_spaced_paths_whole(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import c3d, dcm2niix

    c3d_commands = _capture(monkeypatch, c3d)
    c3d.fsl2ants(_spaced(tmp_path, "r.nii.gz"), _spaced(tmp_path, "s.nii.gz"),
                 _spaced(tmp_path, "t.mat"), _spaced(tmp_path, "o.txt"))
    assert _tokens(c3d_commands[0])[-1] == str(_spaced(tmp_path, "o.txt"))

    dcm_commands = _capture(monkeypatch, dcm2niix)
    dicoms = _spaced(tmp_path, "dicom")
    dcm2niix.dcm2niix(dicoms, _spaced(tmp_path, "nifti"), filename="%p_%s")
    tokens = _tokens(dcm_commands[0])
    assert tokens[-1] == str(dicoms)
    assert tokens[tokens.index("-f") + 1] == "%p_%s"


def test_tortoise_and_tractseg_keep_spaced_paths_whole(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import tortoise, tractseg

    tortoise_commands = _capture(monkeypatch, tortoise)
    up, down, structural = (_spaced(tmp_path, n) for n in ("up.nii", "down.nii", "t2.nii"))
    tortoise.drbuddi(up, down, _spaced(tmp_path, "drbuddi"), structural)
    tokens = _tokens(tortoise_commands[0])
    assert tokens[tokens.index("--up_data") + 1] == str(up)

    tractseg_commands = _capture(monkeypatch, tractseg)
    peaks = _spaced(tmp_path, "peaks.nii.gz")
    tractseg.run_tractseg(input_file=peaks, output_dir=_spaced(tmp_path, "ts"), gpu=False)
    tokens = _tokens(tractseg_commands[0])
    assert tokens[tokens.index("-i") + 1] == str(peaks)


def test_ants_commands_run_without_a_shell(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import ants

    calls = []

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(args, **kwargs):
        calls.append((args, kwargs))
        return Result()

    monkeypatch.setattr(ants.subprocess, "run", fake_run)
    ref, out = _spaced(tmp_path, "ref.nii.gz"), _spaced(tmp_path, "field.nii.gz")
    affine, warp = _spaced(tmp_path, "0GenericAffine.mat"), _spaced(tmp_path, "1Warp.nii.gz")
    ants.collapse_transforms(ref, [warp, affine], out, invert_transforms=[False, True])

    args, kwargs = calls[0]
    assert "shell" not in kwargs
    assert args[:2] == ["antsApplyTransforms", "-d"]
    assert args[args.index("-r") + 1] == str(ref)
    assert args[args.index("-o") + 1] == f"DisplacementField[{out}]"
    assert args[-4:] == ["-t", str(warp), "-t", f"[{affine},1]"]
