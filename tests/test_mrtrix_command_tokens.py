"""MRtrix commands are built as argument lists: each option and value is its own token."""

from __future__ import annotations

import shlex

from qmri_neuropipe.interfaces import mrtrix


def test_mrtransform_passes_reorient_fod_as_two_arguments(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(mrtrix, "run_cmd", lambda cmd, **kwargs: seen.setdefault("cmd", cmd))

    mrtrix.mrtransform(
        in_file=tmp_path / "in.mif",
        out_file=tmp_path / "out.mif",
        linear_transform=tmp_path / "xfm.txt",
        force=True,
    )

    tokens = shlex.split(seen["cmd"])
    i = tokens.index("-reorient_fod")
    assert tokens[i + 1] == "no"
    assert not any(" " in token and token.startswith("-") for token in tokens)
