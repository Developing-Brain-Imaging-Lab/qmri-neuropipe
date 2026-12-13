"""Synb0 sidecars are TOPUP inputs; rewriting identical content must not bump mtime."""

import os

from qmri_neuropipe.lib.dmri.synb0 import _write_text_if_changed


def test_identical_content_keeps_mtime(tmp_path):
    path = tmp_path / "b0.bval"
    _write_text_if_changed(path, "0\n")
    os.utime(path, ns=(1_000_000_000, 1_000_000_000))

    _write_text_if_changed(path, "0\n")

    assert path.stat().st_mtime_ns == 1_000_000_000


def test_changed_content_is_written(tmp_path):
    path = tmp_path / "syn.json"
    _write_text_if_changed(path, "{}\n")
    _write_text_if_changed(path, '{"TotalReadoutTime": 0.0}\n')

    assert path.read_text() == '{"TotalReadoutTime": 0.0}\n'
