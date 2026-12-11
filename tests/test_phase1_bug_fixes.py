"""Phase 1 behavior-changing fixes: P2 (ANTs stub) and P9 (--forceDccm)."""

import pytest


def test_ants_brain_extraction_fails_loudly(tmp_path):
    from qmri_neuropipe.interfaces import ants

    with pytest.raises(NotImplementedError, match="mask.method: ants"):
        ants.ants_brain_extraction(
            tmp_path / "in.nii.gz", tmp_path / "brain.nii.gz", mask_out=tmp_path / "mask.nii.gz",
        )


def test_ants_brain_extraction_still_reuses_existing_outputs(tmp_path):
    from qmri_neuropipe.interfaces import ants

    brain, mask = tmp_path / "brain.nii.gz", tmp_path / "mask.nii.gz"
    brain.touch()
    mask.touch()
    assert ants.ants_brain_extraction(tmp_path / "in.nii.gz", brain, mask_out=mask) == (brain, mask)


def test_force_dccm_is_rejected_before_running_dcm2bids(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import dcm2bids

    calls = []
    monkeypatch.setattr(dcm2bids, "run_cmd", lambda *a, **k: calls.append(a))
    with pytest.raises(ValueError, match="force_dccm"):
        dcm2bids.dcm2bids(
            tmp_path / "dicom", "01", tmp_path / "config.json", tmp_path / "bids", force_dccm=True,
        )
    assert calls == []


def test_dcm2bids_command_has_no_forceDccm_by_default(tmp_path, monkeypatch):
    from qmri_neuropipe.interfaces import dcm2bids

    calls = []
    monkeypatch.setattr(dcm2bids, "run_cmd", lambda cmd, **k: calls.append(cmd))
    dcm2bids.dcm2bids(tmp_path / "dicom", "01", tmp_path / "config.json", tmp_path / "bids")
    assert "--forceDccm" not in calls[0]


def test_workbench_qc_registers_with_dcc_in_scope():
    """register_qc used dcc.Graph without importing dcc (NameError at runtime)."""
    import ast
    import inspect

    from qmri_neuropipe.lib import workbench_qc

    tree = ast.parse(inspect.getsource(workbench_qc.register_qc))
    imported = {
        alias.name
        for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "dash"
        for alias in node.names
    }
    assert "dcc" in imported
