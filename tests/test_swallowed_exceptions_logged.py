"""Phase 1 (P3): failures that used to vanish now leave a log line.

Control flow is unchanged: each path still falls back exactly as before.
"""

import logging
from types import SimpleNamespace

import numpy as np


def test_unreadable_relaxometry_sidecar_is_logged_and_treated_as_empty(tmp_path, caplog):
    from qmri_neuropipe.io.relax.bids import bids_find_relax

    anat = tmp_path / "anat"
    anat.mkdir()
    (anat / "sub-01_acq-spgr_VFA.nii.gz").write_bytes(b"")
    (anat / "sub-01_acq-spgr_VFA.json").write_text("{not json", encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="qmri_neuropipe.io.relax.bids"):
        [found] = bids_find_relax(tmp_path)

    assert found.json == {}
    assert "Could not read sidecar" in caplog.text


def test_dipy_chunk_fallback_is_logged_and_still_fits_voxelwise(caplog):
    from qmri_neuropipe.interfaces.dipy import _fit_model_params_with_voxel_fallback

    class Model:
        def fit(self, data):
            if data.shape[0] > 1:
                raise ValueError("block fit failed")
            return SimpleNamespace(model_params=data[:, :2])

    chunk = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    with caplog.at_level(logging.DEBUG, logger="qmri_neuropipe.interfaces.dipy"):
        params = _fit_model_params_with_voxel_fallback(Model(), chunk, 7, "TEST")

    np.testing.assert_allclose(params, [[1.0, 2.0], [4.0, 5.0]])
    assert "chunk 7 failed as a block" in caplog.text


def test_step_alias_failure_is_logged_not_raised(caplog):
    from qmri_neuropipe.core import step_control

    class Step:
        @staticmethod
        def normalize_tracker_module(_name):
            raise KeyError("no alias")

    with caplog.at_level(logging.DEBUG, logger="qmri_neuropipe.core.step_control"):
        names = step_control._candidate_names(Step())

    assert names
    assert "normalize_tracker_module" in caplog.text
