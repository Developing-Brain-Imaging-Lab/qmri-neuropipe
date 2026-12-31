"""Removing volumes from a merged series keeps index and source ranges in step."""

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.base import BaseProcessingStep
from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.io.bids import parse_bids_filename
from qmri_neuropipe.lib.dmri import merge as merge_module
from qmri_neuropipe.lib.dmri.merge import MergeStep
from qmri_neuropipe.lib.dmri.outliers import OutlierRemovalStep
from qmri_neuropipe.utils.execution_engine import ExecutionEngine


class _Record(BaseProcessingStep):
    """Stands in for Eddy: records what the next per-image step receives."""

    def run(self, context, output_dir, **_):
        self.seen = {
            "bvals": np.loadtxt(context["current_image"].bval).tolist(),
            "index": Path(context["index"]).read_text().split(),
            "index_file": Path(context["index"]),
            "sources": [(s["start"], s["stop"], s["n_vols"], s["phase_encoding_direction"])
                        for s in context["merge_source_info"]],
        }
        return context


def _dwi(directory, name, bvals, pe):
    img = directory / f"{name}_dwi.nii.gz"
    base = str(img).replace(".nii.gz", "")
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4, len(bvals)), np.float32), np.eye(4)), img)
    Path(f"{base}.bval").write_text(" ".join(map(str, bvals)))
    np.savetxt(f"{base}.bvec", np.zeros((3, len(bvals))), fmt="%g")
    Path(f"{base}.json").write_text(json.dumps({"PhaseEncodingDirection": pe, "TotalReadoutTime": 0.05}))
    return DWIFile(parse_bids_filename(img), img, Path(f"{base}.json"), Path(f"{base}.bval"), Path(f"{base}.bvec"))


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setattr(merge_module.fsl, "merge", lambda in_files, out_file, **_: nib.save(
        nib.concat_images([nib.load(f) for f in in_files], axis=3), out_file))
    files = [
        _dwi(tmp_path, "sub-01_dir-AP", [0, 1000, 2000], "j-"),
        _dwi(tmp_path, "sub-01_dir-PA", [5, 6], "j"),
    ]
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "out", config_data={"stop_on_error": True})
    logger = logging.getLogger(__name__)
    work = tmp_path / "work"
    work.mkdir()

    def _run(indices):
        record = _Record(config, logger)
        context = ExecutionEngine(config, logger).execute_steps([
            MergeStep(config, logger),
            OutlierRemovalStep(config, logger, None, method="manual", manual_indices=indices),
            record,
        ], {"dwi_files": list(files), "topup_groups": []}, work)
        return record.seen, context

    return _run


def test_index_and_source_ranges_follow_the_removed_volumes(run):
    seen, context = run([1, 3])
    assert seen["bvals"] == [0, 2000, 6]
    assert seen["index"] == ["1", "1", "2"]
    assert seen["sources"] == [(0, 2, 2, "j-"), (2, 3, 1, "j")]
    assert context["index"] == context["merged_index"] == seen["index_file"]
    assert "volume_bookkeeping" not in context


def test_reused_output_gets_the_same_index_without_rewriting_it(run):
    first, _ = run([1, 3])
    written = first["index_file"].stat().st_mtime_ns
    again, _ = run([1, 3])
    assert again == first
    assert again["index_file"].stat().st_mtime_ns == written


def test_output_from_before_this_record_existed_is_redone(run):
    first, _ = run([1, 3])
    for path in first["index_file"].parent.glob("*_keptvolumes.json"):
        path.unlink()
    assert run([1, 3])[0] == first


def test_a_fully_removed_source_is_dropped(run):
    seen, _ = run([3, 4])
    assert seen["index"] == ["1", "1", "1"]
    assert seen["sources"] == [(0, 3, 3, "j-")]


def test_no_outliers_leaves_the_merge_records_alone(run):
    seen, _ = run([])
    assert seen["index"] == ["1", "1", "1", "2", "2"]
    assert seen["index_file"].name == "index.txt"
