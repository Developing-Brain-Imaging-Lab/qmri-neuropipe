import csv
import logging

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core import PipelineConfig, ValidationError
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.lib.dmri import infqc
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import PreprocessingWorkflow


@pytest.mark.parametrize("remove", [False, True])
def test_infqc_runs_before_merge_and_keeps_gradients_aligned(tmp_path, monkeypatch, remove):
    model = tmp_path / "fold1"
    model.mkdir()
    (model / "saved_model.pb").touch()
    config = PipelineConfig(
        bids_dir=tmp_path,
        output_dir=tmp_path / "derivatives",
        config_data={"dmri": {"preprocessing": {"outliers": {
            "enabled": True, "method": "infqc", "model_path": str(model), "remove": remove,
        }}}},
    )
    image = tmp_path / "sub-01_run-01_dwi.nii.gz"
    data = np.arange(24, dtype=np.float32).reshape(2, 2, 2, 3)
    nib.save(nib.Nifti1Image(data, np.eye(4)), image)
    bval, bvec = tmp_path / "dwi.bval", tmp_path / "dwi.bvec"
    bval.write_text("0 1000 2000\n")
    bvec.write_text("0 1 0\n0 0 1\n0 0 0\n")
    dwi = DWIFile({"sub": "01", "run": "01", "suffix": "dwi"}, image, bval=bval, bvec=bvec)
    context = {"subject": "01", "dwi_files": [dwi, dwi], "current_image": dwi}
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    workflow.build_pipeline(context)
    step, merge = workflow.steps[:2]
    assert isinstance(step, infqc.InfQCStep)
    assert type(merge).__name__ == "MergeStep"
    monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.5, 0.9, 0.1]))

    result = step.run(context, tmp_path / "work")
    report, = config.output_dir.rglob("*_infqc.tsv")
    with report.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert [row["flagged"] for row in rows] == ["0", "1", "0"]
    cleaned = result["current_image"]

    def unexpected_inference(*args):
        pytest.fail("infQC reran despite complete cached outputs")

    monkeypatch.setattr(infqc, "score_volumes", unexpected_inference)
    context["current_image"] = dwi
    assert step.run(context, tmp_path / "work")["current_image"].img == cleaned.img

    if remove:
        np.testing.assert_array_equal(nib.load(cleaned.img).get_fdata(), data[..., [0, 2]])
        np.testing.assert_array_equal(np.loadtxt(cleaned.bval), [0, 2000])
        np.testing.assert_array_equal(np.loadtxt(cleaned.bvec), [[0, 0], [0, 1], [0, 0]])
        context["current_image"] = dwi
        cleaned.bvec.unlink()
        monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.9, 0.1, 0.1]))
        with pytest.raises(ValidationError, match="no b=0"):
            step.run(context, tmp_path / "work")
    else:
        assert cleaned is dwi
        step.threshold = 0.95
        monkeypatch.setattr(infqc, "score_volumes", lambda *_: np.array([0.5, 0.9, 0.1]))
        step.run(context, tmp_path / "work")
        with report.open() as stream:
            assert all(row["flagged"] == "0" for row in csv.DictReader(stream, delimiter="\t"))


def test_infqc_prepares_native_axes_with_centered_padding():
    volume = np.arange(8).reshape(2, 2, 2)
    prepared = infqc.prepare_volume(volume)
    assert prepared.shape == (128, 128, 70, 1)
    np.testing.assert_allclose(prepared[63:65, 63:65, 34:36, 0], volume / 7)
    assert np.count_nonzero(prepared) == 7
