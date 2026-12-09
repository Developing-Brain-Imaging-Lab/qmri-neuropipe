import logging
from pathlib import Path
import shutil
from unittest.mock import Mock

import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.workflows.pipelines.dmri import DMRIPipeline
from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
)


def test_recover_intermediates_restores_all_saved_steps_except_deleted_step(tmp_path: Path):
    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "derivatives",
        config_data={"save_intermediates": True},
    )
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    work_dir = tmp_path / "work" / "sub-01" / "ses-01" / "dwi"
    output_dir = tmp_path / "derivatives" / "sub-01" / "ses-01" / "dwi"
    intermediate = output_dir / "intermediate"

    for step_name in ("denoising", "gibbs", "eddy", "bias"):
        step_dir = intermediate / step_name
        step_dir.mkdir(parents=True)
        (step_dir / f"{step_name}.nii.gz").write_bytes(b"valid-cache-placeholder")
    (intermediate / "resume-manifest.json").write_text("{}")
    # Simulate explicitly removing coregistration so it must run again.
    assert not (intermediate / "registration").exists()

    workflow.recover_intermediates(work_dir, output_dir)

    for step_name in ("denoising", "gibbs", "eddy", "bias"):
        assert (work_dir / step_name / f"{step_name}.nii.gz").exists()
    assert (work_dir / "resume-manifest.json").exists()
    assert not (work_dir / "registration").exists()


def test_recovery_does_not_overwrite_an_existing_work_cache(tmp_path: Path):
    config = PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "derivatives",
        config_data={"save_intermediates": True},
    )
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    work_dir = tmp_path / "work"
    output_dir = tmp_path / "out"
    (work_dir / "eddy").mkdir(parents=True)
    (work_dir / "eddy" / "marker.txt").write_text("work")
    (output_dir / "intermediate" / "eddy").mkdir(parents=True)
    (output_dir / "intermediate" / "eddy" / "marker.txt").write_text("saved")

    workflow.recover_intermediates(work_dir, output_dir)

    assert (work_dir / "eddy" / "marker.txt").read_text() == "work"


def test_group_recovery_only_restores_the_requested_run(tmp_path: Path):
    config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out")
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    intermediate = config.output_dir / "intermediate"
    for group in ("run-01", "run-02"):
        step = intermediate / f"group-{group}" / "eddy"
        step.mkdir(parents=True)
        (step / "marker.txt").write_text(group)

    work_dir = tmp_path / "work"
    workflow.recover_intermediates(work_dir, config.output_dir, group="run-02")
    assert (work_dir / "eddy" / "marker.txt").read_text() == "run-02"


def test_interrupted_restore_leaves_cache_available_for_retry(tmp_path, monkeypatch):
    config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out")
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    saved = config.output_dir / "intermediate" / "eddy"
    saved.mkdir(parents=True)
    (saved / "output.nii.gz").write_bytes(b"saved output")
    work_dir = tmp_path / "work"

    def interrupted_copy(source, target):
        target.mkdir()
        (target / "output.nii.gz").write_bytes(b"partial")
        raise OSError("interrupted copy")

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copytree", interrupted_copy)
        with pytest.raises(OSError, match="interrupted copy"):
            workflow.recover_intermediates(work_dir, config.output_dir)

    assert not (work_dir / "eddy").exists()
    workflow.recover_intermediates(work_dir, config.output_dir)
    assert (work_dir / "eddy" / "output.nii.gz").read_bytes() == b"saved output"


def test_published_dwi_without_gradients_falls_back_to_intermediates(tmp_path):
    pipeline = object.__new__(DMRIPipeline)
    pipeline.config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "out")
    pipeline.logger = logging.getLogger(__name__)
    pipeline.preprocessing = Mock(steps=[])
    published = tmp_path / "sub-01_desc-preproc_dwi.nii.gz"
    published.touch()
    pipeline._load_preprocessed_from_output = Mock(
        return_value={"preprocessed_dwis": [DWIFile(img=published, entities={"sub": "01"})]}
    )

    context = {"subject": "01"}
    work_dir = tmp_path / "work"
    pipeline._run_preprocessing(context, work_dir, pipeline.config.output_dir, None)

    pipeline.preprocessing.recover_intermediates.assert_called_once_with(
        work_dir, pipeline.config.output_dir, group=None
    )
    pipeline.preprocessing.run.assert_called_once_with(work_dir, context, reporter=None)


def test_published_gnl_tensor_from_other_run_is_ignored(tmp_path):
    pipeline = object.__new__(DMRIPipeline)
    (tmp_path / "sub-01_run-01_desc-gnl_tensor_dwi.nii.gz").touch()
    dwi = tmp_path / "sub-01_run-02_desc-preproc_dwi.nii.gz"

    assert pipeline._find_saved_gnl_tensor(dwi, {"sub": "01", "run": "02"}) is None
