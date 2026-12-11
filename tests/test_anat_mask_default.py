"""Anatomical brain masking defaults to SynthStrip when no method is set."""

import logging
from pathlib import Path

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.lib.common.mask import BrainMaskingStep
from qmri_neuropipe.workflows.pipelines.anat import AnatPreprocessingWorkflow


def _mask_methods(brain_masking: dict) -> list:
    config = PipelineConfig(
        bids_dir=Path("/tmp/bids"),
        output_dir=Path("/tmp/derivatives"),
        config_data={"anat": {"preprocessing": {"brain_masking": brain_masking}}},
    )
    workflow = AnatPreprocessingWorkflow(config, logging.getLogger(__name__), None)
    return [step.method for step in workflow.steps if isinstance(step, BrainMaskingStep)]


def test_default_method_is_synthstrip():
    assert _mask_methods({"enabled": True}) == ["synthstrip"]


def test_explicit_method_is_kept():
    assert _mask_methods({"enabled": True, "method": "fsl"}) == ["fsl"]
