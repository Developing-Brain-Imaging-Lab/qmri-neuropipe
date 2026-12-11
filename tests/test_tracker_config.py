"""The live tracker object and the YAML ``tracker:`` section are kept apart."""

import logging
from pathlib import Path

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.lib.common.tracking import TrackingStep


def _config(tmp_path, **tracker_cfg):
    return PipelineConfig(
        bids_dir=tmp_path / "bids",
        output_dir=tmp_path / "out",
        config_data={"tracker": {"enabled": True, **tracker_cfg}},
    )


def test_setting_live_tracker_keeps_yaml_section(tmp_path):
    config = _config(tmp_path, file=str(tmp_path / "t.xlsx"))
    config.tracker = object()
    assert config.get("tracker.enabled") is True
    assert config.get("tracker.file") == str(tmp_path / "t.xlsx")


def test_tracker_is_none_until_set(tmp_path):
    assert _config(tmp_path).tracker is None


def test_to_dict_keeps_section_and_drops_live_tracker(tmp_path):
    config = _config(tmp_path)
    config.tracker = object()
    serialized = config.to_dict()
    assert serialized["tracker"] == {"enabled": True}
    restored = PipelineConfig.from_dict(serialized)
    assert restored.get("tracker.enabled") is True
    assert restored.tracker is None


def test_replacing_config_data_keeps_live_tracker(tmp_path):
    config = _config(tmp_path)
    live = object()
    config.tracker = live
    config.config_data = {"tracker": {"enabled": False}}
    assert config.tracker is live
    assert config.get("tracker.enabled") is False


class _RecordingTracker:
    def __init__(self, path: Path):
        self.excel_path = path
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append(name)


def test_tracking_step_runs_after_live_tracker_is_set(tmp_path):
    config = _config(tmp_path, file=str(tmp_path / "t.xlsx"))
    tracker = _RecordingTracker(tmp_path / "t.xlsx")
    config.tracker = tracker  # what the pipeline does at start-up
    out = tmp_path / "out" / "sub-01" / "dwi"
    out.mkdir(parents=True)
    TrackingStep(config, logging.getLogger(__name__)).run({"subject": "01"}, out)
    assert "update_metadata" in tracker.calls
    assert "add_metrics" in tracker.calls
    assert "save" in tracker.calls
