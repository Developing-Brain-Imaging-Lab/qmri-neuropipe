import pytest
import typer

from qmri_neuropipe.cli import (
    _apply_anat_selectors,
    _apply_dwi_selectors,
    _apply_relax_selectors,
    _parse_entity_selectors,
)
from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.workflows.pipelines.dmri import _select_dwi_inputs


class _Dwi:
    def __init__(self, **entities):
        self.entities = entities


def test_parse_keeps_labels_as_text_and_merges_repeats():
    selectors = _parse_entity_selectors(
        ["run=01", "acq=b1000,b2000", "run-=02", "run=01"], "--dwi-select"
    )
    assert selectors == {"run": ["01", "02"], "acq": ["b1000", "b2000"]}


def test_parse_returns_none_without_values():
    assert _parse_entity_selectors(None, "--dwi-select") is None
    assert _parse_entity_selectors([], "--dwi-select") is None


@pytest.mark.parametrize("bad", ["run", "run=", "=01", "r un=01"])
def test_parse_rejects_malformed_values(bad):
    with pytest.raises(typer.Exit):
        _parse_entity_selectors([bad], "--dwi-select")


def test_apply_overrides_given_entities_and_keeps_others():
    config = PipelineConfig(
        config_data={"dmri": {"inputs": {"select": {"run": "03", "acq": "b1000"}}}}
    )
    _apply_dwi_selectors(config, {"run": ["01"]})
    assert config.get("dmri.inputs.select") == {"run": ["01"], "acq": "b1000"}


def test_apply_handles_empty_yaml_blocks():
    config = PipelineConfig(config_data={"dmri": None})
    _apply_dwi_selectors(config, {"run": ["01"]})
    assert config.get("dmri.inputs.select") == {"run": ["01"]}


def test_relax_select_merges_into_relaxometry_inputs():
    config = PipelineConfig(config_data={"relaxometry": {"modeling": {}}})
    _apply_relax_selectors(config, {"run": ["02"]})
    assert config.get("relaxometry.inputs.select") == {"run": ["02"]}
    assert config.get("relaxometry.modeling") == {}


def test_anat_select_sets_scalar_t1w_entities():
    config = PipelineConfig(config_data={})
    _apply_anat_selectors(config, {"run": ["02"]})
    assert config.get("anat.input.t1w_match.entities") == {"run": "02"}


def test_anat_select_keeps_legacy_anat_input_block():
    config = PipelineConfig(config_data={"anat_input": {"t1w_path": None}})
    _apply_anat_selectors(config, {"run": ["02"]})
    assert config.get("anat_input.t1w_match.entities") == {"run": "02"}
    assert config.get("anat.input") is None


def test_anat_select_rejects_several_values():
    with pytest.raises(typer.Exit):
        _apply_anat_selectors(PipelineConfig(config_data={}), {"run": ["01", "02"]})


def test_cli_selection_matches_zero_padded_run_entity():
    config = PipelineConfig(config_data={})
    _apply_dwi_selectors(config, {"run": ["01"]})
    dwis = [_Dwi(sub="01", run="01"), _Dwi(sub="01", run="02")]
    selected = _select_dwi_inputs(dwis, config.get("dmri"))
    assert [dwi.entities["run"] for dwi in selected] == ["01"]
