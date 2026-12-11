"""The YAML Builder's option reference comes from docs/options_reference.md and stays in step with it."""

import json
import re
from pathlib import Path

import pytest
import yaml

from qmri_neuropipe.lib import workbench_options as options
from qmri_neuropipe.lib.workbench_config import CONTROLS, STEP_SETTINGS

DOCS = Path(__file__).resolve().parents[1] / "docs" / "options_reference.md"


def test_packaged_reference_matches_the_documentation():
    parsed = [option.__dict__ for option in options.parse_reference(DOCS.read_text(encoding="utf-8"))]
    packaged = json.loads(options.REFERENCE_FILE.read_text(encoding="utf-8"))
    assert parsed == packaged, "Run: python -m qmri_neuropipe.lib.workbench_options docs/options_reference.md"


def test_every_builder_control_and_step_is_documented():
    undocumented = [control.path for control in CONTROLS
                    if control.kind != "plan" and ".parameters." not in control.path and not options._known(control.path)]
    assert undocumented == []
    assert [step for step in STEP_SETTINGS if not options.step_options(step)] == []


def test_unknown_keys_flags_settings_the_pipeline_does_not_read():
    document = yaml.safe_load("""
n_cpus: 24
use_gpu: true
gpu_ids: 4
dmri:
  preprocessing:
    reorient: {enabled: true, orientation: RAS}
    outliers: {enabled: true, method: infqc, model_path: /models, threshold: 0.5, remove: true}
    distcorr:
      method: synb0
      synb0: {device: gpu, registration: supersynth, supersynth_mode: invivo}
      skull_strip: {enabled: true, method: synthstrip, strip_moving: true}
    eddy:
      enabled: true
      use_gpu: true
      mask_dilation: 4
      options: {repol: true, cnr_maps: true, mporder: 4, some_new_eddy_flag: 1}
    tortoise_v4:
      denoising: for_final
      epi: DRBUDDI
      synb0: {enabled: true, registration_backend: synthmorph}
      synthetic_reverse_pe: {enabled: true, series_mode: full_dwi, topup_config: b02b0.cnf}
    coregistration:
      reference_image: supersynth
      options: {transform_type: Rigid, application_mode: resample}
      skull_strip: {enabled: true, strip_fixed: true, use_gpu: false}
    brain_masking: {enabled: true, mask_input: average, apply_mask: false}
    denoising: {enabled: true, method: mppca, mask_dilaton: 8}
  modeling:
    dti: {enabled: true, fit_method: NLLS, metrics: [fa, md]}
    noddi: {enabled: true, solver: jax, device: gpu, heartbeat_interval: 30, solver_kwargs: {batch_size: 4000}}
    tractography:
      mrtrix:
        cutoff: 0.06
        act: {enabled: true, anatomical_source: T1w, seed_gmwmi: true}
        filtering: {method: sift2}
        tdi: {enabled: true, normalize: true, options: {precise: true}}
      tractseg: {enabled: true, options: {preprocess: true, bundles: [CST_left]}}
      tract_specific: {enabled: true, profiles: {enabled: true, nodes: 100}}
anat:
  input:
    t1w_search_pattern: "/derivatives/sub-{subject}/*_T1w.nii.gz"
    t1w_match: {entities: {acq: MPnRAGE}}
""")
    # eddy.use_gpu is not read (Eddy follows the global use_gpu); mask_dilaton is a typo.
    assert options.unknown_keys(document) == [
        "dmri.preprocessing.eddy.use_gpu", "dmri.preprocessing.denoising.mask_dilaton",
    ]


@pytest.mark.parametrize("step", sorted(STEP_SETTINGS))
def test_step_templates_become_valid_yaml_when_uncommented(step):
    template = options.step_template(step)
    lines = [line for line in template.splitlines() if not line.startswith("# All ") and
             not line.startswith(("# replace", "# then"))]
    body = "\n".join(re.sub(r"^# ?", "", line).split("   # ")[0] for line in lines)
    data = yaml.safe_load(body) or {}
    assert isinstance(data, dict) and data


def test_reference_lists_eddy_and_tortoise_options():
    eddy = dict(options.step_options("dmri.preprocessing.eddy"))
    assert {"options.repol", "options.mporder", "options.slspec", "optimize_memory"} <= set(eddy)
    tortoise = dict(options.step_options("dmri.preprocessing.tortoise_v4"))
    assert tortoise["denoising"].default == "`off`"
    assert {"epi", "drift", "correction_mode", "synthetic_reverse_pe.series_mode"} <= set(tortoise)
