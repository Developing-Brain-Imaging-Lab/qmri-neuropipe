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


def _shown(values):
    """Python mirror of the Builder's client-side visibility rules, for testing the rules."""
    from qmri_neuropipe.lib.workbench_config import visibility_rules

    paths = [control.path for control in CONTROLS]
    current = [values.get(path) for path in paths]
    plan = values.get("pipelines") or []
    rules, shown = visibility_rules(), []
    for rule in rules:
        visible = not rule["pipelines"] or not plan or any(item in plan for item in rule["pipelines"])
        for clause in rule["when"]:
            def ok(dep, accepted):
                value = current[dep]
                if rules[dep]["check"]:
                    checked = "enabled" in (value or [])
                    return any((not checked) if item in ([], ()) else checked for item in accepted)
                return any((value in (None, "")) if item is None else item == value for item in accepted)
            visible = visible and any(shown[dep] and ok(dep, accepted) for dep, accepted in clause)
        shown.append(visible)
    return {path: flag for path, flag in zip(paths, shown, strict=True)}


def test_builder_shows_options_only_for_selected_steps():
    on = ["enabled"]
    base = {"pipelines": ["dmri"]}
    hidden = _shown(base)
    assert not hidden["dmri.preprocessing.tortoise_v4.epi"] and not hidden["dmri.preprocessing.eddy.options.repol"]
    assert not hidden["relaxometry.modeling.despot1.enabled"]  # relaxometry is not in the plan
    assert hidden["anat.preprocessing.denoising.enabled"]  # dMRI runs anatomical preprocessing

    tortoise = _shown({**base, "dmri.preprocessing.tortoise_v4.enabled": on,
                       "dmri.preprocessing.motion_correction.method": "eddy"})
    assert tortoise["dmri.preprocessing.tortoise_v4.epi"]
    assert not tortoise["dmri.preprocessing.motion_correction.method"]  # TORTOISE replaces Eddy
    assert not tortoise["dmri.preprocessing.eddy.options.repol"]

    eddy = _shown({**base, "dmri.preprocessing.motion_correction.method": "eddy"})
    assert eddy["dmri.preprocessing.eddy.options.repol"] and not eddy["dmri.preprocessing.tortoise_v4.epi"]

    infqc = _shown({**base, "dmri.preprocessing.outliers.enabled": on, "dmri.preprocessing.outliers.method": "infqc"})
    assert infqc["dmri.preprocessing.outliers.model_path"] and not infqc["dmri.preprocessing.outliers.volumes_file"]

    synb0 = _shown({**base, "dmri.preprocessing.distcorr.method": "topup",
                    "dmri.preprocessing.distcorr.fallback": on})
    assert synb0["dmri.preprocessing.distcorr.synb0.device"] and synb0["dmri.preprocessing.distcorr.config"]

    tracts = _shown({**base, "dmri.modeling.tractography.mrtrix.enabled": on})
    assert tracts["dmri.modeling.tractography.mrtrix.cutoff"]
    assert not tracts["dmri.modeling.tractography.mrtrix.act.five_tt"]  # needs ACT too
    assert all(_shown({}).values()) is False and _shown({})["relaxometry.modeling.despot1.enabled"]  # no plan: all workflows


def test_visibility_rules_only_depend_on_earlier_settings():
    from qmri_neuropipe.lib.workbench_config import visibility_rules

    for index, rule in enumerate(visibility_rules()):
        assert all(dep < index for clause in rule["when"] for dep, _ in clause), CONTROLS[index].path


def test_validation_flags_wrong_values_and_conflicts():
    from qmri_neuropipe.lib.workbench_config import value_problems

    data = yaml.safe_load("""
dmri:
  preprocessing:
    denoising: {enabled: true, method: mppcaa, mask_dilation: two}
    tortoise_v4: {epi: off, niter: 0.5}
    eddy: {options: {mporder: 4}}
    distcorr: {method: synb0, fallback: true}
  modeling:
    dti: {enabled: true, fit_method: wlls}
    noddi: {enabled: true, iso_diffusivity: 3e-9}
    csd: {enabled: true, response_algorithm: tournier}
    tractography:
      mrtrix: {algorithm: ifod2, cutoff: -1}
      tract_specific: {bundles: [CST_left, {name: AF, include: roi.nii.gz}], connectome: {enabled: true}}
""")
    assert value_problems(data) == [
        "dmri.preprocessing.denoising.method: 'mppcaa' is not one of ants, mrtrix, mppca, patch2self, nlmeans, "
        "wavelets, gaussian",
        "dmri.preprocessing.denoising.mask_dilation: 'two' should be a whole number",
        "dmri.preprocessing.tortoise_v4.niter: 0.5 should be a whole number",
        "dmri.modeling.tractography.mrtrix.cutoff: -1 is below 0",
        "dmri.preprocessing.eddy.options.mporder: FSL Eddy needs slspec or json: true (slice timing) for mporder",
        "dmri.modeling.csd.response_algorithm: multi-tissue CSD needs dhollander, not tournier",
        "dmri.modeling.tractography.tract_specific.connectome.nodes is required for a connectome",
        "dmri.preprocessing.distcorr.fallback only applies when the method is topup or topup+drbuddi",
    ]


def test_builder_form_includes_every_documented_setting_of_its_steps():
    from qmri_neuropipe.lib.workbench_config import FORM, MoreSettings

    form_paths = {control.path for control in CONTROLS}
    for items in FORM.values():
        for more in (item for item in items if isinstance(item, MoreSettings)):
            for key, option in options.step_options(more.step):
                path = f"{more.step}.{key}"
                skip = (option.alias_of or "*" in key or set(key.split(".")) & options.PASSTHROUGH
                        or option.type.lower() in {"object", "block", "boolean/object", "list/object"}
                        or any(other.startswith(key + ".") for other, _ in options.step_options(more.step)))
                if not skip:
                    assert path in form_paths, path


def test_builder_keeps_browser_updates_small():
    """Hundreds of settings must not become hundreds of callback outputs: the browser slows to a crawl."""
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench
    from qmri_neuropipe.lib.workbench_config import ROW_INDEX, builder_css

    app = create_workbench()
    for callback in app._callback_list:
        outputs = callback["output"].strip(".").split("...")
        assert len(outputs) < 60, outputs[:3]
    css = builder_css()
    assert f".hyr-{len(ROW_INDEX) - 1} .yr-{len(ROW_INDEX) - 1}" in css and css.endswith("{display:none}\n")
