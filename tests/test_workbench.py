import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib.viewer_panels import (
    Overlay,
    export_sheet,
    make_sheet,
    plotly_sheet,
)
from qmri_neuropipe.lib.workbench import _command, create_workbench


def test_workbench_commands_preserve_bids_labels_and_use_the_container_runner(tmp_path, monkeypatch):
    scripts = tmp_path / "bin"
    scripts.mkdir()
    monkeypatch.setattr("qmri_neuropipe.lib.workbench.sysconfig.get_path", lambda name: str(scripts))
    bids = tmp_path / "BIDS study"
    (bids / "sub-001" / "ses-02").mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    args = (str(bids), str(config), str(tmp_path / "output"), None, None, "001/02", "dmri")

    local = _command(*args, "local", None)
    assert local[:4] == [sys.executable, "-m", "qmri_neuropipe.qneuro", "run"]
    launcher = scripts / "qneuro"
    launcher.touch(mode=0o755)
    installed = _command(*args, "local", None)
    assert installed == [str(launcher), "run", *local[4:]]
    assert local[local.index("--bids-dir") + 1] == str(bids.resolve())
    assert local[-4:] == ["--participant-label", "001", "--session-label", "02"]

    container = _command(*args, "container", "docker://example/neuropipe")
    assert container[:5] == [
        sys.executable, "-m", "qmri_neuropipe.container_runner",
        "--container-image", "docker://example/neuropipe",
    ]


def test_workbench_review_callback_renders_dwi_volume_and_blocks_misaligned_overlay(tmp_path):
    pytest.importorskip("dash")
    pytest.importorskip("plotly")
    base = tmp_path / "sub-01_space-ACPC_dwi.nii.gz"
    overlay = tmp_path / "sub-01_space-ACPC_mask.nii.gz"
    data = np.zeros((4, 4, 4, 2), dtype=np.float32)
    data[..., 1] = 7
    nib.save(nib.Nifti1Image(data, np.eye(4)), base)
    aff = np.eye(4)
    aff[0, 3] = 4
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.uint8), aff), overlay)
    app = create_workbench()
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    request = {
        "output": "..slices.figure...image-info.children..",
        "outputs": [{"id": "slices", "property": "figure"}, {"id": "image-info", "property": "children"}],
        "inputs": [
            {"id": id_, "property": "value", "value": value}
            for id_, value in zip(
                ("base", "overlay", "volume", "slice-x", "slice-y", "slice-z",
                 "view-mode", "view-plane", "view-count",
                 "view-toggles", "viewer-annotations", "view-coverage",
                 "base-range", "base-min", "base-max", "base-palette", "base-brightness", "base-window", "base-interpolation",
                 "colorbar-position", "colorbar-ticks", "base-colorbar-label", "ortho-layout", "lightbox-columns",
                 "ortho-planes", "viewer-readouts", "viewer-comparison", "overlay-focus", "viewer-swipe", "lightbox-order", "nav-tool"),
                (str(base), [str(overlay)], 1, 50, 50, 50, "ortho", 2, 9,
                 ["overlay"], ["cursor", "orientation"], [15, 85],
                 "robust", None, None, "Gray", 0, 100, "nearest", "bottom", 3, "FA", "row", 0,
                 [0, 1, 2], ["voxel", "world", "values"], "stack", None, 50, [], "cursor"), strict=False,
            )
        ],
        "state": [],
        "changedPropIds": ["volume.value"],
    }
    request["inputs"].insert(-1, {"id": "overlay-settings", "property": "data", "value": {}})
    request["inputs"].append({"id": "viewer-engine", "property": "value", "value": "classic"})
    response = client.post("/_dash-update-component", json=request)
    assert response.status_code == 200
    contents = response.json["response"]
    assert "Image grids differ" in contents["image-info"]["children"]
    automatic_range = next(item for item in request["inputs"] if item["id"] == "base-range")
    automatic_range["value"] = "first"
    locked = client.post("/_dash-update-component", json=request).json["response"]["slices"]["figure"]
    assert locked["layout"]["coloraxis"]["cmin"] == 0
    traces = contents["slices"]["figure"]["data"]
    assert len(traces) == 3
    assert contents["slices"]["figure"]["layout"]["coloraxis"]["cmin"] == 7
    assert "Voxel index (0-based, displayed grid): 2, 2, 2" in contents["image-info"]["children"]
    assert len(contents["slices"]["figure"]["layout"]["shapes"]) == 6
    annotations = next(item for item in request["inputs"] if item["id"] == "viewer-annotations")
    annotations["value"] = []
    readouts = next(item for item in request["inputs"] if item["id"] == "viewer-readouts")
    readouts["value"] = ["world"]
    request["changedPropIds"] = ["viewer-annotations.value", "viewer-readouts.value"]
    hidden = client.post("/_dash-update-component", json=request).json["response"]
    assert "Voxel index" not in hidden["image-info"]["children"]
    assert "RAS coordinates (mm)" in hidden["image-info"]["children"]
    assert "Base 7" not in hidden["image-info"]["children"]
    assert not hidden["slices"]["figure"]["layout"].get("shapes")
    assert len(hidden["slices"]["figure"]["layout"]["annotations"]) == len(traces)
    assert all(trace["hoverinfo"] == "none" for trace in hidden["slices"]["figure"]["data"])


def test_publication_figures_share_layout_and_overlay_range():
    pytest.importorskip("matplotlib")
    pytest.importorskip("plotly")
    data = np.arange(6 * 8 * 10, dtype=np.float32).reshape((6, 8, 10))
    affine = np.diag([1, 1.5, 2, 1])
    layer = Overlay(data / data.max(), "Fraction", "Viridis", (0, 1))
    single, _ = make_sheet(data, affine, [layer], (50, 50, 50), "single", 2, 6)
    assert len(single.panels) == 1
    ortho, _ = make_sheet(data, affine, [layer], (50, 50, 50), "ortho", 2, 6)
    assert len(ortho.panels) == 3
    lightbox, _ = make_sheet(data, affine, [layer], (50, 50, 50), "lightbox", 2, 6, (10, 80))
    assert (lightbox.rows, lightbox.columns) == (2, 3)
    assert lightbox.panels[0].title == "Axial · 1"
    interactive = plotly_sheet(lightbox, opacity=.6, colorbars=("overlay",), crosshairs=False)
    assert len(interactive.data) == 12
    assert interactive.layout.coloraxis2.cmax == 1
    assert interactive.layout.coloraxis2.colorbar.title.text == "Fraction"
    mosaic_traces = interactive.data[::2]
    assert {trace.xaxis for trace in mosaic_traces} == {"x"}
    first, second, _, lower, *_ = [trace.meta["tile"] for trace in mosaic_traces]
    assert first[1] == second[0]
    assert lower[3] == first[2]
    assert interactive.layout.yaxis.scaleanchor == "x"
    reverse, _ = make_sheet(data, affine, [], (50, 50, 50), "lightbox", 2, 6, (10, 80),
                            reverse_slices=True)
    assert [panel.index for panel in reverse.panels] == [panel.index for panel in reversed(lightbox.panels)]
    assert export_sheet(lightbox, format="png").startswith(b"\x89PNG")
    swipe, _ = make_sheet(data, affine, [layer], (50, 50, 50), "single", 2, 6,
                          comparison="swipe", swipe=50)
    moving = swipe.panels[0].overlays[0]
    assert np.isnan(moving[:, :3]).all() and np.isfinite(moving[:, 3:]).all()
    checker, _ = make_sheet(data, affine, [layer], (50, 50, 50), "single", 2, 6,
                            comparison="checker")
    assert np.isnan(checker.panels[0].overlays[0]).any()
    assert np.isfinite(checker.panels[0].overlays[0]).any()
    assert export_sheet(single, format="png").startswith(b"\x89PNG")
    assert export_sheet(ortho, format="pdf", colorbars=("overlay",)).startswith(b"%PDF")
    assert b"<svg" in export_sheet(single, format="svg")


def test_longitudinal_roi_uses_recorded_ages_and_requires_unique_visits(tmp_path):
    from qmri_neuropipe.lib.roi_figures import (
        build_roi_chart,
        find_roi_tables,
        read_roi_tables,
        series_options,
    )

    for session, value in (("01", ".15"), ("02", ".12")):
        path = tmp_path / f"sub-001_ses-{session}_run-01_desc-roiStats_stats.tsv"
        path.write_text(f"source\troi_name\tmodel\tmetric\tmean\nJHU\tCorpus callosum\tmcDESPOT\tMWF\t{value}\n")
    paths = find_roi_tables(str(tmp_path))
    frame = read_roi_tables(paths)
    series = series_options(frame)[0]["value"]
    visits = tmp_path / "visit-ages.tsv"
    visits.write_text("participant_id\tsession_id\tage\nsub-001\tses-02\t6\n001\t01\t9\n")
    chart = build_roi_chart(frame, series, "mean", "longitudinal", visits, "months", "fraction")
    assert chart.data["participant_id"].tolist() == ["001", "001"]
    assert chart.data["x"].tolist() == [6, 9]
    assert chart.data["value"].tolist() == [.12, .15]
    assert chart.ylabel == "Mean MWF (fraction)"
    assert export_sheet(None, chart=chart, format="svg").count(b"Age (months)") == 1
    sheet, _ = make_sheet(np.ones((6, 6, 6)), np.eye(4), [], (50, 50, 50), "ortho", 2, 6)
    assert b"B   ROI plot" in export_sheet(sheet, chart=chart, format="svg")
    with pytest.raises(ValueError, match="Multiple ROI rows"):
        build_roi_chart(read_roi_tables(paths + paths[:1]), series, "mean", "visit")
    visits.write_text("participant_id\tsession_id\tage\n001\t01\t9\n")
    with pytest.raises(ValueError, match="Missing or invalid age"):
        build_roi_chart(frame, series, "mean", "longitudinal", visits)


def test_guided_yaml_preserves_advanced_fields_and_hands_off_plan(tmp_path):
    from qmri_neuropipe.lib.workbench_config import (
        CONTROLS,
        apply_controls,
        control_values,
        parse_document,
        save_document,
    )

    bids = tmp_path / "bids"
    (bids / "sub-001").mkdir(parents=True)
    derivatives = tmp_path / "derivatives"
    source = tmp_path / "study.yaml"
    document = (
        f"# Study settings\nbids_dir: {bids}\noutput_dir: {derivatives}\npipeline: diffusion\n"
        "dmri:\n  modeling:\n    tensor:\n      enabled: true\n      fit_method: WLLS\n"
        "  preprocessing:\n    denoising:\n      enabled: true\n      method: wavelets\n"
        "advanced: $STUDY_SETTING\n"
    )
    source.write_text(document)
    keys = [control.path for control in CONTROLS]
    before = control_values(document)
    current = list(before)
    current[keys.index("pipelines")] = ["anat", "dmri"]
    current[keys.index("dmri.modeling.dti.enabled")] = []
    current[keys.index("dmri.preprocessing.degibbs.enabled")] = ["enabled"]

    updated = parse_document(apply_controls(document, before, current))
    assert updated["pipelines"] == ["anat", "dmri"]
    assert "pipeline" not in updated
    assert updated["dmri"]["modeling"]["tensor"] == {"enabled": False, "fit_method": "WLLS"}
    assert updated["dmri"]["preprocessing"]["denoising"]["method"] == "wavelets"
    assert updated["dmri"]["preprocessing"]["degibbs"]["enabled"] is True
    assert updated["advanced"] == "$STUDY_SETTING"
    assert apply_controls(document, before, before) == document

    app = create_workbench()
    client = app.server.test_client()
    callback = next(key for key in app.callback_map if key.startswith("..yaml-editor.value"))
    spec = app.callback_map[callback]
    saved_path = tmp_path / "new.yaml"

    def expand(entry, value=None):
        """A wildcard (ALL) dependency becomes one entry per form setting, as the browser sends it."""
        if not isinstance(entry["id"], dict):
            return {**entry, "value": value}
        ids = [{"type": "yaml-control", "index": key} for key in keys]
        if value is None:
            return [{"id": item, "property": entry["property"]} for item in ids]
        return [{"id": item, "property": entry["property"], "value": item_value}
                for item, item_value in zip(ids, value, strict=True)]

    outputs = [{"id": output.component_id, "property": output.component_property} for output in spec["output"]]
    request = {
        "output": callback,
        "outputs": [expand(entry) if isinstance(entry["id"], dict) else entry for entry in outputs],
        "inputs": [{**entry, "value": int(entry["id"] == "yaml-save")} for entry in spec["inputs"]],
        "state": [expand(entry, value) for entry, value in zip(
            spec["state"], [str(source), str(saved_path), document, before, current, None, None, None], strict=True
        )],
        "changedPropIds": ["yaml-save.n_clicks"],
    }
    result = client.post("/_dash-update-component", json=request)
    assert result.status_code == 200
    handoff = result.json["response"]["yaml-saved-run"]["data"]
    assert handoff["path"] == str(saved_path.resolve())
    assert parse_document(saved_path.read_text()) == updated
    assert source.read_text() == document
    command = _command(str(bids), handoff["path"], str(derivatives), None, None, "001/", "config", "local", None)
    assert "--pipeline" not in command

    with pytest.raises(ValueError, match="already exists"):
        save_document("test: other", saved_path)
    assert parse_document(saved_path.read_text()) == updated

    request["changedPropIds"] = ["yaml-step-apply.n_clicks"]
    for item in request["state"]:
        if isinstance(item, list):
            continue
        if item["id"] == "yaml-step":
            item["value"] = "dmri.preprocessing.denoising"
        elif item["id"] == "yaml-step-editor":
            item["value"] = "parameters: {patch_radius: 4}"
    result = client.post("/_dash-update-component", json=request)
    assert result.status_code == 200
    response = result.json["response"]
    staged = parse_document(response["yaml-editor"]["value"])
    assert staged["dmri"]["preprocessing"]["denoising"] == {
        "enabled": True, "method": "wavelets", "parameters": {"patch_radius": 4},
    }
    assert staged["pipelines"] == ["anat", "dmri"]
    patch_radius = '{"index":"dmri.preprocessing.denoising.parameters.patch_radius","type":"yaml-control"}'
    assert response[patch_radius]["value"] == 4


def test_yaml_builder_exposes_brain_masking_and_merges_advanced_steps(monkeypatch):
    import logging

    from qmri_neuropipe.core.config import PipelineConfig
    from qmri_neuropipe.lib.common.mask import BrainMaskingStep
    from qmri_neuropipe.lib.workbench_config import (
        CONTROLS,
        apply_controls,
        apply_step_settings,
        control_values,
        parse_document,
    )
    from qmri_neuropipe.workflows.pipelines.anat_config import parse_anatomical_config
    from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
        PreprocessingWorkflow,
    )
    from qmri_neuropipe.workflows.pipelines.relaxometry_config import (
        parse_relaxometry_config,
    )

    document = """pipelines: [dmri, anat, relaxometry]
do_brain_masking: true
masking_method: fsl
dmri:
  preprocessing:
    denoising:
      parameters: {preserve_outside_mask: true}
      patch_radius: 3
relaxometry:
  masking: {method: fsl, custom_setting: retained}
"""
    keys = [control.path for control in CONTROLS]
    before = control_values(document)
    assert before[keys.index("dmri.preprocessing.brain_masking.enabled")] == ["enabled"]
    assert before[keys.index("dmri.preprocessing.brain_masking.method")] == "fsl"
    assert before[keys.index("dmri.preprocessing.denoising.parameters.patch_radius")] == 3
    assert before[keys.index("relaxometry.preprocessing.brain_masking.method")] == "fsl"
    after = before.copy()
    choices = {
        "dmri.preprocessing.brain_masking.method": "synthstrip",
        "dmri.preprocessing.brain_masking.mask_input": "average",
        "dmri.preprocessing.brain_masking.apply_mask": "false",
        "dmri.preprocessing.brain_masking.use_gpu": "true",
        "dmri.preprocessing.eddy.mask_dilation": 0,
        "anat.preprocessing.brain_masking.enabled": ["enabled"],
        "anat.preprocessing.brain_masking.method": "hd-bet",
        "anat.preprocessing.skull_stripped_outputs": "true",
        "relaxometry.preprocessing.brain_masking.method": "synthstrip",
    }
    for key, value in choices.items():
        after[keys.index(key)] = value
    draft = apply_controls(document, before, after)
    draft = apply_step_settings(draft, "dmri.preprocessing.denoising", "parameters: {pca_method: svd}")
    data = parse_document(draft)
    dwi = data["dmri"]["preprocessing"]
    assert dwi["denoising"]["parameters"] == {"preserve_outside_mask": True, "pca_method": "svd"}
    assert dwi["eddy"]["mask_dilation"] == 0
    assert apply_step_settings(draft, "dmri.preprocessing.denoising", "parameters: {pca_method: svd}") == draft

    config = PipelineConfig(config_data=data)
    monkeypatch.setattr(BrainMaskingStep, "_check_dependencies", lambda self: None)
    workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
    workflow._add_brain_masking_step(dwi)
    step = workflow.steps[-1]
    assert (step.method, step.mask_input, step.apply_mask, step.use_gpu) == ("synthstrip", "average", False, True)
    anat = parse_anatomical_config(config).preprocessing
    assert anat.brain_masking == {"enabled": True, "method": "hd-bet"}
    assert anat.skull_stripped_outputs is True
    relax = parse_relaxometry_config(config)
    assert relax.masking == {"method": "synthstrip", "custom_setting": "retained"}

    draft = apply_step_settings(draft, "dmri.preprocessing.tortoise_v4", "epi: 'off'")
    assert parse_document(draft)["dmri"]["preprocessing"]["tortoise_v4"] == {"epi": "off", "enabled": False}


def test_yaml_review_includes_pending_reorder_without_formatting_noise():
    from qmri_neuropipe.lib.workbench_config import (
        CONTROLS,
        apply_controls,
        control_values,
        move_pipeline,
        settings_diff,
    )

    original = "# Notes\npipelines: [anat, dmri]\nn_cpus: 8\n"
    assert not settings_diff(original, "n_cpus: 8\npipelines:\n- anat\n- dmri\n")
    before = control_values(original)
    pending = list(before)
    plan_index = next(i for i, control in enumerate(CONTROLS) if control.path == "pipelines")
    pending[plan_index] = move_pipeline(before[plan_index], "dmri", -1)
    assert pending[plan_index] == ["dmri", "anat"]
    assert move_pipeline(pending[plan_index], "dmri", -1) == pending[plan_index]
    draft = apply_controls(original, before, pending)
    lines = settings_diff(original, draft)
    assert any(line in lines for line in ("-- anat", "-- dmri"))
    assert any(line in lines for line in ("+- anat", "+- dmri"))
    assert " n_cpus: 8" in lines


def test_infqc_review_loads_a_report_and_previews_strict_threshold(tmp_path):
    path = tmp_path / "sub-001_dwi_infqc.tsv"
    original = (
        "volume_index\tb_value\tartifact_score\tflagged\tthreshold\tmodel\n"
        "0\t5\t0.5\t0\t0.5\texample\n1\t1000\t0.8\t1\t0.5\texample\n"
    )
    path.write_text(original)
    client = create_workbench().server.test_client()
    loaded = client.post("/_dash-update-component", json={
        "output": "..qc-scores.data...qc-threshold.value...qc-load-info.children..",
        "outputs": [{"id": "qc-scores", "property": "data"}, {"id": "qc-threshold", "property": "value"},
                    {"id": "qc-load-info", "property": "children"}],
        "inputs": [{"id": "qc-load", "property": "n_clicks", "value": 1}],
        "state": [{"id": "qc-path", "property": "value", "value": str(path)},
                  {"id": "qc-report", "property": "value", "value": None}],
        "changedPropIds": ["qc-load.n_clicks"],
    })
    assert loaded.status_code == 200
    reply = loaded.json["response"]
    assert reply["qc-threshold"]["value"] == .5
    for threshold, b0, indices in ((.5, 1, "1"), (.49, 0, "0, 1")):
        response = client.post("/_dash-update-component", json={
            "output": "..qc-plot.figure...qc-summary.children...qc-indices.children..",
            "outputs": [{"id": "qc-plot", "property": "figure"}, {"id": "qc-summary", "property": "children"},
                        {"id": "qc-indices", "property": "children"}],
            "inputs": [{"id": "qc-scores", "property": "data", "value": reply["qc-scores"]["data"]},
                       {"id": "qc-threshold", "property": "value", "value": threshold}],
            "state": [], "changedPropIds": ["qc-threshold.value"],
        })
        assert response.status_code == 200
        assert f"{b0} b=0 volumes retained" in response.json["response"]["qc-summary"]["children"]
        assert response.json["response"]["qc-indices"]["children"] == indices
    assert path.read_text() == original


def test_infqc_click_resolves_the_scored_acquisition_and_opens_its_original_index(tmp_path):
    import json

    from qmri_neuropipe.lib.dmri.infqc import InfQCStep

    raw = tmp_path / "sub-01_dwi.nii.gz"
    filtered = tmp_path / "sub-01_desc-noOutliers_dwi.nii.gz"
    data = np.stack([np.ones((3, 3, 3)), np.full((3, 3, 3), 7.)], axis=-1)
    nib.save(nib.Nifti1Image(data, np.eye(4)), raw)
    nib.save(nib.Nifti1Image(data[..., :1], np.eye(4)), filtered)
    report = tmp_path / "sub-01_dwi_infqc.tsv"
    report.write_text("volume_index\tb_value\tartifact_score\tthreshold\n0\t0\t0.2\t0.5\n1\t1000\t0.8\t0.5\n")
    report.with_suffix(".json").write_text(json.dumps({
        "report": InfQCStep._file_signature(report),
        "inputs": {"inputs": {"img": InfQCStep._file_signature(raw)}, "threshold": .5},
        "filtered": {"img": InfQCStep._file_signature(filtered)},
    }))
    client = create_workbench().server.test_client()
    payload = {
        "output": "..qc-volume-target.data...qc-jump-info.children..",
        "outputs": [{"id": "qc-volume-target", "property": "data"}, {"id": "qc-jump-info", "property": "children"}],
        "inputs": [{"id": "qc-plot", "property": "clickData", "value": {"points": [{"x": 1}]}}],
        "state": [{"id": "qc-scores", "property": "data", "value": {"path": str(report), "rows": [[0, 0, .2], [1, 1000, .8]]}},
                  {"id": "qc-source-image", "property": "value", "value": None}],
        "changedPropIds": ["qc-plot.clickData"],
    }
    opened = client.post("/_dash-update-component", json=payload).json["response"]["qc-volume-target"]["data"]
    assert opened["path"] == str(raw.resolve())
    assert opened["index"] == 1
    assert opened["removed"] == [1]
    options = client.post("/_dash-update-component", json={
        "output": "..base.options...overlay.options...base.value...overlay.value..",
        "outputs": [{"id": "base", "property": "options"}, {"id": "overlay", "property": "options"},
                    {"id": "base", "property": "value"}, {"id": "overlay", "property": "value"}],
        "inputs": [{"id": key, "property": prop, "value": val} for key, prop, val in (
            ("refresh", "n_clicks", None), ("selection", "value", None), ("output", "value", None),
            ("models", "value", None), ("status", "children", "Ready"), ("qc-volume-target", "data", opened),
            ("group-viewer", "data", None), ("viewer-files", "data", None), ("bids", "value", None),
            ("overlay-up", "n_clicks", None), ("overlay-down", "n_clicks", None), ("overlay-remove", "n_clicks", None),
            ("viewer-scene", "data", None),
        )],
        "state": [{"id": key, "property": "value", "value": None}
                  for key in ("base", "overlay", "overlay-focus", "qc-follow")],
        "changedPropIds": ["qc-volume-target.data"],
    })
    assert options.json["response"]["base"]["value"] == str(raw.resolve())
    position = client.post("/_dash-update-component", json={
        "output": "..volume.max...volume.value..",
        "outputs": [{"id": "volume", "property": "max"}, {"id": "volume", "property": "value"}],
        "inputs": [{"id": "base", "property": "value", "value": opened["path"]},
                   {"id": "qc-volume-target", "property": "data", "value": opened},
                   {"id": "voxel-profile", "property": "clickData", "value": None},
                   {"id": "frame-prev", "property": "n_clicks", "value": None},
                   {"id": "frame-next", "property": "n_clicks", "value": None},
                   {"id": "frame-clock", "property": "n_intervals", "value": 0},
                   {"id": "viewer-scene", "property": "data", "value": None}],
        "state": [{"id": key, "property": "value", "value": value}
                  for key, value in (("volume", 0), ("frame-play", []), ("workspace-view", "viewer"))],
        "changedPropIds": ["base.value"],
    })
    assert position.json["response"]["volume"] == {"max": 1, "value": 1}
    payload["state"][-1]["value"] = str(filtered)
    rejected = client.post("/_dash-update-component", json=payload).json["response"]
    assert "qc-volume-target" not in rejected
    assert "does not match" in rejected["qc-jump-info"]["children"]


def test_guided_bundle_list_and_stored_node_profile(tmp_path):
    import json

    from qmri_neuropipe.lib.workbench_config import (
        CONTROLS,
        TRACTOGRAPHY,
        apply_controls,
        control_values,
        validate_document,
    )
    from qmri_neuropipe.lib.workbench_tractometry import (
        export_profile,
        read_tract_table,
        select_profile,
    )

    text = f"bids_dir: {tmp_path}\noutput_dir: {tmp_path / 'out'}\npipeline: dmri\n"
    before = control_values(text)
    current = list(before)
    changes = {
        f"{TRACTOGRAPHY}.tractseg.enabled": ["enabled"],
        f"{TRACTOGRAPHY}.tract_specific.enabled": ["enabled"],
        f"{TRACTOGRAPHY}.tract_specific.bundles": "CST_L, CST_R",
        f"{TRACTOGRAPHY}.tract_specific.metrics": "DTI.FA",
        f"{TRACTOGRAPHY}.tract_specific.profiles.enabled": ["enabled"],
        f"{TRACTOGRAPHY}.tract_specific.profiles.nodes": 100,
    }
    for index, control in enumerate(CONTROLS):
        if control.path in changes:
            current[index] = changes[control.path]
    config, _ = validate_document(apply_controls(text, before, current))
    assert config.get(f"{TRACTOGRAPHY}.tract_specific.bundles") == ["CST_L", "CST_R"]

    profile = tmp_path / "sub-01_desc-alongtract_profiles.tsv"
    profile.write_text("tract\tmetric\tnode\tmean\tmedian\tstd\nCST_L\tDTI.FA\t0\t0.4\t0.35\t0.1\nCST_L\tDTI.FA\t2\t0.6\t0.55\t0.1\n")
    selected = select_profile(read_tract_table(profile), json.dumps(["CST_L", "DTI.FA"]))
    assert np.isnan(selected[2].loc[1, "mean"])
    assert b"Tract node (stored order)" in export_profile(*selected, "mean", True, "svg")


def test_print_preview_renders_neuropipe_mesh_and_supports_binary_stl(tmp_path):
    from struct import pack

    from qmri_neuropipe.lib.print3d import Mesh, write_mesh
    from qmri_neuropipe.lib.workbench_print import _load_preview, load_preview

    mesh = Mesh(np.array([[0., 0, 0], [12., 0, 0], [0., 7, 0], [0., 0, 5]]),
                np.array([[0, 1, 2], [0, 2, 3]]))
    for fmt in ("stl", "obj"):
        path = tmp_path / f"brain.{fmt}"
        write_mesh(mesh, path)
        preview = load_preview(path, 30_000)
        np.testing.assert_allclose(preview.triangles, mesh.vertices[mesh.faces])
        np.testing.assert_allclose(preview.bounds, [[0, 0, 0], [12, 7, 5]])

    binary = tmp_path / "binary.stl"
    header = b"solid binary".ljust(80, b" ")
    binary.write_bytes(header + pack("<I", 2) + b"".join(
        pack("<12fH", 0, 0, 0, *mesh.vertices[face].ravel(), 0) for face in mesh.faces
    ))
    stat = binary.stat()
    reduced = _load_preview(str(binary), stat.st_size, stat.st_mtime_ns, 1)
    assert reduced.face_count == 2 and len(reduced.triangles) == 1
    assert reduced.bounds[1, 2] == 5  # The highest point is on the omitted face.

    client = create_workbench().server.test_client()
    response = client.post("/_dash-update-component", json={
        "output": "..print-figure.figure...print-info.children..",
        "outputs": [{"id": "print-figure", "property": "figure"}, {"id": "print-info", "property": "children"}],
        "inputs": [
            {"id": key, "property": prop, "value": value}
            for key, prop, value in (
                ("print-opened", "data", {"path": str(binary), "request": 1}),
                ("print-detail", "value", 30_000), ("print-camera", "value", "top"),
                ("print-grid", "value", ["bounds"]), ("print-reset", "n_clicks", 0),
            )
        ], "state": [], "changedPropIds": ["print-opened.data"],
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    payload = response.json["response"]
    figure = payload["print-figure"]["figure"]
    assert figure["data"][0]["type"] == "mesh3d"
    assert figure["layout"]["scene"]["camera"]["eye"]["z"] > 0
    assert "12.00 × 7.00 × 5.00" in payload["print-info"]["children"]


def test_infqc_comparison_maps_retained_volume_and_rejects_a_changed_grid(tmp_path):
    import json

    from qmri_neuropipe.lib.dmri.qc_review import file_signature
    from qmri_neuropipe.lib.workbench import _load_volume
    from qmri_neuropipe.lib.workbench_qc import acquired_volume, comparison_sheet

    raw = tmp_path / "sub-01_dwi.nii.gz"
    filtered = tmp_path / "sub-01_desc-clean_dwi.nii.gz"
    data = np.arange(81, dtype=np.float32).reshape(3, 3, 3, 3)
    nib.save(nib.Nifti1Image(data, np.eye(4)), raw)
    nib.save(nib.Nifti1Image(data[..., [0, 2]], np.eye(4)), filtered)
    report = tmp_path / "sub-01_dwi_infqc.tsv"
    report.touch()
    inputs = {"inputs": {"img": file_signature(raw)}, "threshold": .5, "excluded_indices": [1]}
    manifest = {"report": file_signature(report), "inputs": inputs, "filtered": {"img": file_signature(filtered)}}
    report.with_suffix(".json").write_text(json.dumps(manifest))
    rows = [[0, 0, .1], [1, 1000, .1], [2, 1000, .9]]

    retained = acquired_volume(report, None, rows, 2)
    sheet = comparison_sheet(retained, 2, 50, _load_volume)
    assert "Post-infQC volume 1" in sheet.panels[1].title
    np.testing.assert_array_equal(sheet.panels[0].image, sheet.panels[1].image)
    excluded = acquired_volume(report, None, rows, 1)
    with pytest.raises(ValueError, match="was excluded"):
        comparison_sheet(excluded, 2, 50, _load_volume)

    shifted = np.eye(4)
    shifted[0, 3] = 2
    nib.save(nib.Nifti1Image(data[..., [0, 2]], shifted), filtered)
    with pytest.raises(ValueError, match="missing or has changed"):
        comparison_sheet(retained, 2, 50, _load_volume)
    retained["filtered"] = file_signature(filtered)
    with pytest.raises(ValueError, match="different voxel grids"):
        comparison_sheet(retained, 2, 50, _load_volume)


def test_workbench_records_reopens_and_dry_runs_saved_qc_decisions(tmp_path, monkeypatch):
    import json

    pytest.importorskip("dash")
    from qmri_neuropipe.lib.dmri.qc_review import file_signature, load_review
    from qmri_neuropipe.lib.workbench_jobs import JobQueue

    bids = tmp_path / "bids"
    (bids / "sub-01" / "ses-02").mkdir(parents=True)
    config = tmp_path / "study.yaml"
    config.write_text("{}")
    report = tmp_path / "sub-01_ses-02_dwi_infqc.tsv"
    report.write_text("volume_index\tb_value\tartifact_score\tthreshold\n0\t0\t0.1\t0.5\n1\t1000\t0.9\t0.5\n")
    signature = file_signature(report)
    report.with_suffix(".json").write_text(json.dumps({
        "report": signature, "inputs": {
            "inputs": {"img": [str(bids / "sub-01_ses-02_dwi.nii.gz"), 0, 0]},
            "threshold": .5, "remove": True,
        },
    }))
    invoked = []
    monkeypatch.setattr(JobQueue, "submit", lambda self, command, dry_run, **kw: invoked.append((command, dry_run, kw)))
    app = create_workbench()
    client = app.server.test_client()
    values = {
        "qc-scores.data": {"path": str(report), "signature": signature, "rows": [[0, 0, .1], [1, 1000, .9]]},
        "qc-review-index.value": 1,
        "qc-review-action.value": "keep",
        "qc-review-reason.value": "Checked in viewer",
        "bids.value": str(bids),
        "config.value": str(config),
        "output.value": str(tmp_path / "derivatives"),
        "selection.value": "01/02",
        "execution.value": "local",
        "qc-reviewer.value": "Dr. Reviewer",
    }

    def drive(prefix, trigger):
        key = next(key for key in app.callback_map if key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]

        def arguments(group):
            return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback[group]]

        response = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [{"id": item.component_id, "property": item.component_property} for item in callback["output"]],
            "inputs": arguments("inputs"), "state": arguments("state"), "changedPropIds": [trigger],
        })
        assert response.status_code == 200, response.get_data(as_text=True)
        return response.json["response"]

    drafted = drive("qc-decisions.data", "qc-record.n_clicks")
    values["qc-decisions.data"] = drafted["qc-decisions"]["data"]
    saved = drive("qc-review-message.children", "qc-save-review.n_clicks")
    assert "Decisions saved" in saved["qc-review-message"]["children"]
    assert not invoked
    path, = tmp_path.glob("*_decisions.json")
    review = load_review(path)
    assert review["excluded"] == [] and review["reviewer"] == "Dr. Reviewer" and review["version"] == 2
    values["qc-decisions.data"] = None
    values["qc-saved-review.value"] = str(path)
    reopened = drive("qc-decisions.data", "qc-open-review.n_clicks")
    values["qc-decisions.data"] = reopened["qc-decisions"]["data"]
    assert values["qc-decisions.data"] == drafted["qc-decisions"]["data"]
    drive("qc-review-message.children", "qc-dry-run.n_clicks")
    command, dry_run, queued = invoked[0]
    assert dry_run
    assert queued == {"output_dir": str(tmp_path / "derivatives"), "subject": "01", "session": "02",
                      "kind": "qc-review"}
    assert command[-2:] == ["--infqc-review", str(path.resolve())]
    assert "--session-label" in command


def test_yaml_session_check_matches_linked_topup_reference_without_writing(tmp_path):
    import json

    from qmri_neuropipe.core import PipelineConfig
    from qmri_neuropipe.lib.workbench_config import check_session_inputs

    session = tmp_path / "sub-01" / "ses-02"
    (session / "dwi").mkdir(parents=True)
    (session / "fmap").mkdir()
    target = session / "dwi" / "sub-01_ses-02_run-01_dwi"
    reference = session / "fmap" / "sub-01_ses-02_dir-PA_epi"
    nib.save(nib.Nifti1Image(np.zeros((3, 3, 3, 2), dtype=np.float32), np.eye(4)), f"{target}.nii.gz")
    target.with_suffix(".json").write_text(json.dumps({
        "PhaseEncodingDirection": "j", "DiffusionGradientSeparation": .04, "DiffusionGradientDuration": .01,
    }))
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path / "derivatives", config_data={
        "dmri": {"preprocessing": {"distcorr": {"method": "topup", "fallback": True}}},
    })
    missing = check_session_inputs(config, ["dmri"], "01", "02")
    assert "no matching opposite" in missing[-1] and "Synb0 fallback" in missing[-1]

    nib.save(nib.Nifti1Image(np.zeros((3, 3, 3), dtype=np.float32), np.eye(4)), f"{reference}.nii.gz")
    reference.with_suffix(".json").write_text(json.dumps({
        "PhaseEncodingDirection": "j-", "IntendedFor": "ses-02/dwi/sub-01_ses-02_run-01_dwi.nii.gz",
    }))
    matched = check_session_inputs(config, ["dmri"], "01", "02")
    assert matched[-1].endswith("matching opposite phase-encoding reference.")
    assert not list(session.rglob("*.delta"))
    assert not list(session.rglob("*.bigdelta"))
    assert not config.output_dir.exists()


@pytest.mark.parametrize("desktop", [True, False])
def test_open_local_images_renders_without_a_bids_session(tmp_path, desktop):
    base = tmp_path / "Scan with spaces.nii.gz"
    data = np.full((4, 4, 4, 2), 2, dtype=np.float32)
    nib.save(nib.Nifti1Image(data, np.eye(4)), base)
    overlay_paths = [tmp_path / f"Map {i}.nii" for i in range(3)] + [tmp_path / "Map 3.mgz"]
    for path in overlay_paths[:-1]:
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    nib.save(nib.MGHImage(data, np.eye(4)), overlay_paths[-1])
    app = create_workbench(desktop=desktop)
    client = app.server.test_client()
    values = {"viewer-picked.data": {"paths": str(base), "target": "base", "event": 1}}

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key == prefix or key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]

        def arguments(group):
            return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback[group]]

        def output_spec(item):
            return {"id": item.component_id, "property": item.component_property}

        outputs = callback["output"]
        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [output_spec(item) for item in outputs] if isinstance(outputs, list) else output_spec(outputs),
            "inputs": arguments("inputs"), "state": arguments("state"), "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    values["viewer-folder.value"] = str(tmp_path)
    listed = invoke("viewer-folder.value", "viewer-folder-go.n_clicks")
    assert {item["value"] for item in listed["viewer-browser-files"]["options"]} == {
        str(path) for path in [base, *overlay_paths]
    }
    values["viewer-browser-files.value"] = [str(base)]
    values["viewer-picked.data"] = invoke("viewer-picked.data", "viewer-pick-base.n_clicks")["viewer-picked"]["data"]
    opened = invoke("viewer-files", "viewer-picked.data")
    values["viewer-files.data"] = opened["viewer-files"]["data"]
    selected = invoke("base.options", "viewer-files.data")
    values["base.value"] = selected["base"]["value"]
    assert values["base.value"] == str(base)
    assert invoke("volume.max", "base.value")["volume"]["max"] == 1
    values.update({"view-mode.value": "ortho", "view-plane.value": 2, "view-count.value": 9})
    rendered = invoke("slices.figure", "base.value")
    assert len(rendered["slices"]["figure"]["data"]) == 3
    values["slices.figure"] = rendered["slices"]["figure"]
    values["slices.clickData"] = {"points": [{"curveNumber": 0, "x": 3, "y": 0}]}
    moved = invoke("slice-x.value", "slices.clickData")
    assert moved["slice-y"]["value"] == 100
    assert moved["slice-z"]["value"] == 0
    values["viewer-nav.data"] = {"base": str(base), "volume": 0, "voxel": [3, 2, 1]}
    moved = invoke("slice-x.value", "viewer-nav.data")
    assert moved["slice-x"]["value"] == 100
    assert moved["slice-y"]["value"] == pytest.approx(200 / 3)
    centered = invoke("slice-x.value", "center-cursor.n_clicks")
    assert [centered[f"slice-{axis}"]["value"] for axis in "xyz"] == [50, 50, 50]
    values.update({"jump-units.value": "world", "jump-x.value": 3, "jump-y.value": 0, "jump-z.value": 0})
    jumped = invoke("slice-x.value", "jump-cursor.n_clicks")
    assert [jumped[f"slice-{axis}"]["value"] for axis in "xyz"] == [100, 0, 0]
    plotted = invoke("voxel-profile.figure", "plot-voxel.n_clicks")
    assert plotted["voxel-profile"]["figure"]["data"][0]["x"] == [0, 1]
    values["voxel-profile.clickData"] = {"points": [{"x": 1, "customdata": str(base)}]}
    assert invoke("volume.max", "voxel-profile.clickData")["volume"]["value"] == 1
    values.update({"volume.value": 1, "frame-clock.n_intervals": 1, "frame-play.value": ["play"],
                   "workspace-view.value": "viewer", "volume.max": 1})
    assert invoke("frame-clock.disabled", "frame-play.value")["frame-clock"]["disabled"] is False
    assert invoke("volume.max", "frame-clock.n_intervals")["volume"]["value"] == 0
    assert invoke("volume.max", "frame-prev.n_clicks")["volume"]["value"] == 0
    assert invoke("frame-clock.disabled", "base.value")["frame-play"]["value"] == []
    values["volume.value"] = 0
    assert invoke("volume.max", "frame-next.n_clicks")["volume"]["value"] == 1
    values["view-coverage.value"] = [20, 90]
    assert invoke("view-coverage.value", "lightbox-next.n_clicks")["view-coverage"]["value"] == [29, 99]

    values["nav-tool.value"] = "measure"
    values["ruler-click.data"] = {"base": str(base), "volume": 0, "voxel": [2, 0, 0]}
    first = invoke("ruler-points.data", "ruler-click.data")
    values["ruler-points.data"] = first["ruler-points"]["data"]
    values["ruler-click.data"]["voxel"] = [2, 3, 0]
    assert "3.00 mm" in invoke("ruler-points.data", "ruler-click.data")["ruler-status"]["children"]
    values["nav-tool.value"] = "cursor"


    paths = [str(path) for path in overlay_paths]
    if desktop:
        values["viewer-native-picked.data"] = {"paths": paths, "target": "overlays", "event": 2}
    else:
        from io import BytesIO

        # A browser sends the selected files without their original paths.
        upload = client.post("/viewer/open-files", data={
            "images": [(BytesIO(path.read_bytes()), path.name) for path in overlay_paths],
        })
        assert upload.status_code == 200, upload.json
        paths = upload.json["paths"]
        assert [Path(path).name for path in paths] == [path.name for path in overlay_paths]
        values["viewer-native-picked.data"] = {"paths": paths, "target": "overlays", "event": 2}
    values["viewer-files.data"] = invoke("viewer-files", "viewer-native-picked.data")["viewer-files"]["data"]
    selected = invoke("base.options", "viewer-files.data")
    assert "value" not in selected["base"]
    assert selected["overlay"]["value"] == paths
    values["overlay.value"] = paths
    values["overlay-focus.value"] = paths[-1]
    values["image-details-source.value"] = "overlay"
    image_details = invoke("image-details.children", "image-details-source.value")["image-details"]["children"]
    assert any(item["props"]["children"] == "Same voxel grid as base" for item in image_details)
    assert invoke("layer-controls.hidden", "overlay-focus.value")["layer-volume"]["max"] == 1
    shown = invoke("overlay-settings.data", "overlay-focus.value")
    values["overlay-settings.data"] = shown["overlay-settings"]["data"]
    assert shown["layer-opacity"]["value"] == 60
    values["layer-opacity.value"] = 23
    changed = invoke("overlay-settings.data", "layer-opacity.value")
    values["overlay-settings.data"] = changed["overlay-settings"]["data"]
    traces = invoke("slices.figure", "overlay-settings.data")["slices"]["figure"]["data"]
    assert {trace["opacity"] for trace in traces if trace["meta"].get("layer") == paths[-1]} == {.23}
    assert {trace["opacity"] for trace in traces if trace["meta"].get("layer") == paths[0]} == {.6}
    changed = invoke("overlay-settings.data", "layer-toggle.n_clicks")
    values["overlay-settings.data"] = changed["overlay-settings"]["data"]
    assert values["overlay-settings.data"][paths[-1]]["visible"] is False
    assert len(invoke("slices.figure", "overlay-settings.data")["slices"]["figure"]["data"]) == 12
    changed = invoke("overlay-settings.data", "layer-toggle.n_clicks")
    values["overlay-settings.data"] = changed["overlay-settings"]["data"]
    assert len(invoke("slices.figure", "overlay-settings.data")["slices"]["figure"]["data"]) == 15
    values["viewer-tabs.value"] = "view"
    tabs = invoke("viewer-tab-layers.hidden", "viewer-tabs.value")
    assert tabs["viewer-tab-view"]["hidden"] is False and tabs["viewer-tab-layers"]["hidden"] is True
    values.update({"base-range.value": "robust", "base-palette.value": "Gray", "base-brightness.value": 18,
                   "base-window.value": 75, "base-interpolation.value": "nearest"})
    saved = invoke("base-display-settings.data", "base-brightness.value")
    values["base-display-settings.data"] = saved["base-display-settings"]["data"]
    values["base.value"] = paths[0]
    assert invoke("base-display-settings.data", "base.value")["base-brightness"]["value"] == 0
    values["base.value"] = str(base)
    restored = invoke("base-display-settings.data", "base.value")
    assert restored["base-brightness"]["value"] == 18 and restored["base-window"]["value"] == 75
    values.update({"ortho-layout.value": "grid", "base-interpolation.value": "linear"})
    grid = invoke("slices.figure", "ortho-layout.value")["slices"]["figure"]
    assert grid["data"][0]["zsmooth"] == "best"
    assert len({trace["xaxis"] for trace in grid["data"]}) == 3
    assert grid["layout"]["yaxis3"]["domain"][1] < grid["layout"]["yaxis"]["domain"][0]
    values["ortho-planes.value"] = [0, 2]
    two_planes = invoke("slices.figure", "ortho-planes.value")["slices"]["figure"]
    assert {trace["meta"]["plane"] for trace in two_planes["data"]} == {0, 2}
    assert two_planes["layout"]["yaxis"]["domain"] == two_planes["layout"]["yaxis2"]["domain"]
    assert grid["layout"]["uirevision"] != two_planes["layout"]["uirevision"]

    values["ortho-planes.value"] = [2]
    options = invoke("ortho-planes.options", "ortho-planes.value")["ortho-planes"]["options"]
    assert [item["value"] for item in options if item["disabled"]] == [2]
    values["viewer-comparison.value"] = "base"
    base_only = invoke("slices.figure", "viewer-comparison.value")["slices"]["figure"]
    assert len(base_only["data"]) == 1 and base_only["data"][0]["meta"]["plane"] == 2
    values.update({"viewer-comparison.value": "checker", "viewer-swipe.value": 50})
    compared = invoke("slices.figure", "viewer-comparison.value")["slices"]["figure"]
    assert len(compared["data"]) == 2
    assert compared["data"][1]["meta"]["layer"] == paths[-1]
    assert compared["data"][1]["opacity"] == 1
    values["viewer-comparison.value"] = "stack"
    restored_layers = invoke("slices.figure", "viewer-comparison.value")["slices"]["figure"]
    assert [trace["meta"].get("layer") for trace in restored_layers["data"]] == [None, *paths]
    assert restored_layers["data"][-1]["opacity"] == .23
    assert restored_layers["layout"]["uirevision"] == base_only["layout"]["uirevision"]

    reordered = invoke("base.options", "overlay-down.n_clicks")["overlay"]["value"]
    assert reordered == [*paths[:2], paths[-1], paths[-2]]
    values["overlay.value"] = reordered
    assert invoke("base.options", "overlay-remove.n_clicks")["overlay"]["value"] == paths[:3]
    values["viewer-paths.value"] = str(tmp_path / "missing.nii")
    error = invoke("viewer-files", "viewer-open.n_clicks")
    assert "existing NIfTI, FreeSurfer, or MRtrix volume" in error["viewer-open-status"]["children"]
    assert "viewer-files" not in error


@pytest.mark.parametrize("compressed", [False, True])
def test_mif_and_uncompressed_nifti_share_volume_geometry_and_voxel_values(tmp_path, compressed):
    import gzip
    import shutil
    import subprocess

    from qmri_neuropipe.lib.viewer_volumes import open_volume
    from qmri_neuropipe.lib.workbench import _load_volume, _review, open_viewer_images
    from qmri_neuropipe.lib.workbench_viewer import voxel_series

    converter = shutil.which("mrconvert")
    if converter is None:
        pytest.skip("MRtrix3 mrconvert is required for the format integration test")
    values = np.arange(3 * 4 * 5 * 3, dtype=np.int16).reshape(3, 4, 5, 3)
    affine = np.diag([-2.0, 1.5, 2.5, 1.0])
    affine[:3, 3] = [8, -10, 4]
    nifti = tmp_path / "test series.nii"
    mif = tmp_path / "same series.mif"
    nib.save(nib.Nifti1Image(values, affine), nifti)
    subprocess.run([converter, "-quiet", str(nifti), str(mif)], check=True, capture_output=True)
    if compressed:
        zipped = mif.with_suffix(".mif.gz")
        zipped.write_bytes(gzip.compress(mif.read_bytes()))
        mif = zipped
    original = mif.read_bytes()
    assert open_viewer_images([str(mif), str(nifti)]) == [str(mif), str(nifti)]
    assert open_volume(mif) is open_volume(mif)
    actual, grid = _load_volume(str(mif), 2)
    expected, expected_grid = _load_volume(str(nifti), 2)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(grid, expected_grid)
    coordinates = (66, 25, 50)
    _, signal = voxel_series(mif, coordinates)
    _, expected_signal = voxel_series(nifti, coordinates)
    np.testing.assert_array_equal(signal, expected_signal)
    sheet, _, warnings = _review(str(nifti), [str(mif)], 2, coordinates, "ortho", 2, 9,
                                 {str(mif): {"volume": 2}})
    assert warnings == []
    assert len(sheet.overlays) == 1
    assert mif.read_bytes() == original


def test_mif_requires_embedded_payload(tmp_path, monkeypatch):
    from qmri_neuropipe.lib import viewer_volumes

    path = tmp_path / "external.mif"
    path.write_bytes(b"mrtrix image\nfile: external.dat 0\nEND\n")
    monkeypatch.setattr(viewer_volumes, "which", lambda _: "/mock/mrconvert")
    with pytest.raises(ValueError, match="embedded image data"):
        viewer_volumes.open_volume(path)
    monkeypatch.setattr(viewer_volumes, "which", lambda _: None)
    with pytest.raises(ValueError, match="requires MRtrix3 mrconvert"):
        viewer_volumes.open_volume(path)


def test_intensity_histogram_counts_finite_voxels_and_handles_constant_frames():
    from qmri_neuropipe.lib.workbench_viewer import volume_histogram

    centers, widths, counts, percentiles = volume_histogram(np.array([0., 5., 5., np.nan]), 32)
    assert list(centers) == [5.]
    assert widths[0] > 0
    assert counts.tolist() == [2]
    assert percentiles == (5, 5, 5)
    _, _, counts, _ = volume_histogram(np.array([0., 1., 2., np.inf]), 32, ignore_zero=False)
    assert counts.sum() == 3


def test_overlay_frames_and_display_resampling_are_shared_by_figure_exports(tmp_path):
    from matplotlib.figure import Figure

    from qmri_neuropipe.lib.viewer_panels import _draw_sheet
    from qmri_neuropipe.lib.workbench import _review

    base = tmp_path / "sub-01_space-ACPC_T1w.nii"
    labels = tmp_path / "sub-01_space-ACPC_dseg.nii"
    foreign = tmp_path / "sub-01_space-MNI_statmap.nii"
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6)), np.eye(4)), base)
    data = np.zeros((3, 3, 3, 2), dtype=np.uint8)
    data[..., 0] = 1
    data[..., 1] = 5
    nib.save(nib.Nifti1Image(data, np.diag([2., 2., 2., 1.])), labels)
    nib.save(nib.Nifti1Image(data[..., 0], np.eye(4)), foreign)
    settings = {str(labels): {"grid": "nearest", "volume": 1, "colorbar": False, "opacity": 25, "label": "Atlas"}}
    sheet, info, warnings = _review(str(base), [str(labels), str(foreign)], 0, (50, 50, 50), "ortho", 2, 9, settings)
    assert len(sheet.overlays) == 1
    assert "Atlas 5" in info
    assert "resampled for display (nearest)" in info
    assert len(warnings) == 1 and "Image space labels differ" in warnings[0]
    figure = plotly_sheet(sheet, opacity=.6, colorbars=["overlay"], crosshairs=False)
    assert figure.data[1].opacity == .25 and not figure.layout.coloraxis2.showscale
    export = Figure()
    _draw_sheet(export, sheet, .6, ["overlay"], False)
    assert len(export.axes) == 3
    assert export.axes[0].images[1].get_alpha() == .25
    assert nib.load(labels).shape == (3, 3, 3, 2)


def test_voxel_profile_uses_the_displayed_grid_for_a_reoriented_image(tmp_path):
    from qmri_neuropipe.lib.workbench_viewer import jump_to_location, voxel_series

    data = np.arange(3 * 4 * 5 * 2, dtype=np.int16).reshape(3, 4, 5, 2)
    affine = np.array([[0., -2., 0., 8.], [3., 0., 0., -6.], [0., 0., 2., 1.], [0., 0., 0., 1.]])
    path = tmp_path / "permuted.nii.gz"
    image = nib.Nifti1Image(data, affine)
    nib.save(image, path)
    canonical = nib.as_closest_canonical(image)
    target = (1, 0, 3)
    world = nib.affines.apply_affine(canonical.affine, target)
    positions = jump_to_location(canonical.shape[:3], canonical.affine, world, "world")
    voxel, profile = voxel_series(path, positions)
    assert voxel == target
    np.testing.assert_array_equal(profile, np.asarray(canonical.dataobj)[target])
    with pytest.raises(ValueError, match="outside"):
        jump_to_location(canonical.shape[:3], canonical.affine, (0, 0, 10), "voxel")


def test_segmentation_overlay_uses_lut_colors_and_discrete_labels_in_exports(tmp_path):
    from matplotlib.figure import Figure

    from qmri_neuropipe.lib.viewer_panels import _draw_sheet
    from qmri_neuropipe.lib.workbench import _review, open_viewer_images

    base = tmp_path / "base.nii.gz"
    segmentation = tmp_path / "aseg.mgz"
    color_table = tmp_path / "FreeSurferColorLUT.txt"
    nib.save(nib.Nifti1Image(np.zeros((8, 8, 8), dtype=np.float32), np.eye(4)), base)
    data = np.zeros((4, 4, 4), dtype=np.int16)
    data[1:3, 1:3, 1:3] = 2
    data[2, 2, 2] = 53
    nib.save(nib.MGHImage(data, np.diag([2., 2., 2., 1.])), segmentation)
    assert open_viewer_images([str(base), str(segmentation)]) == [str(base), str(segmentation)]
    color_table.write_text("# test colors\n2 White-Matter 240 15 25 0\n53 Right-Hippocampus 5 120 220 0\n")
    settings = {"display": "labels", "grid": "linear", "lut": str(color_table)}
    sheet, info, warnings = _review(str(base), [str(segmentation)], 0, (57, 57, 57), "single", 2, 9,
                                    {str(segmentation): settings})
    assert warnings == []
    assert "Right-Hippocampus" in info and "resampled for display (nearest)" in info
    assert [entry.value for entry in sheet.overlays[0].categories] == [2, 53]
    values = sheet.panels[0].overlays[0]
    assert set(values[np.isfinite(values)]) == {0, 1}
    plotted = plotly_sheet(sheet, opacity=.6, colorbars=["overlay"], crosshairs=False)
    assert plotted.data[1].zsmooth is False
    assert set(np.unique(plotted.data[1].customdata)) == {2, 53}
    assert list(plotted.layout.coloraxis2.colorbar.ticktext) == ["White-Matter", "Right-Hippocampus"]
    exported = Figure()
    _draw_sheet(exported, sheet, .6, ["overlay"], False)
    assert exported.axes[0].images[1].get_cmap().colors == ["#f00f19", "#0578dc"]
    assert [tick.get_text() for tick in exported.axes[-1].get_yticklabels()] == ["White-Matter", "Right-Hippocampus"]

    settings["label_ids"] = "53"
    isolated, _, _ = _review(str(base), [str(segmentation)], 0, (57, 57, 57), "single", 2, 9,
                              {str(segmentation): settings})
    assert [entry.value for entry in isolated.overlays[0].categories] == [53]
    assert np.isfinite(isolated.panels[0].overlays[0]).sum() < np.isfinite(values).sum()


def test_mask_outline_and_palette_previews_use_the_rendered_colors():
    from qmri_neuropipe.lib.viewer_labels import Category
    from qmri_neuropipe.lib.viewer_panels import palette_colors
    from qmri_neuropipe.lib.workbench_viewer import palette_options

    data = np.zeros((7, 7, 3))
    data[1:6, 1:6] = 3
    mask = Overlay(data, "Mask", "Hot", (-.5, .5), threshold=2, mask=True, outline=True,
                   categories=(Category(1, "Mask", "#42cbb7"),))
    sheet, _ = make_sheet(data, np.eye(4), [mask], (50, 50, 50), "single", 2, 9, base_palette="RdBu_r")
    outline = sheet.panels[0].overlays[0]
    assert np.isfinite(outline).sum() == 16
    assert np.isnan(outline[3, 3]) and outline[1, 3] == 0
    mask.invert_mask = True
    mask.outline = False
    inverted, _ = make_sheet(data, np.eye(4), [mask], (50, 50, 50), "single", 2, 9)
    assert np.isfinite(inverted.panels[0].overlays[0]).sum() == 24

    preview = palette_options({"RdBu_r": "Blue to red"})[0]
    ramp = preview["label"].children[0].style["background"]
    colors = palette_colors("RdBu_r")
    plotted = plotly_sheet(sheet, opacity=.6, colorbars=(), crosshairs=False)
    assert ramp == f"linear-gradient(to right, {', '.join(colors)})"
    assert tuple(color for _, color in plotted.layout.coloraxis.colorscale) == colors


@pytest.mark.parametrize(("filename", "contents"), [
    ("labels.lut", "7 0 1 0 Region Seven\n"),
    ("labels.tsv", "index\tname\tcolor\n7\tRegion Seven\t#00ff00\n"),
])
def test_label_table_preserves_names_and_rgb(tmp_path, filename, contents):
    from qmri_neuropipe.lib.viewer_labels import Category, read_label_table

    path = tmp_path / filename
    path.write_text(contents)
    assert read_label_table(path) == {7: Category(7, "Region Seven", "#00ff00")}


def test_native_pickers_return_paths_for_existing_workflow_fields():
    from types import SimpleNamespace

    from qmri_neuropipe.lib.workbench_desktop import FileDialogs

    requested = []
    shim = SimpleNamespace(FileDialog=SimpleNamespace(OPEN=10, FOLDER=20, SAVE=30))
    dialogs = FileDialogs(shim)

    def choose(mode, **options):
        requested.append((mode, options))
        return ("/local/a.nii.gz", "/local/b.nii") if options["allow_multiple"] else ("/local/path",)

    dialogs._window = SimpleNamespace(create_file_dialog=choose)
    assert dialogs.choose("viewer-native-overlays") == ["/local/a.nii.gz", "/local/b.nii"]
    assert dialogs.choose("viewer-native-open") == ["/local/a.nii.gz", "/local/b.nii"]
    assert requested[1][1]["directory"] == "/local"
    assert dialogs.choose("bids") == "/local/path"
    assert dialogs.choose("tbss-destination") == "/local/path"
    assert dialogs.choose("unknown") is None
    assert [mode for mode, _ in requested] == [10, 10, 20, 30]


def test_volume_filters_pass_pywebview_validation():
    from qmri_neuropipe.lib.workbench_desktop import _FILTERS

    parse_file_type = pytest.importorskip("webview.util").parse_file_type
    assert parse_file_type(_FILTERS["images"])[1] == "*.nii;*.gz;*.mgh;*.mgz;*.mif"
    assert parse_file_type(_FILTERS["nifti"])[1] == "*.nii;*.gz"


def test_workbench_cli_launches_desktop_and_leaves_browser_available(monkeypatch, tmp_path):
    import json

    from typer.testing import CliRunner

    from qmri_neuropipe.lib import workbench_desktop
    from qmri_neuropipe.qneuro import app

    opened = []

    def start(dash_app, port, *, browser, title="qNeuro Workbench"):
        layout = json.dumps(dash_app.server.test_client().get("/_dash-layout").get_json())
        opened.append((port, browser, title, layout))

    monkeypatch.setattr(workbench_desktop, "start_workbench", start)
    base = tmp_path / "FA.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3), dtype=np.float32), np.eye(4)), base)
    runner = CliRunner()
    result = runner.invoke(app, ["workbench", "--image", str(base)])
    assert result.exit_code == 0, result.output
    assert opened[-1][:3] == (8051, False, "qNeuro Workbench")
    assert "pick-bids" in opened[-1][3] and str(base.resolve()) in opened[-1][3]
    result = runner.invoke(app, ["viewer", "--browser"])
    assert result.exit_code == 0, result.output
    assert opened[-1][:3] == (8050, True, "qNeuro Viewer")
    assert "viewer-paths" in opened[-1][3] and "pick-viewer-paths" not in opened[-1][3]


def test_base_window_and_overlay_threshold_apply_to_display_and_export():
    from matplotlib.figure import Figure

    from qmri_neuropipe.lib.viewer_panels import _draw_sheet, base_display_limits

    base = np.arange(-32, 32, dtype=float).reshape(4, 4, 4)
    limits = base_display_limits(base, "full", lower=-10, upper=20, brightness=10, window=50)
    assert limits == (-5.5, 9.5)
    assert base_display_limits(base, "full") == (-32, 31)
    overlay = Overlay(base, "Statistic", "Viridis", (-10, 20), threshold=15, clip_above=22)
    sheet, _ = make_sheet(base, np.eye(4), [overlay], (50, 50, 50), "ortho", 2, 9,
                          limits=limits, base_palette="Gray_r")
    display = plotly_sheet(sheet, opacity=.5, colorbars=["base"], crosshairs=True)
    assert display.layout.coloraxis.cmin == -5.5 and display.layout.coloraxis.cmax == 9.5
    assert display.data[0].meta["plane"] == 0
    assert np.nanmin(sheet.panels[0].overlays[0]) >= 15
    assert np.nanmax(sheet.panels[0].overlays[0]) <= 22
    figure = Figure()
    _draw_sheet(figure, sheet, .5, ["base"], True)
    image = figure.axes[0].images[0]
    assert image.get_clim() == limits
    assert image.get_cmap().name == "gray_r"
    horizontal = plotly_sheet(sheet, opacity=.5, colorbars=["base", "overlay"], crosshairs=False,
                             colorbar_position="bottom", colorbar_ticks=3, base_label="FA")
    assert horizontal.layout.coloraxis.colorbar.orientation == "h"
    assert horizontal.layout.coloraxis.colorbar.title.text == "FA"
    np.testing.assert_allclose(horizontal.layout.coloraxis.colorbar.tickvals, [-5.5, 2, 9.5])
    assert not horizontal.layout.shapes
    assert export_sheet(sheet, format="pdf", colorbars=["base", "overlay"],
                        colorbar_position="bottom", colorbar_ticks=3, base_label="FA").startswith(b"%PDF")


def test_viewer_uses_one_mm_geometry_for_flipped_scaled_frames(tmp_path):
    from qmri_neuropipe.lib.viewer_volumes import file_geometry
    from qmri_neuropipe.lib.workbench import _load_volume, _review
    from qmri_neuropipe.lib.workbench_viewer import jump_to_location, voxel_series

    path = tmp_path / "meter_scaled.nii"
    affine = np.diag([-.002, .003, .004, 1])
    affine[:3, 3] = [.008, -.006, .012]
    raw = np.arange(120, dtype=np.int16).reshape((3, 4, 5, 2))
    image = nib.Nifti1Image(raw, affine)
    image.header.set_xyzt_units("meter")
    image.header.set_slope_inter(2.5, -12)
    nib.save(image, path)

    geometry = file_geometry(path)
    assert geometry.source == "sform"
    affine_mm = geometry.display_affine
    np.testing.assert_allclose(affine_mm, [[2, 0, 0, 4], [0, 3, 0, -6],
                                           [0, 0, 4, 12], [0, 0, 0, 1]], atol=1e-6)
    positions = jump_to_location(geometry.display_shape, affine_mm, (4, -3, 20), "world")
    voxel, profile = voxel_series(path, positions)
    assert voxel == (0, 1, 2)
    np.testing.assert_array_equal(profile, raw[2, 1, 2] * 2.5 - 12)
    frame, _ = _load_volume(path, 1)
    assert frame[voxel] == profile[1]
    _, info, warnings = _review(str(path), [], 1, positions, "single", 2, 9, {})
    assert "RAS coordinates (mm): 4.0, -3.0, 20.0" in info
    assert not warnings


def test_oblique_overlay_resampling_preserves_world_samples_and_precision(tmp_path):
    from qmri_neuropipe.lib.workbench import _review

    base, overlay = tmp_path / "base.nii.gz", tmp_path / "overlay.nii.gz"
    angle = np.deg2rad(23)
    rotation = np.array([[np.cos(angle), 0, np.sin(angle)], [0, 1, 0],
                         [-np.sin(angle), 0, np.cos(angle)]])
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([2, 3, 4])
    nib.save(nib.Nifti2Image(np.zeros((5, 5, 5), dtype=np.uint8), affine), base)
    source_affine = affine @ np.diag([-.5, .5, .5, 1])
    source_affine[:3, 3] = nib.affines.apply_affine(affine, (3.75, 0, 0))
    x, y, z = np.indices((9, 9, 9), dtype=np.float64)
    source_values = 1e9 + x + 10 * y + 100 * z
    source_values[7, 0, 4] = np.inf
    nib.save(nib.Nifti2Image(source_values, source_affine), overlay)
    settings = {str(overlay): {"grid": "linear", "show_zero": True}}
    sheet, info, warnings = _review(str(base), [str(overlay)], 0, (50, 50, 50), "single", 2, 9, settings)
    sampled = sheet.panels[0].overlays[0]
    assert sampled.dtype == np.float64
    assert sampled[2, 2] == pytest.approx(1e9 + 3.5 + 40 + 400, abs=1e-6, rel=0)
    assert np.isnan(sampled[0, 0])
    assert sampled[1, 0] == pytest.approx(1e9 + 7.5 + 20 + 400, abs=1e-6, rel=0)
    assert np.isnan(sampled[:, 4]).all()
    assert "Oblique acquisition shown in voxel planes" in info
    assert not warnings


def test_viewer_reports_affine_provenance_and_rejects_singular_geometry(tmp_path):
    from types import SimpleNamespace

    from qmri_neuropipe.lib.viewer_volumes import (
        file_geometry,
        same_voxel_grid,
        volume_geometry,
    )

    path = tmp_path / "forms.nii"
    image = nib.Nifti1Image(np.zeros((4, 5, 6), dtype=np.float32), np.eye(4))
    qform = np.eye(4)
    qform[0, 3] = 8
    image.set_qform(qform, code=1)
    nib.save(image, path)
    geometry = file_geometry(path)
    assert geometry.source == "sform"
    assert "Coded sform and qform differ. Using sform." in geometry.notes
    np.testing.assert_array_equal(geometry.display_affine, np.eye(4))
    image.set_sform(None, code=0)
    assert volume_geometry(image).source == "qform"
    image.set_qform(None, code=0)
    assert volume_geometry(image).source == "header fallback"
    singular = np.diag([0, 1, 1, 1])
    with pytest.raises(ValueError, match="singular"):
        volume_geometry(SimpleNamespace(shape=image.shape, header=image.header, affine=singular))

    drift = np.diag([1.00005, 1, 1, 1])
    assert not same_voxel_grid((200, 10, 10), np.eye(4), (200, 10, 10), drift)


def test_layer_inspector_lists_top_first_and_toggles_rows(tmp_path):
    paths = []
    for name in ("sub-01_T1w.nii.gz", "sub-01_FA.nii.gz", "sub-01_desc-brain_mask.nii.gz"):
        path = tmp_path / name
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4)), path)
        paths.append(str(path.resolve()))
    base, overlays = paths[0], paths[1:]
    app = create_workbench(images=paths)
    client = app.server.test_client()
    values = {"overlay.value": overlays, "overlay-focus.value": overlays[0], "overlay-settings.data": {},
              "base.value": base}

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key == prefix or key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]
        outputs = callback["output"]
        spec = lambda item: {"id": item.component_id, "property": item.component_property}  # noqa: E731
        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [spec(item) for item in outputs] if isinstance(outputs, list) else spec(outputs),
            "inputs": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["inputs"]],
            "state": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["state"]],
            "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    listed = invoke("layer-list.children", "overlay.value")
    rows = listed["layer-list"]["children"]
    assert [row["props"]["children"][0]["props"]["id"]["index"] for row in rows] == [1, 0]
    assert "is-selected" in rows[1]["props"]["className"]
    assert rows[0]["props"]["children"][2]["props"]["title"] == "Binary mask"
    assert listed["layer-base-row"]["disabled"] is False

    values["layer-eye-click.data"] = {"path": overlays[1], "event": 1}
    toggled = invoke("overlay-settings.data", "layer-eye-click.data")["overlay-settings"]["data"]
    assert toggled[overlays[1]]["visible"] is False
    assert toggled[overlays[0]].get("visible", True) is True
    values["overlay-settings.data"] = toggled
    hidden_row = invoke("layer-list.children", "overlay-settings.data")["layer-list"]["children"][0]
    assert "is-hidden" in hidden_row["props"]["className"]

    values["layer-row-click.data"] = {"path": overlays[1], "event": 2}
    assert invoke("overlay-focus.options", "layer-row-click.data")["overlay-focus"]["value"] == overlays[1]

    def relay(clicks):
        trigger = '{"index":0,"type":"layer-eye"}.n_clicks'
        return client.post("/_dash-update-component", json={
            "output": "layer-eye-click.data", "outputs": {"id": "layer-eye-click", "property": "data"},
            "inputs": [[{"id": {"index": 0, "type": "layer-eye"}, "property": "n_clicks", "value": clicks}]],
            "state": [{"id": "overlay", "property": "value", "value": overlays}],
            "changedPropIds": [trigger],
        })

    assert "layer-eye-click" not in (relay(None).json or {}).get("response", {})
    assert relay(1).json["response"]["layer-eye-click"]["data"]["path"] == overlays[0]
    # The base row opens the Layer tab, which then shows the base image settings.
    assert invoke("viewer-tabs.value", "layer-base-row.n_clicks")["viewer-tabs"]["value"] == "layers"


def test_gpu_canvas_spec_serves_volumes_and_mirrors_display_settings(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.viewer_canvas import (
        VolumeRegistry,
        canvas_spec,
        register_canvas_routes,
    )
    from qmri_neuropipe.lib.viewer_labels import Category

    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    base = tmp_path / "sub-01_T1w.nii.gz"
    stat = tmp_path / "sub-01_zstat.nii.gz"
    labels = tmp_path / "sub-01_dseg.nii.gz"
    vector = tmp_path / "dti_V1.nii.gz"
    values = np.linspace(-4, 4, 6 * 6 * 6, dtype=np.float32).reshape(6, 6, 6)
    nib.save(nib.Nifti1Image(np.ones((6, 6, 6), np.float32), affine), base)
    nib.save(nib.Nifti1Image(values, affine), stat)
    nib.save(nib.Nifti1Image((values > 0).astype(np.int16) * 3, affine), labels)
    nib.save(nib.Nifti1Image(np.zeros((6, 6, 6, 3), np.float32), affine), vector)
    sheet, _ = make_sheet(np.ones((6, 6, 6)), affine, [
        Overlay(values, "zstat", "Hot", (1, 4), threshold=2.3, source=str(stat)),
        Overlay(values, "dseg", "Viridis", (-.5, .5), source=str(labels),
                categories=(Category(3, "Cortex", "#ff0000"),), outline=True),
    ], (50, 50, 50), "lightbox", 2, 6, limits=(0, 2))
    settings = {str(stat): {"negative": "Cool"}, str(vector): {"display": "vector", "vector_flags": ["lines"],
                                                                "modulate": str(stat), "opacity": 80}}
    registry = VolumeRegistry()
    spec = canvas_spec(registry, base=str(base), base_frame=0, sheet=sheet,
                       overlay_paths=[str(stat), str(labels), str(vector)], settings=settings,
                       view={"mode": "lightbox", "plane": 2, "count": 6, "coverage": (0, 100), "columns": 3,
                             "tool": "measure", "interpolation": "linear"})
    base_entry, stat_entry, label_entry, vector_entry = spec["volumes"]
    assert (base_entry["cal_min"], base_entry["cal_max"]) == (0, 2)
    assert stat_entry["negative"] in spec["colormaps"] and stat_entry["cal_max"] <= 4
    hidden = spec["colormaps"][stat_entry["colormap"]]["A"]
    assert hidden[0] == 0 and hidden[-1] == 255  # Below the 2.3 threshold is transparent.
    # Transparent entries at the data extremes stop NiiVue clamping other values to a label color.
    assert label_entry["labels"]["I"] == [-4, 3, 4] and label_entry["labels"]["A"] == [0, 255, 0]
    assert label_entry["labels"]["labels"][1] == "Cortex" and not label_entry["colorbar"]
    assert vector_entry["vector"] and vector_entry["lines"] and vector_entry["modulate"] == stat_entry["url"]
    assert spec["view"]["outline"] and spec["view"]["primary"] == "measurement" and not spec["view"]["nearest"]
    assert spec["view"]["mosaic"] == "A 0.00 2.00 4.00 ; A 6.00 8.00 10.00"
    assert spec["grid"]["shape"] == [6, 6, 6]

    from dash import Dash, html
    app = Dash(__name__)
    app.layout = html.Div()
    register_canvas_routes(app, registry)
    client = app.server.test_client()
    served = client.get(base_entry["url"])
    assert served.status_code == 200 and served.data == base.read_bytes()
    assert client.get("viewer/volume/unknown/x.nii").status_code == 404


def test_gpu_canvas_skips_the_plotly_figure_and_falls_back_for_comparisons(tmp_path):
    pytest.importorskip("dash")
    base = tmp_path / "sub-01_T1w.nii.gz"
    overlay = tmp_path / "sub-01_FA.nii.gz"
    for path in (base, overlay):
        nib.save(nib.Nifti1Image(np.random.default_rng(0).random((5, 5, 5)).astype(np.float32), np.eye(4)), path)
    app = create_workbench(images=[base, overlay])
    client = app.server.test_client()
    page = client.get("/").get_data(as_text=True)
    assert "niivue.umd.js" in page and "qneuro_canvas.js" in page
    values = {"base.value": str(base.resolve()), "overlay.value": [str(overlay.resolve())], "volume.value": 0,
              "view-mode.value": "ortho", "view-plane.value": 2, "viewer-annotations.value": ["cursor", "orientation"],
              "base-range.value": "robust", "base-palette.value": "Gray", "base-brightness.value": 0,
              "base-window.value": 100, "viewer-comparison.value": "stack", "overlay-settings.data": {},
              "viewer-readouts.value": ["voxel"], "ortho-planes.value": [0, 1, 2], "nav-tool.value": "cursor",
              "viewer-engine.value": "gpu", "slice-x.value": 50, "slice-y.value": 50, "slice-z.value": 50}

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key == prefix or key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]
        outputs = callback["output"]
        spec = lambda item: {"id": item.component_id, "property": item.component_property}  # noqa: E731
        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [spec(item) for item in outputs] if isinstance(outputs, list) else spec(outputs),
            "inputs": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["inputs"]],
            "state": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["state"]],
            "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    rendered = invoke("slices.figure", "viewer-engine.value")
    assert "slices" not in rendered and "Voxel index" in rendered["image-info"]["children"]
    canvas = invoke("viewer-canvas-spec.data", "viewer-engine.value")["viewer-canvas-spec"]["data"]
    assert canvas["engine"] == "gpu" and len(canvas["volumes"]) == 2 and canvas["position"] == [50, 50, 50]
    values["viewer-comparison.value"] = "checker"
    fallback = invoke("viewer-canvas-spec.data", "viewer-comparison.value")["viewer-canvas-spec"]["data"]
    assert fallback["fallback"] is True
    assert "slices" in invoke("slices.figure", "viewer-comparison.value")


def test_fsleyes_layout_location_panel_and_layer_toolbar(tmp_path):
    pytest.importorskip("dash")
    base = tmp_path / "sub-01_T1w.nii.gz"
    overlay = tmp_path / "sub-01_FA.nii.gz"
    coarse = tmp_path / "sub-01_desc-coarse_FA.nii.gz"
    data = np.arange(4 * 4 * 4, dtype=np.float32).reshape(4, 4, 4)
    nib.save(nib.Nifti1Image(data, np.eye(4)), base)
    nib.save(nib.Nifti1Image(data / 100, np.eye(4)), overlay)
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), 9, np.float32), np.diag([2.0, 2.0, 2.0, 1.0])), coarse)
    paths = [str(path.resolve()) for path in (base, overlay, coarse)]
    app = create_workbench(images=paths)
    client = app.server.test_client()
    layout = client.get("/_dash-layout").get_data(as_text=True)
    for region in ("fsl-main", "fsl-layerbar", "fsl-canvas", "fsl-dock", "fsl-overlays", "fsl-location-panel"):
        assert region in layout
    values = {"base.value": paths[0], "overlay.value": paths[1:], "volume.value": 0, "overlay-settings.data": {},
              "slice-x.value": 200 / 3, "slice-y.value": 0, "slice-z.value": 200 / 3, "jump-units.value": "voxel",
              "layer-kind.data": "overlay", "overlay-focus.value": paths[1], "viewer-panels.value": ["bottom"]}

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key == prefix or key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]
        outputs = callback["output"]
        spec = lambda item: {"id": item.component_id, "property": item.component_property}  # noqa: E731
        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [spec(item) for item in outputs] if isinstance(outputs, list) else spec(outputs),
            "inputs": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["inputs"]],
            "state": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["state"]],
            "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    location = invoke("viewer-location.children", "slice-x.value")
    assert [location[f"jump-{axis}"]["value"] for axis in "xyz"] == [2, 0, 2]
    table = location["viewer-location"]["children"][1]["props"]["children"][1]["props"]["children"]
    cells = [[cell["props"]["children"] for cell in row["props"]["children"]] for row in table]
    assert cells[0][1] == "34" and cells[1][1] == "0.34"
    assert cells[2][1] == "9" and cells[2][2] == "1 0 1"  # Sampled on the overlay's own 2 mm grid.

    toolbar = invoke("layer-quick.hidden", "overlay-focus.value")
    assert toolbar["layer-quick"]["hidden"] is False and toolbar["base-quick"]["hidden"] is True
    values["layer-kind.data"] = "base"
    assert invoke("layer-quick.hidden", "layer-kind.data")["base-quick"]["hidden"] is False
    opened = invoke("viewer-tabs.value", "layerbar-settings.n_clicks")
    assert opened["viewer-tabs"]["value"] == "layers" and opened["viewer-panels"]["value"] == ["bottom", "settings"]
    values["viewer-tabs.value"] = "layers"
    panels = invoke("viewer-tab-layers.hidden", "layer-kind.data")
    assert panels["viewer-tab-display"]["hidden"] is False and panels["viewer-tab-layers"]["hidden"] is True

    values.update({"jump-x.value": 1, "jump-y.value": 2, "jump-z.value": 3})
    moved = invoke("slice-x.value", "jump-y.n_submit")
    assert [round(moved[f"slice-{axis}"]["value"], 2) for axis in "xyz"] == [33.33, 66.67, 100]


def _fsl_atlas(root, kind):
    """A tiny FSL-format atlas: 4 × 4 × 4 at 2 mm, two regions."""
    (root / "Tiny").mkdir(exist_ok=True)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    if kind == "probabilistic":
        prob = np.zeros((4, 4, 4, 2), np.uint8)
        prob[:2, ..., 0], prob[2:, ..., 1], prob[1, ..., 1] = 80, 70, 20
        nib.save(nib.Nifti1Image(prob, affine), root / "Tiny" / "Tiny-prob-2mm.nii.gz")
        nib.save(nib.Nifti1Image(prob.argmax(-1).astype(np.uint8) + 1, affine), root / "Tiny" / "Tiny-maxprob-2mm.nii.gz")
        images = "<imagefile>/Tiny/Tiny-prob-2mm</imagefile><summaryimagefile>/Tiny/Tiny-maxprob-2mm</summaryimagefile>"
    else:
        labels = np.zeros((4, 4, 4), np.uint8)
        labels[2:] = 1
        nib.save(nib.Nifti1Image(labels, affine), root / "Tiny" / "Tiny-label-2mm.nii.gz")
        images = "<imagefile>/Tiny/Tiny-label-2mm</imagefile>"
    xml = root / f"Tiny-{kind}.xml"
    xml.write_text(f"""<?xml version="1.0"?><atlas><header><name>Tiny {kind}</name><type>{kind.title()}</type>
<images>{images}</images></header><data>
<label index="0" x="0" y="1" z="1">Left blob</label><label index="1" x="3" y="2" z="2">Right blob</label>
</data></atlas>""")
    return xml


def test_atlas_lookup_regions_and_overlay_export(tmp_path, monkeypatch):
    from qmri_neuropipe.lib.viewer_atlas import (
        atlas_lookup,
        discover_atlases,
        export_label_overlay,
        region_location,
    )

    prob_xml, label_xml = _fsl_atlas(tmp_path, "probabilistic"), _fsl_atlas(tmp_path, "label")
    monkeypatch.delenv("FSLDIR", raising=False)
    monkeypatch.setenv("QNEURO_ATLAS_PATH", str(tmp_path))
    prob, label = sorted(discover_atlases(), key=lambda atlas: atlas.kind == "label")
    assert (prob.name, prob.kind, label.kind) == ("Tiny probabilistic", "probabilistic", "label")
    assert atlas_lookup(prob, (2, 0, 0)) == [("Left blob", 80.0), ("Right blob", 20.0)]
    assert atlas_lookup(label, (6, 0, 0)) == [("Right blob", None)]
    assert atlas_lookup(label, (99, 0, 0)) == []
    assert list(region_location(prob, 2)) == [6, 4, 4]  # FSL reference voxel (3, 2, 2) at 2 mm.
    exported = export_label_overlay(prob)
    assert exported.endswith("_dseg.nii.gz")
    table = Path(exported[:-len(".nii.gz")] + ".tsv").read_text()
    assert "1\tLeft blob" in table and "2\tRight blob" in table

    from qmri_neuropipe.lib.workbench_viewer import layer_defaults
    defaults = layer_defaults(exported, 0)
    assert defaults["display"] == "labels" and defaults["lut"].endswith("_dseg.tsv")


def test_live_time_series_reports_every_4d_layer_with_shells(tmp_path):
    pytest.importorskip("dash")
    base = tmp_path / "sub-01_T1w.nii.gz"
    dwi = tmp_path / "sub-01_dwi.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((3, 3, 3), np.float32), np.eye(4)), base)
    signal = np.broadcast_to(np.array([1000, 500, 400, 980], np.float32), (3, 3, 3, 4)).copy()
    nib.save(nib.Nifti1Image(signal, np.eye(4)), dwi)
    (tmp_path / "sub-01_dwi.bval").write_text("0 1000 1000 5\n")
    app = create_workbench(images=[base, dwi])
    client = app.server.test_client()
    key = next(key for key in app.callback_map if key.startswith("..voxel-profile.figure"))
    callback = app.callback_map[key]
    values = {"base.value": str(base.resolve()), "overlay.value": [str(dwi.resolve())], "volume.value": 2,
              "slice-x.value": 50, "slice-y.value": 50, "slice-z.value": 50, "overlay-settings.data": {},
              "timeseries-scale.value": "percent", "bottom-tab.value": "timeseries"}

    def post(trigger):
        return client.post("/_dash-update-component", json={
            "output": key, "outputs": [{"id": item.component_id, "property": item.component_property}
                                       for item in callback["output"]],
            "inputs": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["inputs"]],
            "state": [], "changedPropIds": [trigger]}).json

    figure = post("slice-x.value")["response"]["voxel-profile"]["figure"]
    (trace,) = figure["data"]  # The 3D base has no time series; the 4D overlay does.
    assert trace["name"] == "dwi" and trace["marker"]["color"] == [0, 1000, 1000, 5]
    assert trace["y"][0] == pytest.approx(100 * 1000 / 720)
    values["bottom-tab.value"] = "location"
    assert "voxel-profile" not in (post("slice-x.value") or {}).get("response", {})


def test_freeview_hero_layout_and_3d_toggle_reach_the_canvas(tmp_path):
    from qmri_neuropipe.lib.viewer_canvas import VolumeRegistry, canvas_spec

    base = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), base)
    sheet, _ = make_sheet(np.ones((4, 4, 4)), np.eye(4), [], (50, 50, 50), "ortho", 2, 6, limits=(0, 1))
    view = canvas_spec(VolumeRegistry(), base=str(base), base_frame=0, sheet=sheet, overlay_paths=[], settings={},
                       view={"mode": "ortho", "ortho_layout": "hero", "hero": 3, "render_tile": False})["view"]
    assert view["hero"] and view["heroType"] == 4 and not view["renderTile"]


def _sphere_gifti(path, radius=10.0):
    vertices, faces = [], []
    for ring in range(1, 8):
        theta = np.pi * ring / 8
        for step in range(12):
            phi = 2 * np.pi * step / 12
            vertices.append([radius * np.sin(theta) * np.cos(phi), radius * np.sin(theta) * np.sin(phi),
                             radius * np.cos(theta)])
    for ring in range(6):
        for step in range(12):
            a, b = ring * 12 + step, ring * 12 + (step + 1) % 12
            faces += [[a, b, a + 12], [b, b + 12, a + 12]]
    image = nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(np.asarray(vertices, np.float32), intent="NIFTI_INTENT_POINTSET"),
        nib.gifti.GiftiDataArray(np.asarray(faces, np.int32), intent="NIFTI_INTENT_TRIANGLE")])
    nib.save(image, path)


def test_surfaces_and_streamlines_are_listed_styled_and_served(tmp_path):
    pytest.importorskip("dash")
    from nibabel.streamlines import Tractogram
    from nibabel.streamlines import save as save_streamlines

    base = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((8, 8, 8), np.float32), np.eye(4)), base)
    surface = tmp_path / "lh.pial.surf.gii"
    _sphere_gifti(surface)
    tracts = tmp_path / "sub-01_tractography.tck"
    save_streamlines(Tractogram([np.array([[0, 0, 0], [1, 1, 1], [2, 2, 3]], np.float32)],
                                affine_to_rasmm=np.eye(4)), str(tracts))
    app = create_workbench(images=[base])
    client = app.server.test_client()
    values = {"mesh-paths.value": f"{surface}\n{tracts}", "mesh-layers.data": []}

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key == prefix or key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]
        outputs = callback["output"]
        spec = lambda item: {"id": item.component_id, "property": item.component_property}  # noqa: E731
        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [spec(item) for item in outputs] if isinstance(outputs, list) else spec(outputs),
            "inputs": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["inputs"]],
            "state": [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback["state"]],
            "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    added = invoke("mesh-layers.data", "mesh-open.n_clicks")
    values["mesh-layers.data"] = paths = added["mesh-layers"]["data"]
    assert [Path(path).name for path in paths] == ["lh.pial.surf.gii", "sub-01_tractography.tck"]
    values.update({"mesh-focus.data": paths[1], "mesh-settings.data": {}, "layer-kind.data": "mesh"})
    form = invoke("volume-layer-form.hidden", "mesh-focus.data")
    assert form["mesh-tract-options"]["hidden"] is False and form["mesh-surface-options"]["hidden"] is True
    values["mesh-fiber-radius.value"] = 0.5
    edited = invoke("mesh-settings.data", "mesh-fiber-radius.value")["mesh-settings"]["data"]
    assert edited[paths[1]]["fiber_radius"] == 0.5
    values["mesh-color.value"] = "red"
    assert "#RRGGBB" in invoke("mesh-settings.data", "mesh-color.value")["mesh-status"]["children"]

    from dash import Dash, html

    from qmri_neuropipe.lib.viewer_canvas import VolumeRegistry, register_canvas_routes
    from qmri_neuropipe.lib.viewer_meshes import mesh_kind, mesh_spec
    registry, server = VolumeRegistry(), Dash(__name__)
    server.layout = html.Div()
    register_canvas_routes(server, registry)
    entries = mesh_spec(registry, paths, edited, lambda palette: palette)
    assert [entry["kind"] for entry in entries] == ["surface", "tract"]
    assert entries[1]["fiberRadius"] == 0.5 and entries[0]["rgba255"][3] == 255
    assert server.server.test_client().get(entries[0]["url"]).data == surface.read_bytes()
    assert mesh_kind("rh.white") == "surface" and mesh_kind("brain.nii.gz") is None


def test_roi_drawing_saves_on_the_base_grid(tmp_path):
    from qmri_neuropipe.lib.viewer_canvas import save_roi

    affine = np.diag([-2.0, -2.0, 2.0, 1.0])  # LPS storage, like many scanner exports.
    base = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((4, 5, 6), np.float32), affine), base)
    drawing = np.zeros((4, 5, 6), np.uint8)
    drawing[1, 2, 3] = 1
    payload = nib.Nifti1Image(drawing, np.eye(4)).to_bytes()
    target = tmp_path / "sub-01_desc-roi_mask.nii.gz"
    path, voxels = save_roi(payload, target, base)
    saved = nib.load(path)
    assert voxels == 1 and np.allclose(saved.affine, affine) and saved.get_fdata()[1, 2, 3] == 1
    with pytest.raises(FileExistsError):
        save_roi(payload, target, base)
    with pytest.raises(ValueError, match="grid"):
        save_roi(nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), np.eye(4)).to_bytes(), tmp_path / "x.nii", base)


def test_icon_toolbar_keeps_names_tooltips_and_values(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.viewer_icons import ICONS, icon_css

    base = tmp_path / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), base)
    client = create_workbench(images=[base]).server.test_client()
    layout = client.get("/_dash-layout").get_data(as_text=True)
    assert all(f".ico-{name}{{" in icon_css() for name in ICONS)
    assert "ico ico-ortho" in layout and '"title":"Ortho (1)"' in layout and '"children":"Ortho"' in layout
    assert ".ico-cube{" in client.get("/").get_data(as_text=True)  # Icon CSS ships with the page.


def test_mac_dock_icon_is_set_now_and_again_on_the_main_thread(monkeypatch):
    import sys
    import types

    from qmri_neuropipe.lib.workbench_desktop import mac_dock_icon_setter

    applied, scheduled = [], []

    class Image:
        @classmethod
        def alloc(cls):
            return cls()

        def initWithContentsOfFile_(self, path):
            return None if path.endswith("missing.png") else self

    class App:
        def setApplicationIconImage_(self, image):
            applied.append(image)

    appkit = types.SimpleNamespace(NSImage=Image, NSApplication=types.SimpleNamespace(sharedApplication=App))
    helper = types.SimpleNamespace(callAfter=lambda fn: (scheduled.append(fn), fn()))
    monkeypatch.setitem(sys.modules, "AppKit", appkit)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(AppHelper=helper))
    monkeypatch.setitem(sys.modules, "PyObjCTools.AppHelper", helper)

    reapply = mac_dock_icon_setter("qneuro_icon.png")
    assert len(applied) == 1  # set before launch
    reapply()  # pywebview's "shown" event, from a worker thread
    assert len(scheduled) == 1 and len(applied) == 2  # re-applied via the main thread
    assert mac_dock_icon_setter("missing.png") is None


def test_review_without_panels_matches_full_review_and_caches_display_bounds(tmp_path):
    from qmri_neuropipe.lib import workbench
    from qmri_neuropipe.lib.viewer_panels import base_display_limits, intensity_limits

    rng = np.random.default_rng(0)
    base = tmp_path / "base.nii.gz"
    overlay = tmp_path / "overlay.nii.gz"
    resampled = tmp_path / "coarse.nii.gz"
    base_data = rng.normal(100, 20, (12, 10, 8)).astype(np.float32)
    overlay_data = rng.normal(0, 1, (12, 10, 8)).astype(np.float32)
    nib.save(nib.Nifti1Image(base_data, np.eye(4)), base)
    nib.save(nib.Nifti1Image(overlay_data, np.eye(4)), overlay)
    nib.save(nib.Nifti1Image(overlay_data[::2, ::2, ::2], np.diag([2., 2., 2., 1.])), resampled)
    settings = {str(resampled): {"grid": "linear"}, str(overlay): {"lower": -1.5}}
    args = (str(base), [str(overlay), str(resampled)], 0, (30, 60, 40), "ortho", 2, 9, settings)
    for mode in ("robust", "foreground", "full", "first"):
        full, full_info, full_warnings = workbench._review(*args, base_mode=mode, base_max=180)
        light, light_info, light_warnings = workbench._review(*args, base_mode=mode, base_max=180, panels=False)
        assert light.panels == [] and full.panels
        assert (light_info, light_warnings) == (full_info, full_warnings)
        assert light.limits == full.limits and light.base_reference == full.base_reference
        assert [layer.limits for layer in light.overlays] == [layer.limits for layer in full.overlays]
        # Cached bounds equal the uncached calculation.
        expected = base_display_limits(base_data, "robust" if mode == "first" else mode, None, 180)
        assert full.base_reference == pytest.approx(expected)
    assert full.overlays[0].limits == pytest.approx(intensity_limits(overlay_data, exclude_zero=True, lower=-1.5))
    hits = workbench._auto_base_limits.cache_info().hits
    workbench._review(*args, base_mode="robust", panels=False)
    assert workbench._auto_base_limits.cache_info().hits == hits + 1


def test_dock_layer_tab_follows_the_selected_layer():
    from qmri_neuropipe.lib.viewer_layout import DOCK_PANELS, dock_panels_hidden

    def shown(tab, kind):
        return [panel for panel, hidden in zip(DOCK_PANELS, dock_panels_hidden(tab, kind), strict=True) if not hidden]

    assert shown("layers", "overlay") == ["layers"]
    assert shown("layers", "mesh") == ["layers"]
    assert shown("layers", "base") == ["display"]
    assert shown("view", "base") == ["view"]
    # Tab values saved by earlier versions fall back to the Layer tab.
    assert shown("display", "base") == ["display"] and shown("export", "overlay") == ["layers"]


def test_nav_is_grouped_and_study_inputs_sit_in_the_shared_project_bar():
    pytest.importorskip("dash")
    from dash.development.base_component import Component

    def find(component, predicate):
        if isinstance(component, Component):
            if predicate(component):
                yield component
            yield from find(getattr(component, "children", None), predicate)
        elif isinstance(component, (list, tuple)):
            for child in component:
                yield from find(child, predicate)

    app = create_workbench()
    nav = next(find(app.layout, lambda c: getattr(c, "id", None) == "workspace-view"))
    assert [option["value"] for option in nav.options] == [
        "run", "builder", "qc", "viewer", "synthetic", "print", "study", "analysis", "group", "tract"]
    bar = next(find(app.layout, lambda c: getattr(c, "className", "") == "project-bar"))
    assert {"bids", "find", "selection", "output"} <= {getattr(c, "id", None) for c in find(bar, lambda c: True)}
    run = next(find(app.layout, lambda c: getattr(c, "id", None) == "run-view"))
    assert not {"bids", "selection", "output"} & {getattr(c, "id", None) for c in find(run, lambda c: True)}
    standalone = create_workbench(images=[])
    nav = next(find(standalone.layout, lambda c: getattr(c, "id", None) == "workspace-view"))
    assert "synthetic" not in [option["value"] for option in nav.options]
