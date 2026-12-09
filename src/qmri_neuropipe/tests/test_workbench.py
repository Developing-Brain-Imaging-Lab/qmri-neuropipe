import sys

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib.workbench import _command, create_workbench
from qmri_neuropipe.lib.viewer_panels import Overlay, export_sheet, make_sheet, plotly_sheet


def test_workbench_commands_preserve_bids_labels_and_use_the_container_runner(tmp_path):
    bids = tmp_path / "BIDS study"
    (bids / "sub-001" / "ses-02").mkdir(parents=True)
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    args = (str(bids), str(config), str(tmp_path / "output"), None, None, "001/02", "dmri")

    local = _command(*args, "local", None)
    assert local[:4] == [sys.executable, "-m", "qmri_neuropipe.qneuro", "run"]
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
    response = client.post("/_dash-update-component", json={
        "output": "..slices.figure...image-info.children..",
        "outputs": [{"id": "slices", "property": "figure"}, {"id": "image-info", "property": "children"}],
        "inputs": [
            {"id": id_, "property": "value", "value": value}
            for id_, value in zip(
                ("base", "overlay", "volume", "slice-x", "slice-y", "slice-z",
                 "view-mode", "view-plane", "view-count", "colormap", "range-min", "range-max",
                 "overlay-label", "opacity", "view-toggles", "view-coverage"),
                (str(base), [str(overlay)], 1, 50, 50, 50, "ortho", 2, 9, "Viridis",
                 None, None, None, 60, ["overlay", "cursor"], [15, 85]),
            )
        ],
        "state": [],
        "changedPropIds": ["volume.value"],
    })
    assert response.status_code == 200
    contents = response.json["response"]
    assert "Image grids differ" in contents["image-info"]["children"]
    traces = contents["slices"]["figure"]["data"]
    assert len(traces) == 3
    assert contents["slices"]["figure"]["layout"]["coloraxis"]["cmin"] == 7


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
    assert export_sheet(single, format="png").startswith(b"\x89PNG")
    assert export_sheet(ortho, format="pdf", colorbars=("overlay",)).startswith(b"%PDF")
    assert b"<svg" in export_sheet(single, format="svg")


def test_longitudinal_roi_uses_recorded_ages_and_requires_unique_visits(tmp_path):
    from qmri_neuropipe.lib.roi_figures import build_roi_chart, find_roi_tables, read_roi_tables, series_options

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
    from qmri_neuropipe.lib.workbench_config import CONTROLS, apply_controls, control_values, parse_document, save_document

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

    result = client.post("/_dash-update-component", json={
        "output": callback,
        "outputs": [{"id": output.component_id, "property": output.component_property} for output in spec["output"]],
        "inputs": [{**entry, "value": int(entry["id"] == "yaml-save")} for entry in spec["inputs"]],
        "state": [{**entry, "value": value} for entry, value in zip(
            spec["state"], [str(source), str(saved_path), document, before, *current, None], strict=True
        )],
        "changedPropIds": ["yaml-save.n_clicks"],
    })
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


def test_yaml_review_includes_pending_reorder_without_formatting_noise():
    from qmri_neuropipe.lib.workbench_config import CONTROLS, apply_controls, control_values, move_pipeline, settings_diff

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
        "output": "..base.options...overlay.options...base.value..",
        "outputs": [{"id": "base", "property": "options"}, {"id": "overlay", "property": "options"},
                    {"id": "base", "property": "value"}],
        "inputs": [{"id": key, "property": prop, "value": val} for key, prop, val in (
            ("refresh", "n_clicks", None), ("selection", "value", None), ("output", "value", None),
            ("models", "value", None), ("status", "children", "Ready"), ("qc-volume-target", "data", opened),
            ("group-viewer", "data", None),
        )],
        "state": [{"id": "bids", "property": "value", "value": None}],
        "changedPropIds": ["qc-volume-target.data"],
    })
    assert options.json["response"]["base"]["value"] == str(raw.resolve())
    position = client.post("/_dash-update-component", json={
        "output": "..volume.max...volume.value..",
        "outputs": [{"id": "volume", "property": "max"}, {"id": "volume", "property": "value"}],
        "inputs": [{"id": "base", "property": "value", "value": opened["path"]},
                   {"id": "qc-volume-target", "property": "data", "value": opened}],
        "state": [], "changedPropIds": ["base.value"],
    })
    assert position.json["response"]["volume"] == {"max": 1, "value": 1}
    payload["state"][-1]["value"] = str(filtered)
    rejected = client.post("/_dash-update-component", json=payload).json["response"]
    assert "qc-volume-target" not in rejected
    assert "does not match" in rejected["qc-jump-info"]["children"]


def test_guided_bundle_list_and_stored_node_profile(tmp_path):
    import json

    from qmri_neuropipe.lib.workbench_config import CONTROLS, TRACTOGRAPHY, apply_controls, control_values, validate_document
    from qmri_neuropipe.lib.workbench_tractometry import export_profile, read_tract_table, select_profile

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
    from qmri_neuropipe.lib.workbench import _RunMonitor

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
    monkeypatch.setattr(_RunMonitor, "start", lambda self, command, dry_run: invoked.append((command, dry_run)))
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
    assert load_review(path)["excluded"] == []
    values["qc-decisions.data"] = None
    values["qc-saved-review.value"] = str(path)
    reopened = drive("qc-decisions.data", "qc-open-review.n_clicks")
    values["qc-decisions.data"] = reopened["qc-decisions"]["data"]
    assert values["qc-decisions.data"] == drafted["qc-decisions"]["data"]
    drive("qc-review-message.children", "qc-dry-run.n_clicks")
    command, dry_run = invoked[0]
    assert dry_run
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
