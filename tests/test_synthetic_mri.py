"""Synthetic MRI from quantitative maps, and its Workbench tab."""

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib import synthetic as eq
from qmri_neuropipe.lib.synthetic_mri import (
    DEFAULT_M0,
    SEQUENCES,
    output_name,
    synthesize,
)

AFFINE = np.diag([2.0, 2.0, 2.5, 1.0])


@pytest.fixture
def maps(tmp_path):
    rng = np.random.default_rng(0)
    arrays = {
        "t1": rng.uniform(300, 2000, (4, 5, 3)), "t2": rng.uniform(40, 200, (4, 5, 3)),
        "m0": rng.uniform(500, 1500, (4, 5, 3)), "adc": rng.uniform(0.0005, 0.003, (4, 5, 3)),
    }
    paths = {}
    for name, data in arrays.items():
        paths[name] = str(tmp_path / f"{name}.nii.gz")
        nib.save(nib.Nifti1Image(data.astype(np.float32), AFFINE), paths[name])
    loaded = {name: np.asanyarray(nib.load(path).dataobj, dtype=np.float64) for name, path in paths.items()}
    return paths, loaded


PARAMS = {"tr": 2000, "te": 80, "ti": 500, "fa": 15, "bval": 1000, "esp": 7, "nread": 100}


@pytest.mark.parametrize("sequence, expected", [
    ("se", lambda d: eq.synthetic_se(d["t1"], d["t2"], d["m0"], 2000, 80)),
    ("spgr", lambda d: eq.synthetic_spgr(d["t1"], d["m0"], 2000, 15)),
    ("ir", lambda d: eq.synthetic_ir(d["t1"], d["t2"], d["m0"], 2000, 80, 500)),
    ("flair", lambda d: eq.synthetic_flair(d["t1"], d["t2"], d["m0"], 2000, 80, 500)),
    ("bssfp", lambda d: eq.synthetic_ssfp(d["t1"], d["t2"], d["m0"], 2000, 15)),
    ("mprage", lambda d: eq.synthetic_mprage(d["t1"], d["m0"], 2000, 500, 15, 7, 100)),
    ("dwi", lambda d: eq.synthetic_dwi(d["adc"], d["m0"], 1000)),
])
def test_each_sequence_matches_its_signal_equation_on_the_map_grid(maps, sequence, expected):
    paths, loaded = maps
    image = synthesize(sequence, paths, PARAMS)
    np.testing.assert_allclose(image.get_fdata(), expected(loaded).astype(np.float32), rtol=1e-6)
    np.testing.assert_allclose(image.affine, AFFINE)
    assert image.get_data_dtype() == np.float32


def test_missing_m0_uses_default_intensity(maps):
    paths, loaded = maps
    image = synthesize("spgr", {**paths, "m0": None}, PARAMS)
    expected = eq.synthetic_spgr(loaded["t1"], np.full(loaded["t1"].shape, DEFAULT_M0), 2000, 15)
    np.testing.assert_allclose(image.get_fdata(), expected.astype(np.float32), rtol=1e-6)


def test_required_maps_parameters_and_grid_are_checked(maps, tmp_path):
    paths, _ = maps
    with pytest.raises(ValueError, match="needs a T2 map"):
        synthesize("se", {"t1": paths["t1"]}, PARAMS)
    with pytest.raises(ValueError, match="Enter TE"):
        synthesize("se", paths, {**PARAMS, "te": None})
    with pytest.raises(ValueError, match="Choose a sequence"):
        synthesize("nope", paths, PARAMS)
    shifted = tmp_path / "t2_shifted.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((4, 5, 3), np.float32), np.diag([1.0, 1.0, 1.0, 1.0])), shifted)
    with pytest.raises(ValueError, match="same grid"):
        synthesize("se", {**paths, "t2": str(shifted)}, PARAMS)


def test_output_name_lists_the_parameters_used():
    assert output_name("se", PARAMS) == "synthetic_se_tr2000_te80.nii.gz"
    assert output_name("mprage", PARAMS) == "synthetic_mprage_tr2000_ti500_fa15_esp7_nread100.nii.gz"
    assert output_name("dwi", {"bval": 1000.5}) == "synthetic_dwi_bval1000p5.nii.gz"
    assert set(SEQUENCES) == {"se", "spgr", "ir", "flair", "bssfp", "mprage", "dwi"}


def _drive(app, client, values, prefix, trigger):
    key = next(key for key in app.callback_map
               if key.startswith(f"..{prefix}") or key == prefix or key.startswith(prefix + "@"))
    spec = app.callback_map[key]

    def arguments(group):
        return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in spec[group]]

    outputs = ([{"id": o.component_id, "property": o.component_property} for o in spec["output"]]
               if isinstance(spec["output"], list) else {"id": key.split(".")[0], "property": key.split(".")[1]})
    response = client.post("/_dash-update-component", headers={"Host": "127.0.0.1"}, json={
        "output": key, "outputs": outputs, "inputs": arguments("inputs"),
        "state": arguments("state"), "changedPropIds": [trigger],
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    return response.json["response"]


def _z(heatmap):
    """Heatmap values, decoding Plotly's base64 typed-array form."""
    import base64

    z = heatmap["z"]
    if isinstance(z, dict):
        array = np.frombuffer(base64.b64decode(z["bdata"]), dtype=np.dtype(z["dtype"]))
        shape = [int(n) for n in str(z["shape"]).split(",")] if "shape" in z else [-1]
        return array.reshape(shape).astype(float)
    return np.asarray(z, dtype=float)


def test_workbench_tab_previews_live_opens_in_viewer_and_saves(maps, tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    paths, loaded = maps
    app = create_workbench(synthetic_maps={"t1": paths["t1"], "t2": paths["t2"]})
    client = app.server.test_client()
    values = {f"synthetic-{name}.value": value for name, value in {**paths, **PARAMS}.items()}
    values.update({"synthetic-sequence.value": "se", "synthetic-units.value": "ms",
                   "synthetic-view-mode.value": "ortho", "synthetic-plane.value": 2, "synthetic-layout.value": "row",
                   "synthetic-display.value": ["crosshairs", "orientation"],
                   **{f"synthetic-position-{axis}.value": 0.5 for axis in (0, 1, 2)}})

    shown = _drive(app, client, values, "synthetic-preview.figure", "synthetic-te.value")
    figure = shown["synthetic-preview"]["figure"]
    volume = eq.synthetic_se(loaded["t1"], loaded["t2"], loaded["m0"], 2000, 80).astype(np.float32)
    sagittal, coronal, axial = (trace for trace in figure["data"] if trace["type"] == "heatmap")
    np.testing.assert_allclose(_z(sagittal), volume[2, :, :].T, rtol=1e-5)
    np.testing.assert_allclose(_z(coronal), volume[:, 2, :].T, rtol=1e-5)
    np.testing.assert_allclose(_z(axial), volume[:, :, 1].T, rtol=1e-5)
    texts = {annotation["text"] for annotation in figure["layout"]["annotations"]}
    assert {"L", "R", "P", "A", "I", "S"} <= texts
    assert {"Sagittal · 3/4", "Coronal · 3/5", "Axial · 2/3"} <= texts
    # Crosshair drag and wheel (viewer_interaction.py) read this to map pointer -> voxel.
    assert figure["layout"]["meta"]["navigation"] == {
        "store": "synthetic-nav", "mode": "ortho", "voxel": [2, 2, 1], "shape": list(volume.shape),
        "spacing": [2.0, 2.0, 2.5], "crosshairs": True}
    assert figure["layout"]["dragmode"] is False

    values["synthetic-view-mode.value"] = "single"  # one plane, like the Viewer's single view
    single = _drive(app, client, values, "synthetic-preview.figure", "synthetic-view-mode.value")
    assert [t["type"] for t in single["synthetic-preview"]["figure"]["data"]] == ["heatmap"]
    np.testing.assert_allclose(_z(single["synthetic-preview"]["figure"]["data"][0]), volume[:, :, 1].T, rtol=1e-5)
    values["synthetic-plane.value"] = 1
    coronal_only = _drive(app, client, values, "synthetic-preview.figure", "synthetic-plane.value")
    np.testing.assert_allclose(_z(coronal_only["synthetic-preview"]["figure"]["data"][0]), volume[:, 2, :].T,
                               rtol=1e-5)
    values["synthetic-view-mode.value"] = "ortho"

    values["synthetic-te.value"] = 20  # a change re-renders without leaving the tab
    changed = _drive(app, client, values, "synthetic-preview.figure", "synthetic-te.value")
    assert not np.allclose(_z(changed["synthetic-preview"]["figure"]["data"][2]), _z(axial))

    opened = _drive(app, client, values, "synthetic-message.children@", "synthetic-generate.n_clicks")
    path = opened["viewer-files"]["data"]["opened"][0]
    assert path.endswith("synthetic_se_tr2000_te20.nii.gz") and opened["workspace-view"]["value"] == "viewer"

    target = tmp_path / "out" / "se.nii.gz"
    target.parent.mkdir()
    values["synthetic-save-path.value"] = str(target)
    saved = _drive(app, client, values, "synthetic-save-message.children", "synthetic-save.n_clicks")
    assert saved["synthetic-save-message"]["children"] == f"Saved {target.resolve()}."
    np.testing.assert_allclose(
        nib.load(target).get_fdata(),
        eq.synthetic_se(loaded["t1"], loaded["t2"], loaded["m0"], 2000, 20).astype(np.float32), rtol=1e-6)
    again = _drive(app, client, values, "synthetic-save-message.children", "synthetic-save.n_clicks")
    assert "Tick Overwrite" in again["synthetic-save-message"]["children"]

    values["synthetic-t2.value"] = None
    failed = _drive(app, client, values, "synthetic-preview.figure", "synthetic-t2.value")
    assert failed["synthetic-message"]["children"] == "Spin echo (SE) needs a T2 map."


def test_slider_and_number_box_stay_in_step(maps):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    app = create_workbench(synthetic_maps={})
    client = app.server.test_client()
    moved = _drive(app, client, {"synthetic-tr-slider.value": 1500, "synthetic-tr.value": 500},
                   "synthetic-tr-slider.value", "synthetic-tr-slider.value")
    assert moved == {"synthetic-tr": {"value": 1500}}
    typed = _drive(app, client, {"synthetic-tr-slider.value": 500, "synthetic-tr.value": 12000},
                   "synthetic-tr-slider.value", "synthetic-tr.value")
    assert typed == {"synthetic-tr-slider": {"value": 10000}}  # box keeps 12000
    echoed = _drive(app, client, {"synthetic-tr-slider.value": 10000, "synthetic-tr.value": 12000},
                    "synthetic-tr-slider.value", "synthetic-tr-slider.value")
    assert echoed == {}
    defaults = _drive(app, client, {"synthetic-sequence.value": "mprage"},
                      "synthetic-tr.value@", "synthetic-sequence.value")
    assert defaults["synthetic-tr"]["value"] == 2300 and defaults["synthetic-nread"]["value"] == 176


def test_viewer_command_opens_synthetic_tab(monkeypatch, maps):
    pytest.importorskip("dash")
    from typer.testing import CliRunner

    from qmri_neuropipe import tools
    from qmri_neuropipe.lib import workbench, workbench_desktop

    paths, _ = maps
    created, started = [], []
    monkeypatch.setattr(workbench, "create_workbench", lambda **kw: created.append(kw) or "APP")
    monkeypatch.setattr(workbench_desktop, "start_workbench", lambda app, port, **kw: started.append((app, port, kw)))
    result = CliRunner().invoke(tools.app, ["viewer", "--t1", paths["t1"], "--m0", paths["m0"], "--browser"])
    assert result.exit_code == 0, result.output
    assert created[0]["synthetic_maps"] == {"t1": paths["t1"], "m0": paths["m0"]}
    assert started[0][2]["title"] == "qNeuro Workbench"

    created.clear()
    result = CliRunner().invoke(tools.app, ["viewer", "--t1", "/missing/t1.nii.gz"])
    assert result.exit_code != 0 and not created


@pytest.mark.parametrize("name, expected", [
    ("sub-01_T1map.nii.gz", "t1"), ("sub-01_T2map.nii.gz", "t2"), ("sub-01_M0map.nii.gz", "m0"),
    ("sub-01_PD.nii.gz", "m0"), ("dti_MD.nii.gz", "adc"), ("sub-01_desc-ADC_dwimap.nii.gz", "adc"),
    ("brain.nii.gz", None),
])
def test_map_suggestion_from_file_name(name, expected):
    from qmri_neuropipe.lib.workbench_synthetic import suggest_map

    assert suggest_map(name) == expected


def test_browse_panel_lists_folder_and_loads_file_into_chosen_map(maps, tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    paths, _ = maps
    (tmp_path / "derivatives").mkdir()
    (tmp_path / "notes.txt").write_text("x")
    app = create_workbench(synthetic_maps={"t1": paths["t1"]})
    client = app.server.test_client()
    values = {"synthetic-folder.value": str(tmp_path)}

    listed = _drive(app, client, values, "synthetic-folder.value", "synthetic-folder-go.n_clicks")
    files = [option["label"] for option in listed["synthetic-browser-files"]["options"]]
    assert files == ["adc.nii.gz", "m0.nii.gz", "t1.nii.gz", "t2.nii.gz"]
    assert [option["label"] for option in listed["synthetic-subfolder"]["options"]] == ["derivatives"]

    values["synthetic-browser-files.value"] = paths["t2"]
    marked = _drive(app, client, values, "synthetic-use-t1.disabled", "synthetic-browser-files.value")
    assert marked["synthetic-use-t2"] == {"disabled": False, "className": "primary"}
    assert marked["synthetic-use-t1"] == {"disabled": False, "className": ""}

    loaded = _drive(app, client, values, "synthetic-t1.value", "synthetic-use-t2.n_clicks")
    assert loaded["synthetic-t2"]["value"] == paths["t2"]
    assert "synthetic-t1" not in loaded  # only the chosen box changes
    assert loaded["synthetic-folder-status"]["children"] == "t2.nii.gz → T2 map."


def test_desktop_window_adds_browse_buttons_to_map_fields():
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    app = create_workbench(desktop=True)
    pickers = {key for key in app.callback_map if key.startswith("synthetic-") and "@" in key}
    assert {f"synthetic-{name}.value" for name in ("t1", "t2", "m0", "adc", "save-path")} <= {
        key.split("@")[0] for key in pickers}


def _brute_force_mprage(t1, m0, tr, ti, fa, esp, n, cycles=60):
    ta, tb = ti - n * esp / 2, tr - (ti - n * esp / 2) - n * esp
    mz, angle = m0, np.radians(fa)
    for _ in range(cycles):
        mz = -mz
        mz = m0 - (m0 - mz) * np.exp(-ta / t1)
        for pulse in range(n):
            if pulse == n // 2:
                signal = mz * np.sin(angle)
            mz = m0 - (m0 - mz * np.cos(angle)) * np.exp(-esp / t1)
        mz = m0 - (m0 - mz) * np.exp(-tb / t1)
    return abs(signal)


def test_mprage_matches_pulse_by_pulse_simulation_and_gives_t1_contrast():
    t1 = np.array([830.0, 1330.0, 4000.0])  # WM, GM, CSF at 3 T (ms)
    signal = eq.synthetic_mprage(t1, np.full(3, 1000.0), 2300, 900, 9, 7, 176)
    expected = [_brute_force_mprage(value, 1000.0, 2300, 900, 9, 7, 176) for value in t1]
    np.testing.assert_allclose(signal, expected, rtol=1e-9)
    assert signal[0] > signal[1] > signal[2]  # WM brighter than GM brighter than CSF


def test_mprage_rejects_impossible_timing():
    with pytest.raises(ValueError, match="TI must be at least"):
        eq.synthetic_mprage(np.array([1000.0]), np.array([1.0]), 2300, 400, 9, 7, 176)
    with pytest.raises(ValueError, match="TR must be at least"):
        eq.synthetic_mprage(np.array([1000.0]), np.array([1.0]), 1500, 900, 9, 7, 176)


def test_ir_without_t2_ignores_t2_decay(maps):
    paths, loaded = maps
    image = synthesize("ir", {"t1": paths["t1"], "m0": paths["m0"]}, PARAMS)
    expected = eq.synthetic_ir(loaded["t1"], None, loaded["m0"], 2000, 80, 500)
    np.testing.assert_allclose(image.get_fdata(), expected.astype(np.float32), rtol=1e-6)
    with_t2 = synthesize("ir", paths, PARAMS).get_fdata()
    assert np.all(with_t2 <= image.get_fdata() + 1e-3)


def test_maps_in_seconds_are_detected_and_converted(tmp_path, maps):
    paths, loaded = maps
    seconds = tmp_path / "t1_seconds.nii.gz"
    nib.save(nib.Nifti1Image((loaded["t1"] / 1000).astype(np.float32), AFFINE), seconds)
    notes = []
    image = synthesize("spgr", {"t1": str(seconds), "m0": paths["m0"]}, PARAMS, notes=notes)
    reference = synthesize("spgr", {"t1": paths["t1"], "m0": paths["m0"]}, PARAMS, units="ms")
    np.testing.assert_allclose(image.get_fdata(), reference.get_fdata(), rtol=1e-4)
    assert notes == ["T1/T2 read in s (converted to ms)."]


def test_preview_planes_follow_viewer_orientation_for_any_storage_order(tmp_path):
    from qmri_neuropipe.lib.synthetic_mri import preview_slices

    t1 = np.random.default_rng(2).uniform(500, 2000, (4, 5, 6)).astype(np.float32)
    ras = tmp_path / "ras.nii.gz"
    nib.save(nib.Nifti1Image(t1, np.diag([2.0, 3.0, 4.0, 1.0])), ras)
    # The same head stored left-posterior first (LPS voxel order).
    lps_affine = np.diag([-2.0, -3.0, 4.0, 1.0])
    lps_affine[:3, 3] = [6.0, 12.0, 0.0]
    lps = tmp_path / "lps.nii.gz"
    nib.save(nib.Nifti1Image(t1[::-1, ::-1, :].copy(), lps_affine), lps)

    settings = {"tr": 20, "fa": 25}
    a = preview_slices("spgr", {"t1": str(ras)}, settings, units="ms")
    b = preview_slices("spgr", {"t1": str(lps)}, settings, units="ms")
    for one, two in zip(a.slices, b.slices, strict=True):
        np.testing.assert_allclose(one.image, two.image)
    assert a.spacings == b.spacings == (2.0, 3.0, 4.0) and a.aligned and b.aligned
    assert [item.axis for item in a.slices] == [0, 1, 2]


def test_logo_title_and_icons_are_served():
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    app = create_workbench()
    client = app.server.test_client()
    page = client.get("/").get_data(as_text=True)
    assert "<title>qNeuro Workbench</title>" in page and "favicon.ico" in page
    for asset in ("qneuro_logo.svg", "favicon.ico", "qneuro_icon.png"):
        assert client.get(f"/assets/{asset}").status_code == 200
    assert "qNeuro Viewer" in create_workbench(images=[]).title
