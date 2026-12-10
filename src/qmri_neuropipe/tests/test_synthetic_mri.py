"""Synthetic MRI from quantitative maps, and its Workbench tab."""

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib import synthetic as eq
from qmri_neuropipe.lib.synthetic_mri import DEFAULT_M0, SEQUENCES, output_name, synthesize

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


PARAMS = {"tr": 2000, "te": 80, "ti": 500, "fa": 15, "bval": 1000}


@pytest.mark.parametrize("sequence, expected", [
    ("se", lambda d: eq.synthetic_se(d["t1"], d["t2"], d["m0"], 2000, 80)),
    ("spgr", lambda d: eq.synthetic_spgr(d["t1"], d["m0"], 2000, 15)),
    ("ir", lambda d: eq.synthetic_ir(d["t1"], d["t2"], d["m0"], 2000, 80, 500)),
    ("flair", lambda d: eq.synthetic_flair(d["t1"], d["t2"], d["m0"], 2000, 80, 500)),
    ("bssfp", lambda d: eq.synthetic_ssfp(d["t1"], d["t2"], d["m0"], 2000, 15)),
    ("mprage", lambda d: eq.synthetic_mprage(d["t1"], d["m0"], 2000, 500, 15)),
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
    assert output_name("dwi", {"bval": 1000.5}) == "synthetic_dwi_bval1000p5.nii.gz"
    assert set(SEQUENCES) == {"se", "spgr", "ir", "flair", "bssfp", "mprage", "dwi"}


def _drive(app, client, values, prefix, trigger):
    key = next(key for key in app.callback_map if key.startswith(f"..{prefix}") or key == prefix)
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


def test_workbench_tab_generates_opens_in_viewer_and_saves(maps, tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    paths, loaded = maps
    app = create_workbench(synthetic_maps={"t1": paths["t1"], "t2": paths["t2"]})
    client = app.server.test_client()
    values = {f"synthetic-{name}.value": value for name, value in {**paths, **PARAMS}.items()}
    values["synthetic-sequence.value"] = "se"

    generated = _drive(app, client, values, "synthetic-message.children", "synthetic-generate.n_clicks")
    path = generated["synthetic-last"]["data"]
    assert path.endswith("synthetic_se_tr2000_te80.nii.gz")
    assert generated["viewer-files"]["data"] == {"paths": [path], "opened": [path], "target": "base"}
    assert generated["workspace-view"]["value"] == "viewer"
    np.testing.assert_allclose(
        nib.load(path).get_fdata(),
        eq.synthetic_se(loaded["t1"], loaded["t2"], loaded["m0"], 2000, 80).astype(np.float32), rtol=1e-6)

    target = tmp_path / "out" / "se.nii.gz"
    target.parent.mkdir()
    values.update({"synthetic-last.data": path, "synthetic-save-path.value": str(target)})
    saved = _drive(app, client, values, "synthetic-save-message.children", "synthetic-save.n_clicks")
    assert saved["synthetic-save-message"]["children"] == f"Saved {target.resolve()}."
    again = _drive(app, client, values, "synthetic-save-message.children", "synthetic-save.n_clicks")
    assert "Tick Overwrite" in again["synthetic-save-message"]["children"]

    values["synthetic-t2.value"] = None
    failed = _drive(app, client, values, "synthetic-message.children", "synthetic-generate.n_clicks")
    assert failed["synthetic-message"]["children"] == "Spin echo (SE) needs a T2 map."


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
