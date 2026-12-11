import json
import shutil

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib.group_analysis import make_plan, run_group_plan


def group_inputs(tmp_path):
    shape = (7, 7, 7)
    mask = tmp_path / "mask.nii.gz"
    inside = np.zeros(shape, dtype=np.uint8)
    inside[1:-1, 1:-1, 1:-1] = 1
    nib.save(nib.Nifti1Image(inside, np.eye(4)), mask)
    manifest = tmp_path / "images.tsv"
    rows = ["participant_id\tsession_id\timage"]
    rng = np.random.default_rng(42)
    for sub in (3, 1, 6, 2, 4, 5):
        path = tmp_path / f"sub-{sub:03d}_FA.nii.gz"
        data = rng.normal(loc=sub / 10, scale=.03, size=shape).astype(np.float32)
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        rows.append(f"sub-{sub:03d}\tses-01\t{path.name}")
    manifest.write_text("\n".join(rows) + "\n")
    clinical = tmp_path / "phenotype.tsv"
    clinical.write_text(
        "participant_id\tsession_id\tgroup\tages\n"
        "sub-006\tses-01\tcase\t20\nsub-005\tses-01\tcase\t18\nsub-004\tses-01\tcase\t16\n"
        "sub-001\tses-01\tcontrol\t12\nsub-002\tses-01\tcontrol\t17\nsub-003\tses-01\tcontrol\t21\n"
    )
    return manifest, mask, clinical


def test_design_tracks_manifest_order_and_rejects_repeated_participants(tmp_path):
    manifest, mask, clinical = group_inputs(tmp_path)
    plan = make_plan("tbss", manifest, mask, phenotypes=clinical, group="group", reference="control",
                     comparison="case", covariates="ages")
    assert [row["participant_id"] for row in plan["rows"]] == [
        "sub-003", "sub-001", "sub-006", "sub-002", "sub-004", "sub-005",
    ]
    assert plan["contrast_name"] == "case > control"
    np.testing.assert_array_equal(np.asarray(plan["design"])[:, 1], [0, 0, 1, 0, 1, 1])
    assert abs(np.asarray(plan["design"])[:, 2].mean()) < 1e-10
    assert plan["contrast"] == [0, 1, 0]
    assert plan["tfce"] == "2d"
    manifest.write_text(manifest.read_text() + "sub-003\tses-02\tsub-003_FA.nii.gz\n")
    with pytest.raises(ValueError, match="one visit"):
        make_plan("tbss", manifest, mask)
    with pytest.raises(ValueError, match="TFCE"):
        make_plan("gbss", manifest, mask)


@pytest.mark.skipif(shutil.which("randomise") is None, reason="FSL randomise is unavailable")
@pytest.mark.parametrize("method", ["tbss", "vbm"])
def test_runs_real_fsl_randomise_and_preserves_volume_order(tmp_path, method):
    manifest, mask, clinical = group_inputs(tmp_path)
    kwargs = {"phenotypes": clinical, "group": "group", "reference": "control", "comparison": "case"} if method == "tbss" else {}
    plan = make_plan(method, manifest, mask, permutations=16, **kwargs)
    output = tmp_path / "results"
    run_group_plan(plan, output)
    actual = nib.load(output / "all_images.nii.gz").get_fdata()
    assert actual.shape == (7, 7, 7, 6)
    assert actual[0, 0, 0, 0] == 0.0
    for index, row in enumerate(plan["rows"]):
        image = nib.load(row["image"]["path"]).get_fdata()
        np.testing.assert_array_equal(actual[1:-1, 1:-1, 1:-1, index], image[1:-1, 1:-1, 1:-1])
    assert (output / "group_tfce_corrp_tstat1.nii.gz").is_file()
    assert ("--T2" if method == "tbss" else "-T") in json.loads((output / "command.json").read_text())


def test_group_review_and_analysis_handoff(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    manifest, mask, _ = group_inputs(tmp_path)
    app = create_workbench()
    client = app.server.test_client()
    plan_path = tmp_path / "plan.json"
    values = {
        "group-method.value": "gbss", "group-images.value": str(manifest), "group-mask.value": str(mask),
        "group-tfce.value": "2d", "group-permutations.value": 8, "group-destination.value": str(plan_path),
    }

    def invoke(prefix, trigger):
        key = next(key for key in app.callback_map if key.startswith(f"..{prefix}"))
        callback = app.callback_map[key]

        def arguments(group):
            return [{**item, "value": values.get(f"{item['id']}.{item['property']}")} for item in callback[group]]

        result = client.post("/_dash-update-component", json={
            "output": key,
            "outputs": [{"id": item.component_id, "property": item.component_property} for item in callback["output"]],
            "inputs": arguments("inputs"), "state": arguments("state"), "changedPropIds": [trigger],
        })
        assert result.status_code == 200, result.get_data(as_text=True)
        return result.json["response"]

    reviewed = invoke("group-plan", "group-review.n_clicks")
    assert "6 participants" in reviewed["group-review-status"]["children"]
    values["group-plan.data"] = reviewed["group-plan"]["data"]
    saved = invoke("group-analysis", "group-open.n_clicks")
    values["group-analysis.data"] = saved["group-analysis"]["data"]
    assert json.loads(plan_path.read_text()) == values["group-plan.data"]
    assert invoke("config.value", "group-analysis.data")["workspace-view"]["value"] == "analysis"
    editor = invoke("analysis-editor.value", "group-analysis.data")
    assert editor["analysis-language"]["value"] == "python"
    assert str(plan_path) in editor["analysis-editor"]["value"]
