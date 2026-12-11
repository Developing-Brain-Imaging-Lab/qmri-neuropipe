import json
import os
from pathlib import Path
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.examples.tbss_demo import make_example
from qmri_neuropipe.lib.group_analysis import make_plan, run_group_plan
from qmri_neuropipe.lib.tbss import COMMANDS, plan_tbss, run_tbss
from qmri_neuropipe.lib.workbench_group import group_views


def test_neurosett_cohort_resolves_unique_native_fa(tmp_path):
    root, plan = make_example(tmp_path / "demo")
    assert [row["participant_id"] for row in plan["rows"]] == ["sub-001", "sub-002"]
    assert plan["threshold"] == .15
    assert plan["target"]["path"] == str(root / "target_FA.nii.gz")
    opts = {"derivatives": root / "derivatives", "cohort": root / "cohort.tsv",
            "target": root / "target_FA.nii.gz", "fnirt_config": root / "synthetic-fnirt.cnf"}
    with pytest.raises(ValueError, match="search-rule mask"):
        plan_tbss(**opts)
    native = Path(plan["rows"][0]["image"]["path"])
    shutil.copyfile(native, native.with_name("sub-001_ses-01_space-MNI_FA.nii.gz"))
    assert len(plan_tbss(**opts, search_mask=root / "search-rule-mask.nii.gz")["rows"]) == 2
    shutil.copyfile(native, native.with_name("sub-001_ses-01_run-02_FA.nii.gz"))
    with pytest.raises(ValueError, match="2 matching native FA"):
        plan_tbss(**opts, search_mask=root / "search-rule-mask.nii.gz")


@pytest.mark.skipif(not all(shutil.which(name) for name in (*COMMANDS, "randomise")), reason="FSL is unavailable")
def test_custom_grid_tbss_to_corrected_result(tmp_path):
    root, plan = make_example(tmp_path / "demo")
    prep = root / "tbss-preparation"
    run_tbss(plan, prep)
    projected = nib.load(prep / "all_FA_skeletonised.nii.gz")
    np.testing.assert_array_equal(projected.affine, np.eye(4))
    assert projected.shape == (32, 32, 32, 2)
    manifest = prep / "projected-images.tsv"
    mask = prep / "mean_FA_skeleton_mask.nii.gz"
    inference = make_plan("tbss", manifest, mask, permutations=8)
    assert [row["participant_id"] for row in inference["rows"]] == ["sub-001", "sub-002"]
    for index, row in enumerate(inference["rows"]):
        np.testing.assert_array_equal(nib.load(row["image"]["path"]).get_fdata(), projected.get_fdata()[..., index])
    run_group_plan(inference, root / "group-analysis")
    assert (root / "group-analysis" / "group_tfce_corrp_tstat1.nii.gz").is_file()
    assert len(group_views(root)) == 5
    assert group_views(root)[3][1] == prep / "mean_FA.nii.gz"
    commands = json.loads((prep / "commands.json").read_text())
    assert sum(Path(command[0]).name == "fnirt" for command in commands) == 2

    fsldir = os.environ.get("FSLDIR")
    stock = Path(fsldir) / "bin" / "tbss_4_prestats" if fsldir else None
    if stock and stock.is_file():
        # The stock script fixes the rule-mask pathname. Supply the same
        # phantom grid through a temporary FSLDIR without changing local FSL.
        reference = tmp_path / "reference"
        stats = reference / "stats"
        stats.mkdir(parents=True)
        support = tmp_path / "fsl-support"
        standard = support / "data" / "standard"
        standard.mkdir(parents=True)
        (support / "bin").symlink_to(stock.parent, target_is_directory=True)
        shutil.copyfile(root / "search-rule-mask.nii.gz", standard / "LowerCingulum_1mm.nii.gz")
        for name in ("all_FA", "mean_FA", "mean_FA_mask", "mean_FA_skeleton"):
            shutil.copyfile(prep / f"{name}.nii.gz", stats / f"{name}.nii.gz")
        subprocess.run([str(stock), str(plan["threshold"])], cwd=reference,
                       env={**os.environ, "FSLDIR": str(support), "FSLOUTPUTTYPE": "NIFTI_GZ"},
                       check=True, timeout=30)
        np.testing.assert_array_equal(nib.load(stats / "all_FA_skeletonised.nii.gz").get_fdata(),
                                      projected.get_fdata())


def test_workbench_tbss_preparation_opens_analysis_and_viewer(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    root, _ = make_example(tmp_path / "demo")
    app = create_workbench()
    client = app.server.test_client()
    values = {
        "group-cohort.value": str(root / "cohort.tsv"), "tbss-derivatives.value": str(root / "derivatives"),
        "tbss-pattern.value": "*_FA.nii*", "tbss-template.value": str(root / "target_FA.nii.gz"),
        "tbss-search.value": str(root / "search-rule-mask.nii.gz"), "tbss-config.value": str(root / "synthetic-fnirt.cnf"),
        "tbss-threshold.value": .15, "tbss-destination.value": str(root / "workbench-plan.json"),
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

    plan = invoke("tbss-plan", "tbss-review.n_clicks")
    values["tbss-plan.data"] = plan["tbss-plan"]["data"]
    handoff = invoke("group-analysis", "tbss-open.n_clicks")
    values["group-analysis.data"] = handoff["group-analysis"]["data"]
    assert "run_tbss(" in invoke("analysis-editor", "group-analysis.data")["analysis-editor"]["value"]

    prep = root / "tbss-preparation"
    prep.mkdir()
    mean, mask = prep / "mean_FA.nii.gz", prep / "mean_FA_skeleton_mask.nii.gz"
    for path in (mean, mask):
        shutil.copyfile(root / "target_FA.nii.gz", path)
    (prep / "projected-images.tsv").touch()
    values["analysis-directory.data"] = str(root)
    picker = invoke("group-qc-image", "group-find-qc.n_clicks")
    values["group-qc-image.value"] = picker["group-qc-image"]["value"]
    opened = invoke("group-viewer", "group-view-result.n_clicks")
    values["group-viewer.data"] = opened["group-viewer"]["data"]
    navigation = invoke("config.value", "group-viewer.data")
    assert navigation["workspace-view"]["value"] == "viewer"
    layers = invoke("base.options", "group-viewer.data")
    assert layers["overlay"]["value"] == [str(mask)]
    assert layers["base"]["value"] == str(mean)
    inputs = invoke("group-viewer", "tbss-use.n_clicks")
    assert inputs["group-images"]["value"] == str(prep / "projected-images.tsv")
    assert inputs["group-mask"]["value"] == str(mask)
