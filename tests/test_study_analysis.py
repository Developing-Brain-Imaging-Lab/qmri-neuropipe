import json
import shutil
import subprocess

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from qmri_neuropipe.examples.study_demo import make_example
from qmri_neuropipe.lib.dmri.tract_endpoints import orient_profile_bundle
from qmri_neuropipe.lib.study_analysis import (
    cohort_profile_script,
    cohort_visits,
    study_manifest,
    study_measurements,
    study_series,
    visit_ages,
)


def test_neurosett_manifest_keeps_missing_visits_and_flags_conflicting_ages(tmp_path):
    directory = make_example(tmp_path / "demo")
    rows = pd.read_csv(directory / "study-inputs.tsv", sep="\t")
    assert list(rows["status"]).count("included") == 6
    assert "missing derivative measurement" in rows.iloc[-1]["reason"]
    assert cohort_visits(None, directory / "cohort.tsv", participants="001", sessions="02") == [("001", "02")]
    duplicate = directory / "combined.csv"
    duplicate.write_text(
        "participant_id,session_id,form_1.scan_age,unrelated\n"
        "sub-001,ses-01,4,unused\n001,01,4.0,unused\n002,02,7,unused\n002,02,8,unused\n"
    )
    _, conflicts = visit_ages(duplicate, "form_1.scan_age")
    assert conflicts == {("002", "02")}
    frame = study_measurements(directory / "derivatives", "roi")
    measurement = study_series(directory / "derivatives", "roi")[0]["value"]
    result = study_manifest([("001", "01"), ("002", "02")], frame, measurement, "mean", duplicate, "form_1.scan_age")
    assert result[0]["age"] == 4
    assert result[1]["reason"] == "conflicting or invalid age"
    assert "unrelated" not in result[0]


def test_orient_bundle_and_accept_only_same_labeled_grid_of_nodes(tmp_path):
    masks = []
    for label, voxel in (("anterior", (0, 0, 0)), ("posterior", (3, 0, 0))):
        data = np.zeros((4, 2, 2), dtype=np.uint8)
        data[voxel] = 1
        path = tmp_path / f"{label}.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        masks.append({"mask": path, "label": label})
    forward = np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0]], dtype=np.float32)
    original = tmp_path / "bundle.tck"
    nib.streamlines.save(nib.streamlines.Tractogram([forward, forward[::-1], forward[:2]], affine_to_rasmm=np.eye(4)), str(original))
    destination = tmp_path / "oriented.tck"
    stats = orient_profile_bundle(original, destination, dict(zip(("start", "end"), masks, strict=False)))
    assert (stats["forward"], stats["reversed"], stats["excluded"]) == (1, 1, 1)
    assert all(np.array_equal(streamline, forward) for streamline in nib.streamlines.load(str(destination)).streamlines)

    def write_profile(sub, start, end):
        path = tmp_path / f"sub-{sub}_ses-01_desc-alongtractAligned_profiles.tsv"
        path.write_text("tract\tmetric\tnode\tmean\tmedian\tstd\nCST_L\tFA\t0\t0.46\t0.45\t0.01\n")
        path.with_suffix(".json").write_text(json.dumps({
            "NodeCount": 3, "EndpointOrientation": {"CST_L": {"start": start, "end": end}},
        }))

    write_profile("001", "anterior", "posterior")
    write_profile("002", "posterior", "anterior")
    frame = study_measurements(tmp_path, "profile")
    measurement = next(item["value"] for item in study_series(tmp_path, "profile")
                       if "anterior → posterior (3 nodes)" in item["label"])
    rows = study_manifest([("001", "01"), ("002", "01")], frame, measurement, "mean")
    assert rows[0]["status"] == "included" and rows[0]["node"] == 0
    assert rows[1]["reason"] == "different endpoint order or node count"
    if shutil.which("Rscript"):
        manifest = tmp_path / "profiles.tsv"
        pd.DataFrame(rows).to_csv(manifest, sep="\t", index=False, na_rep="n/a")
        script = tmp_path / "profiles.R"
        script.write_text(cohort_profile_script(manifest))
        subprocess.run(["Rscript", str(script)], cwd=tmp_path, check=True, timeout=12)
        assert (tmp_path / "cohort-profile.tsv").is_file()


@pytest.mark.skipif(not shutil.which("Rscript"), reason="R is unavailable")
def test_longitudinal_example_runs_from_exported_snapshot(tmp_path):
    directory = make_example(tmp_path / "example")
    subprocess.run(["Rscript", "longitudinal.R"], cwd=directory, check=True, timeout=12)
    assert (directory / "longitudinal.png").read_bytes().startswith(b"\x89PNG")
    summary = pd.read_csv(directory / "age-bin-summary.tsv", sep="\t")
    np.testing.assert_allclose(summary["mean"], [.043, .052, (.074 + .067) / 2, .109, .121])
    assert (summary["n_participants"] == [1, 1, 2, 1, 1]).all()


@pytest.mark.skipif(not all(shutil.which(cmd) for cmd in ("tckedit", "tckresample", "tcksample")),
                    reason="MRtrix tractography tools are unavailable")
def test_mrtrix_pipeline_publishes_aligned_profiles_and_preserves_bundle_summary(tmp_path):
    import logging

    from qmri_neuropipe.core.config import PipelineConfig
    from qmri_neuropipe.core.types import ImageFile
    from qmri_neuropipe.lib.dmri.tractography import TractSpecificAnalysisStep

    shape = (8, 3, 3)
    reference = tmp_path / "fa.nii.gz"
    values = np.broadcast_to(np.arange(shape[0], dtype=np.float32)[:, None, None], shape).copy()
    nib.save(nib.Nifti1Image(values, np.eye(4)), reference)
    masks = {}
    for label, x in (("start", 1), ("end", 6)):
        data = np.zeros(shape, dtype=np.uint8)
        data[x, 1, 1] = 1
        path = tmp_path / f"{label}.nii.gz"
        nib.save(nib.Nifti1Image(data, np.eye(4)), path)
        masks[label] = {"label": label, "mask": path}
    points = np.array([[x, 1, 1] for x in range(1, 7)], dtype=np.float32)
    source = tmp_path / "wholebrain.tck"
    nib.streamlines.save(nib.streamlines.Tractogram(
        [points, points[::-1], points[1:-1]], affine_to_rasmm=np.eye(4),
    ), str(source))
    context = {"current_image": ImageFile(img=reference, entities={"sub": "001", "ses": "01"}),
               "tractography": {"whole_brain": source}}
    step = TractSpecificAnalysisStep(
        PipelineConfig(output_dir=tmp_path), logging.getLogger(__name__), None,
        bundles=[{"name": "CST_L", "profile_endpoints": masks}],
        metrics=[{"DTI.FA": reference}], profiles={"enabled": True, "nodes": 3},
    )
    result = step.run(context, output_dir=tmp_path / "output")["tractography"]
    profile = pd.read_csv(result["aligned_profiles"], sep="\t")
    np.testing.assert_allclose(profile["mean"], [1, 3.5, 6])
    summary = pd.read_csv(result["statistics"], sep="\t")
    assert summary["n_streamlines"].iloc[0] == 3
    meta = json.loads(result["aligned_profiles"].with_suffix(".json").read_text())
    assert meta["EndpointOrientation"]["CST_L"]["excluded"] == 1


def test_workbench_study_reviews_snapshot_and_hands_it_to_analysis(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    demo = make_example(tmp_path / "demo")
    app = create_workbench()
    client = app.server.test_client()
    values = {
        "study-membership.value": str(demo / "cohort.tsv"), "study-ages.value": str(demo / "form1.tsv"),
        "study-root.value": str(demo / "derivatives"), "study-kind.value": "roi", "study-statistic.value": "mean",
        "study-age-unit.value": "months", "study-save-to.value": str(tmp_path / "reviewed.tsv"), "study-bin.value": 3,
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

    measures = invoke("study-measure", "study-load.n_clicks")
    values["study-measure.value"] = measures["study-measure"]["value"]
    ages = invoke("study-age-column", "study-load-ages.n_clicks")
    values["study-age-column.value"] = ages["study-age-column"]["value"]
    preview = invoke("study-snapshot", "study-review.n_clicks")
    values["study-snapshot.data"] = preview["study-snapshot"]["data"]
    assert "6 included · 1 excluded" in preview["study-status"]["children"]
    saved = invoke("study-tsv", "study-open.n_clicks")
    values["study-analysis.data"] = saved["study-analysis"]["data"]
    assert "Saved" in saved["study-save-status"]["children"]
    navigation = invoke("config.value", "study-analysis.data")
    assert navigation["workspace-view"]["value"] == "analysis"
    editor = invoke("analysis-editor.value", "study-analysis.data")
    assert "reviewed.tsv" in editor["analysis-editor"]["value"]
    assert editor["analysis-language"]["value"] == "r"
    assert (tmp_path / "reviewed.tsv").is_file()
