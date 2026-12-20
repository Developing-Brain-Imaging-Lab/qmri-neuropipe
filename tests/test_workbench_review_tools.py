"""ROI statistics, viewer scenes, QC ratings, the run monitor and pyAFQ tracts in the Workbench."""

import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.lib.viewer_qc_rating import (
    find_rating,
    neighbour,
    read_ratings,
    save_rating,
)
from qmri_neuropipe.lib.viewer_roi_stats import (
    drawing_mask,
    label_regions,
    roi_rows,
    rows_tsv,
)
from qmri_neuropipe.lib.viewer_scenes import load_scene, save_scene
from qmri_neuropipe.lib.viewer_tracts import (
    bundle_name,
    find_afq_outputs,
    profile_series,
    read_profiles,
)
from qmri_neuropipe.lib.workbench_discovery import participant_path
from qmri_neuropipe.lib.workbench_jobs import FAILED, FINISHED, Job
from qmri_neuropipe.lib.workbench_monitor import (
    parse_steps,
    participant_progress,
    rerun_command,
)


def _save(path, data, affine=None):
    nib.save(nib.Nifti1Image(np.asarray(data), np.eye(4) if affine is None else affine), path)
    return str(path)


# --------------------------------------------------------------------------- #
# ROI statistics                                                              #
# --------------------------------------------------------------------------- #

def test_drawing_mask_is_returned_on_the_displayed_grid(tmp_path):
    # LAS storage: the display grid flips the first axis.
    affine = np.diag([-2.0, 2.0, 2.0, 1.0])
    base = _save(tmp_path / "base.nii.gz", np.zeros((4, 3, 2), dtype=np.float32), affine)
    drawing = np.zeros((4, 3, 2), dtype=np.uint8)
    drawing[0, 1, 1] = 3
    payload = nib.Nifti1Image(drawing, affine).to_bytes()

    mask = drawing_mask(gzip.compress(payload), base, compressed=True)

    assert mask.shape == (4, 3, 2)
    assert mask[3, 1, 1] == 3 and np.count_nonzero(mask) == 1
    with pytest.raises(ValueError, match="does not match"):
        drawing_mask(nib.Nifti1Image(np.zeros((2, 2, 2), np.uint8), np.eye(4)).to_bytes(), base)


def test_roi_rows_split_labels_and_ignore_nonfinite_values():
    labels = np.array([[1, 1, 2, 0]])
    data = np.array([[1.0, 3.0, np.nan, 9.0]])
    rows = roi_rows(label_regions(labels), [("FA", data)], voxel_volume=8.0)

    assert [(row.roi, row.voxels, row.volume) for row in rows] == [("ROI 1", 2, 16.0), ("ROI 2", 1, 8.0)]
    assert rows[0].mean == 2.0 and rows[0].median == 2.0 and rows[0].minimum == 1.0 and rows[0].maximum == 3.0
    assert np.isnan(rows[1].mean)
    assert rows_tsv(rows).splitlines()[1].split("\t")[:5] == ["ROI 1", "FA", "2", "16", "2"]
    assert [name for name, _ in label_regions(labels != 0)] == ["ROI"]


def test_drawn_roi_statistics_through_the_workbench(tmp_path):
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    data = np.arange(27, dtype=np.float32).reshape(3, 3, 3)
    base = _save(tmp_path / "sub-01_T1w.nii.gz", data)
    overlay = _save(tmp_path / "sub-01_desc-FA.nii.gz", data / 10)
    drawing = np.zeros((3, 3, 3), dtype=np.uint8)
    drawing[0, 0, :2] = 1  # values 0 and 1
    client = create_workbench().server.test_client()
    posted = client.post("/viewer/roi-mask", data=gzip.compress(nib.Nifti1Image(drawing, np.eye(4)).to_bytes()),
                         headers={"X-Qneuro-Base": base, "X-Qneuro-Gzip": "1"})
    assert posted.status_code == 200, posted.json
    assert posted.json["voxels"] == 2

    response = client.post("/_dash-update-component", json={
        "output": "..roi-stats-table.children...roi-stats-status.children..",
        "outputs": [{"id": "roi-stats-table", "property": "children"},
                    {"id": "roi-stats-status", "property": "children"}],
        "inputs": [{"id": key, "property": prop, "value": value} for key, prop, value in (
            ("roi-drawn", "data", {"token": posted.json["token"]}), ("roi-stats-source", "value", "drawn"),
            ("base", "value", base), ("volume", "value", 0), ("overlay", "value", [overlay]),
            ("overlay-settings", "data", {overlay: {"visible": False}}), ("bottom-tab", "value", "roi"))],
        "changedPropIds": ["roi-drawn.data"],
    })
    assert response.status_code == 200, response.get_data(as_text=True)
    table = json.dumps(response.json["response"]["roi-stats-table"]["children"])
    assert "Base \\u00b7 frame 0" in table and "desc-FA" in table
    assert '"0.5"' in table and '"0.05"' in table  # Base mean 0.5; hidden overlays still get statistics.


# --------------------------------------------------------------------------- #
# Scenes                                                                      #
# --------------------------------------------------------------------------- #

def test_scene_round_trip_follows_a_moved_study_folder(tmp_path):
    study = tmp_path / "study"
    study.mkdir()
    base = _save(study / "sub-01_T1w.nii.gz", np.zeros((2, 2, 2)))
    overlay = _save(study / "sub-01_desc-FA.nii.gz", np.zeros((2, 2, 2)))
    state = {"base": base, "overlay": [overlay], "overlay-focus": overlay, "volume": 0,
             "slice-x": 10, "slice-y": 20, "slice-z": 30, "overlay-settings": {overlay: {"palette": "Hot",
                                                                                         "modulate": base}},
             "base-palette": "Gray", "base-min": 1.5, "view-mode": "lightbox", "viewer-linked": ["linked"]}
    saved = save_scene(study / "view", state)
    assert saved.endswith("view.qneuro-scene.json")
    with pytest.raises(FileExistsError):
        save_scene(study / "view", state)

    moved = tmp_path / "moved"
    study.rename(moved)
    scene, missing = load_scene(moved / "view.qneuro-scene.json")

    assert missing == []
    assert scene["base"] == str((moved / "sub-01_T1w.nii.gz").resolve())
    assert scene["overlays"] == [str((moved / "sub-01_desc-FA.nii.gz").resolve())]
    assert scene["focus"] == scene["overlays"][0]
    assert scene["overlay_settings"][scene["overlays"][0]] == {"palette": "Hot", "modulate": scene["base"]}
    assert scene["cursor"] == [10, 20, 30]
    assert scene["view"]["view-mode"] == "lightbox" and scene["view"]["viewer-linked"] == ["linked"]
    assert scene["base_display"]["base-min"] == 1.5


def test_scene_reports_missing_overlays_and_rejects_other_json(tmp_path):
    base = _save(tmp_path / "base.nii.gz", np.zeros((2, 2, 2)))
    gone = tmp_path / "gone.nii.gz"
    path = save_scene(tmp_path / "s.json", {"base": base, "overlay": [str(gone)]})
    scene, missing = load_scene(path)
    assert scene["overlays"] == [] and missing == [str(gone.resolve())]
    other = tmp_path / "other.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="not a qNeuro viewer scene"):
        load_scene(other)


# --------------------------------------------------------------------------- #
# QC ratings and participant browsing                                         #
# --------------------------------------------------------------------------- #

def test_qc_ratings_keep_one_row_per_reviewer(tmp_path):
    save_rating(tmp_path, "01", "02", "check", reviewer="Ann", notes="motion\n at end")
    save_rating(tmp_path, "01", "02", "pass", reviewer="Ann")
    save_rating(tmp_path, "01", "02", "fail", reviewer="Bo")
    save_rating(tmp_path, "03", None, "pass", reviewer="Ann")

    rows = read_ratings(tmp_path)
    assert [(row["participant_id"], row["session_id"], row["reviewer"], row["rating"]) for row in rows] == [
        ("sub-01", "ses-02", "Ann", "pass"), ("sub-01", "ses-02", "Bo", "fail"), ("sub-03", "n/a", "Ann", "pass")]
    assert find_rating(rows, "01", "02", "Ann")["rating"] == "pass"
    assert find_rating(rows, "01", "02", "Cy")["reviewer"] in {"Ann", "Bo"}
    assert (tmp_path / "qc" / "qneuro_qc_ratings.json").is_file()
    with pytest.raises(ValueError, match="reviewer"):
        save_rating(tmp_path, "01", None, "pass", reviewer=" ")
    options = [{"value": value} for value in ("01/", "02/", "03/")]
    assert neighbour(options, "02/", 1) == "03/" and neighbour(options, "03/", 1) == "03/"
    assert neighbour(options, "01/", -1) == "01/" and neighbour(options, None, 1) == "01/"


def test_participant_path_maps_bids_labels_in_folders_and_names(tmp_path):
    def make(subject, session):
        path = tmp_path / f"sub-{subject}" / f"ses-{session}" / "dwi" / f"sub-{subject}_ses-{session}_desc-FA.nii.gz"
        path.parent.mkdir(parents=True)
        path.touch()
        return path

    first, second = make("01", "02"), make("07", "01")
    assert participant_path(first, "07", "01") == str(second)
    assert participant_path(first, "08", "01") is None
    assert participant_path(first, "07", None) is None


# --------------------------------------------------------------------------- #
# Run monitor                                                                 #
# --------------------------------------------------------------------------- #

LOG = """qneuro run --participant-label 01
2026-12-20 10:00:00 - INFO - Starting DenoisingStep
2026-12-20 10:01:00 - INFO - DenoisingStep completed successfully in 60.2s
2026-12-20 10:01:00 - INFO - Starting EddyCorrectionStep
2026-12-20 10:02:00 - ERROR - EddyCorrectionStep processing failed: eddy exited with code 1
"""


def test_parse_steps_reads_states_durations_and_errors():
    steps = parse_steps(LOG + "2026 - INFO - Starting BrainMaskingStep\n", job_state=FAILED)
    assert [(step.name, step.state) for step in steps] == [
        ("DenoisingStep", "done"), ("EddyCorrectionStep", "failed"), ("BrainMaskingStep", "stopped")]
    assert steps[0].seconds == 60.2 and steps[1].error == "eddy exited with code 1"
    assert steps[1].label == "Eddy Correction" and steps[1].rerun_name == "eddycorrection"
    assert parse_steps("Starting DenoisingStep\n", job_state="running")[0].state == "running"


def _job(tmp_path, job_id, subject, state, log, created):
    job = Job(id=job_id, command=["qneuro", "run", "--participant-label", subject, "--dry-run"], dry_run=False,
              subject=subject, session=None, history_dir=str(tmp_path), stem=job_id, state=state, created_at=created)
    job.log_path.write_text(log)
    return job


def test_progress_uses_the_last_finished_run_and_reruns_from_a_step(tmp_path):
    finished = _job(tmp_path, "a", "02", FINISHED, LOG.replace("processing failed: eddy exited with code 1",
                                                               "completed successfully in 5s")
                    + "Starting BrainMaskingStep\nBrainMaskingStep completed successfully in 1s\n", "2026-12-20T09")
    failed = _job(tmp_path, "b", "01", FAILED, LOG, "2026-12-20T10")
    older = _job(tmp_path, "c", "01", FINISHED, "", "2026-12-20T08")

    rows = participant_progress([failed, finished, older])
    assert [row.job.id for row in rows] == ["b", "a"]
    assert rows[0].expected == 3 and rows[0].done == 1 and rows[0].failed.name == "EddyCorrectionStep"
    assert round(rows[0].percent) == 33 and rows[1].percent == 100

    command = rerun_command(Job(**{**failed.__dict__, "command": [*failed.command, "--rerun-from-step", "x"]}),
                            "eddycorrection")
    assert command == ["qneuro", "run", "--participant-label", "01", "--rerun-from-step", "eddycorrection"]
    with pytest.raises(ValueError):
        rerun_command(failed, "bad step")


# --------------------------------------------------------------------------- #
# pyAFQ bundles and profiles                                                  #
# --------------------------------------------------------------------------- #

def test_pyafq_outputs_are_found_and_profiles_plotted(tmp_path):
    afq = tmp_path / "sub-01" / "ses-01" / "dwi" / "PyAFQ"
    (afq / "bundles").mkdir(parents=True)
    for name in ("ARCL", "CSTR"):
        (afq / "bundles" / f"sub-01_ses-01_coordsys-RASMM_desc-{name}_tractography.trk").touch()
    (afq / "sub-01_ses-01_desc-wholebrain_tractography.trk").touch()
    (tmp_path / "sub-01" / "ses-01" / "dwi" / "other.trk").touch()  # Not pyAFQ.
    profiles = afq / "sub-01_ses-01_desc-profiles_tractography.csv"
    profiles.write_text("Unnamed: 0,tractID,nodeID,dti_fa,dti_md\n" + "".join(
        f"{i},{tract},{node},{0.1 * node + offset},{1}\n"
        for i, (tract, offset) in enumerate((("ARC_L", 0), ("CST_R", 1))) for node in range(3)))

    found = find_afq_outputs([tmp_path], "01", "01")
    assert [bundle["name"] for bundle in found["bundles"]] == ["ARCL", "CSTR"]
    assert found["profiles"] == [str(profiles)]
    assert bundle_name("ARC_L.trk") == "ARC_L"

    table, metrics = read_profiles(profiles)
    assert metrics == ["dti_fa", "dti_md"]
    series = profile_series(table, "dti_fa", {"arcl"})
    assert len(series) == 1 and series[0][0] == "ARC_L"
    assert np.allclose(series[0][2], [0, .1, .2]) and series[0][3] is None

    group = tmp_path / "group.csv"
    group.write_text("subjectID,tractID,nodeID,dti_fa\n" + "".join(
        f"{subject},ARC_L,{node},{value}\n" for subject, value in (("sub-01", 1.0), ("02", 3.0)) for node in range(2)))
    table, _ = read_profiles(group)
    (_, nodes, own, mean, sd, _), = profile_series(table, "dti_fa", set(), subject="01")
    assert np.allclose(own, [1, 1]) and np.allclose(mean, [2, 2]) and np.all(sd > 0)
    with pytest.raises(ValueError, match="No pyAFQ"):
        find_afq_outputs([tmp_path], "09", None)


def test_review_tool_layout_ids_are_present():
    pytest.importorskip("dash")
    from qmri_neuropipe.lib.workbench import create_workbench

    text = json.dumps(create_workbench().layout.to_plotly_json(), default=lambda item: item.to_plotly_json())
    for key in ("roi-stats-table", "scene-save", "qc-rate-save-next", "monitor-rerun", "tract-find", "viewer-linked",
                "nv-linked"):
        assert f'"{key}"' in text, key
    assert Path(__file__).exists()
