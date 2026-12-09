import json

import pandas as pd
import pytest

from qmri_neuropipe.lib.common.tracker import NeuroimagingTracker


def test_tracker_derivative_exports_bids_ids_and_column_metadata(tmp_path):
    tracker = NeuroimagingTracker(tmp_path / "tracker.xlsx", auto_save=False)
    source = pd.DataFrame({
        "Subject_ID": ["001", "sub-002"],
        "Session": ["01", "N/A"],
        "Study": ["StudyA", "StudyA"],
        "DWI_SNR": [5.2, None],
    })
    tracker._data["Quality_Metrics"] = source
    tracker._data["Subject_Metadata"] = pd.DataFrame({"Subject_ID": ["001"], "Scan_Date": ["2020-01-01"]})

    paths = tracker.export_cohort_tsvs()

    assert [path.name for path in paths] == ["desc-qualityMetrics_tracker.tsv"]
    assert paths[0].read_text().splitlines()[1:] == [
        "sub-001\tses-01\tStudyA\t5.2", "sub-002\tn/a\tStudyA\tn/a",
    ]
    metadata = json.loads(paths[0].with_suffix(".json").read_text())
    assert metadata["participant_id"]["Description"]
    assert metadata["DWI_SNR"]["Description"]
    assert tracker._data["Quality_Metrics"].equals(source)


def test_tracker_does_not_merge_distinct_bids_session_labels(tmp_path):
    path = tmp_path / "tracker.xlsx"
    tracker = NeuroimagingTracker(path, auto_save=False)
    tracker._ensure_row("Quality_Metrics", "001", "ses-01", "StudyA")
    tracker._ensure_row("Quality_Metrics", "001", "ses-1", "StudyA")
    tracker.save(force=True)

    reloaded = NeuroimagingTracker(path, auto_save=False)
    frame = reloaded._data["Quality_Metrics"]
    assert set(frame["Session"]) == {"01", "1"}
    assert set(frame["Subject_ID"]) == {"001"}


def test_tracker_leaves_another_writers_lock_and_temporary_file_in_place(tmp_path, monkeypatch):
    path = tmp_path / "tracker.xlsx"
    tracker = NeuroimagingTracker(path, auto_save=False)
    tracker._ensure_row("Quality_Metrics", "001", "ses-01", "StudyA")
    tracker.save(force=True)

    lock = path.with_suffix(".xlsx.lock")
    temporary = path.with_suffix(".xlsx.tmp")
    lock.write_text("other process")
    temporary.write_text("other process's workbook")
    monkeypatch.setattr(tracker, "_acquire_lock", lambda lock_path: False)
    monkeypatch.setattr(tracker, "export_cohort_tsvs", lambda: pytest.fail("TSV export without the lock"))
    monkeypatch.setattr(tracker, "export_cohort_csvs", lambda: pytest.fail("CSV export without the lock"))

    tracker.load()
    tracker.save(force=True)

    assert lock.read_text() == "other process"
    assert temporary.read_text() == "other process's workbook"
