"""Derivative dataset_description.json: code URL, container and version refresh."""

import json

import pytest

from qmri_neuropipe import __version__
from qmri_neuropipe.io.bids import CODE_URL, ensure_derivative_description

ENV_NAMES = (
    "QMRI_CONTAINER_IMAGE",
    "QMRI_CONTAINER_SHA256",
    "APPTAINER_CONTAINER",
    "SINGULARITY_CONTAINER",
)


@pytest.fixture(autouse=True)
def _no_container(monkeypatch):
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)


def _paths(tmp_path):
    bids_dir = tmp_path / "bids"
    output_dir = bids_dir / "derivatives" / "qmri-neuropipe"
    return bids_dir, output_dir, output_dir / "dataset_description.json"


def _entry(description):
    return json.loads(description.read_text())["GeneratedBy"][0]


def test_new_description_records_code_url_without_container(tmp_path):
    bids_dir, output_dir, description = _paths(tmp_path)
    ensure_derivative_description(output_dir, bids_dir)
    entry = _entry(description)
    assert entry["Version"] == __version__
    assert entry["CodeURL"] == CODE_URL
    assert "Container" not in entry


def test_new_description_records_container(tmp_path, monkeypatch):
    monkeypatch.setenv("QMRI_CONTAINER_IMAGE", "/images/qmri.sif")
    monkeypatch.setenv("QMRI_CONTAINER_SHA256", "ab" * 32)
    bids_dir, output_dir, description = _paths(tmp_path)
    ensure_derivative_description(output_dir, bids_dir)
    assert _entry(description)["Container"] == {
        "Type": "apptainer",
        "URI": "/images/qmri.sif",
        "Tag": "sha256:" + "ab" * 32,
    }


def test_stale_version_is_refreshed_and_user_fields_kept(tmp_path):
    bids_dir, output_dir, description = _paths(tmp_path)
    ensure_derivative_description(output_dir, bids_dir)
    metadata = json.loads(description.read_text())
    metadata["Name"] = "Study derivatives"
    metadata["GeneratedBy"][0]["Version"] = "0.0.1"
    metadata["GeneratedBy"].append({"Name": "fmriprep", "Version": "24.0"})
    description.write_text(json.dumps(metadata))

    ensure_derivative_description(output_dir, bids_dir)

    refreshed = json.loads(description.read_text())
    assert refreshed["Name"] == "Study derivatives"
    assert refreshed["GeneratedBy"][0]["Version"] == __version__
    assert refreshed["GeneratedBy"][1] == {"Name": "fmriprep", "Version": "24.0"}


def test_stale_container_is_removed_outside_container(tmp_path, monkeypatch):
    monkeypatch.setenv("QMRI_CONTAINER_IMAGE", "/images/qmri.sif")
    bids_dir, output_dir, description = _paths(tmp_path)
    ensure_derivative_description(output_dir, bids_dir)
    assert "Container" in _entry(description)
    monkeypatch.delenv("QMRI_CONTAINER_IMAGE")
    ensure_derivative_description(output_dir, bids_dir)
    assert "Container" not in _entry(description)


def test_current_description_is_not_rewritten(tmp_path):
    bids_dir, output_dir, description = _paths(tmp_path)
    ensure_derivative_description(output_dir, bids_dir)
    before = description.stat().st_mtime_ns
    ensure_derivative_description(output_dir, bids_dir)
    assert description.stat().st_mtime_ns == before


def test_foreign_or_unreadable_description_left_alone(tmp_path):
    bids_dir, output_dir, description = _paths(tmp_path)
    output_dir.mkdir(parents=True)
    foreign = {"Name": "x", "GeneratedBy": [{"Name": "other", "Version": "1"}]}
    description.write_text(json.dumps(foreign))
    ensure_derivative_description(output_dir, bids_dir)
    assert json.loads(description.read_text()) == foreign

    description.write_text("{not json")
    ensure_derivative_description(output_dir, bids_dir)
    assert description.read_text() == "{not json"
