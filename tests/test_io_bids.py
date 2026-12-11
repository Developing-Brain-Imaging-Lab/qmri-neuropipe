import json
from pathlib import Path

from qmri_neuropipe.io.bids import (
    bids_find,
    ensure_derivative_description,
    ensure_model_map_description,
)


def test_bids_find_ignores_hidden_files_and_directories(tmp_path: Path):
    root = tmp_path / ".mounted-volume" / "bids"
    dwi_dir = root / "sub-01" / "dwi"
    dwi_dir.mkdir(parents=True)

    visible = dwi_dir / "sub-01_dwi.nii.gz"
    visible.touch()
    (dwi_dir / "._sub-01_dwi.nii.gz").touch()

    hidden_dir = root / ".staging" / "sub-02" / "dwi"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "sub-02_dwi.nii.gz").touch()

    found = bids_find(root, suffix="dwi", extension=".nii.gz")

    assert [entry["path"] for entry in found] == [visible]


def test_derivative_description_preserves_existing_metadata(tmp_path):
    bids_dir = tmp_path / "bids"
    output_dir = bids_dir / "derivatives" / "custom-pipeline"
    ensure_derivative_description(output_dir, bids_dir)
    description = output_dir / "dataset_description.json"
    metadata = json.loads(description.read_text())
    assert metadata["DatasetType"] == "derivative"
    assert metadata["GeneratedBy"][0]["Name"] == "custom-pipeline"

    metadata["Name"] = "Study derivatives"
    description.write_text(json.dumps(metadata))
    ensure_derivative_description(output_dir, bids_dir)
    assert json.loads(description.read_text()) == metadata


def test_model_map_sidecar_keeps_existing_units(tmp_path):
    path = tmp_path / "sub-01_model-MAPMRI_NG_PAR.nii.gz"
    path.touch()
    sidecar = tmp_path / "sub-01_model-MAPMRI_NG_PAR.json"

    ensure_model_map_description(path)
    assert json.loads(sidecar.read_text())["Description"] == "NG_PAR map estimated with MAPMRI."
    sidecar.write_text('{"Units": "1"}')
    ensure_model_map_description(path)
    assert json.loads(sidecar.read_text()) == {"Units": "1"}
