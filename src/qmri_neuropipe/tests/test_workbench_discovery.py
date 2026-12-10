"""Shared participant/session file discovery for Workbench pages."""

from qmri_neuropipe.lib.workbench_discovery import session_file_options, session_files


def _touch(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("x")


def test_finds_files_for_one_session_sorted_and_skips_hidden(tmp_path):
    root = tmp_path / "derivatives"
    session = root / "sub-01" / "ses-02"
    for name in ("dwi/b.nii.gz", "dwi/a.nii.gz", "anat/T1w.nii.gz", ".cache/x.nii.gz", "dwi/.tmp.nii.gz"):
        _touch(session / name)
    _touch(root / "sub-01" / "ses-03" / "dwi" / "other.nii.gz")
    found = session_files(root, "01", "02", "*.nii.gz")
    assert [str(p.relative_to(session)) for p in found] == ["anat/T1w.nii.gz", "dwi/a.nii.gz", "dwi/b.nii.gz"]


def test_patterns_predicates_labels_and_missing_roots(tmp_path):
    deriv, models = tmp_path / "deriv", tmp_path / "models"
    _touch(deriv / "sub-01" / "x_desc-tractometry_stats.tsv")
    _touch(models / "sub-01" / "y_desc-alongtract_profiles.tsv")
    _touch(models / "sub-01" / "mesh.stl")
    options = session_file_options(
        (("Derivatives", deriv), ("Models", models), ("Work", None), ("Missing", tmp_path / "nope")),
        "01", None, ("*_desc-alongtract*_profiles.tsv", "*_desc-tractometry_stats.tsv"))
    assert [o["label"] for o in options] == [
        "Derivatives · x_desc-tractometry_stats.tsv", "Models · y_desc-alongtract_profiles.tsv"]
    meshes = session_file_options((("Models", models),), "01", None, lambda p: p.suffix == ".stl")
    assert meshes == [{"label": "Models · mesh.stl", "value": str((models / "sub-01" / "mesh.stl").resolve())}]


def test_same_file_under_two_roots_listed_once(tmp_path):
    root = tmp_path / "deriv"
    _touch(root / "sub-01" / "a.nii.gz")
    options = session_file_options((("Derivatives", root), ("Models", root)), "01", None)
    assert [o["label"] for o in options] == ["Derivatives · a.nii.gz"]
