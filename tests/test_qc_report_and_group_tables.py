"""Visual QC sections and group-level ROI tables."""

import json

import nibabel as nib
import numpy as np
import pandas as pd
from typer.testing import CliRunner

from qmri_neuropipe.lib.group_tables import build_group_tables, find_roi_tables
from qmri_neuropipe.lib.reporting.qc import collect_qc_sections, find_qc_inputs
from qmri_neuropipe.lib.reporting.report import ReportGenerator


def _save(path, data, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4) if affine is None else affine), path)
    return path


def _subject(tmp_path):
    session = tmp_path / "sub-01" / "ses-01"
    rng = np.random.default_rng(0)
    brain = np.zeros((20, 22, 18))
    brain[4:16, 4:18, 3:15] = 1
    _save(session / "anat" / "sub-01_ses-01_desc-preproc_T1w.nii.gz", brain * 100 + rng.random(brain.shape))
    _save(session / "anat" / "sub-01_ses-01_desc-brain_mask.nii.gz", brain)
    # DWI on a coarser grid, to exercise world-coordinate resampling.
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    dwi = np.stack([brain[::2, ::2, ::2] * v for v in (900, 880, 300, 310)], axis=-1)
    _save(session / "dwi" / "sub-01_ses-01_desc-preproc_dwi.nii.gz", dwi, affine)
    (session / "dwi" / "sub-01_ses-01_desc-preproc_dwi.bval").write_text("0 5 1000 1000\n")
    _save(session / "dwi" / "sub-01_ses-01_desc-brain_mask.nii.gz", brain[::2, ::2, ::2], affine)
    _save(session / "dwi" / "models" / "sub-01_ses-01_model-DTI_FA.nii.gz", brain * 0.4)
    _save(session / "dwi" / "models" / "sub-01_ses-01_space-MNI_model-DTI_FA.nii.gz", brain * 0.4)
    (session / "dwi" / "qc").mkdir(parents=True)
    (session / "dwi" / "qc" / "sub-01_ses-01_desc-preproc_dwi_motion.tsv").write_text(
        "volume\tbval\ttrans_x\ttrans_y\ttrans_z\trot_x\trot_y\trot_z\tframewise_displacement\n"
        "0\t0\t0\t0\t0\t0\t0\t0\t0\n1\t1000\t0.1\t0.2\t0\t0.001\t0\t0\t0.35\n"
    )
    (session / "dwi" / "qc" / "eddy.eddy_parameters").write_text("0 0 0 0 0 0 1 1\n0.1 0 0 0.002 0 0 1 1\n")
    (session / "dwi" / "qc" / "eddy.eddy_movement_rms").write_text("0 0\n0.2 0.2\n")
    return session


def test_qc_inputs_are_found_and_template_space_maps_are_skipped(tmp_path):
    found = find_qc_inputs([_subject(tmp_path)])
    assert found["t1w"].name == "sub-01_ses-01_desc-preproc_T1w.nii.gz"
    assert found["dwi_mask"].name == "sub-01_ses-01_desc-brain_mask.nii.gz"
    assert [p.name for p in found["maps"]] == ["sub-01_ses-01_model-DTI_FA.nii.gz"]


def test_qc_sections_cover_masks_registration_motion_and_maps(tmp_path):
    sections = collect_qc_sections([_subject(tmp_path)])
    titles = [s["title"] for s in sections]
    assert titles == ["Brain masks", "Registration", "Head motion", "Quantitative maps"]
    assert len(sections[0]["figures"]) == 2
    assert len(sections[2]["figures"]) == 2  # motion table + eddy
    assert sections[2]["details"]["Max FD (mm) · sub-01_ses-01_desc-preproc_dwi_motion.tsv"] == "0.350"
    assert all(f["src"].startswith("data:image/png;base64,") for s in sections for f in s["figures"])


def test_a_broken_input_skips_only_its_figure(tmp_path):
    session = _subject(tmp_path)
    (session / "dwi" / "qc" / "eddy.eddy_parameters").write_text("not numbers\n")
    titles = [s["title"] for s in collect_qc_sections([session])]
    assert "Head motion" in titles and "Brain masks" in titles


def test_report_embeds_the_qc_section(tmp_path):
    session = _subject(tmp_path)
    path = ReportGenerator(session, title="QC test").generate()
    assert path == tmp_path / "reports" / "sub-01_ses-01.html"
    html = path.read_text()
    assert "Quality Control" in html and "Head motion" in html
    data = tmp_path / "reports" / "sub-01_ses-01_report-data.json"
    assert "base64" not in data.read_text(), "QC images are not stored in report data"


def test_report_cli_rebuilds_from_derivatives(tmp_path):
    from qmri_neuropipe.cli import app

    _subject(tmp_path)
    result = CliRunner().invoke(app, ["report", str(tmp_path), "-p", "01", "-s", "01"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "reports" / "sub-01_ses-01.html").is_file()


# ----------------------------------------------------------------- group tables


def _roi_table(path, rows, source=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if source:
        frame.insert(0, "source", source)
    frame.to_csv(path, sep="\t", index=False, na_rep="n/a")


def _derivatives(tmp_path):
    out = tmp_path / "out"
    for sub, fa in (("01", 0.40), ("02", 0.45)):
        dwi = out / f"sub-{sub}" / "ses-01" / "dwi"
        rows = [{"roi_id": 1, "roi_name": "CC", "model": "DTI", "metric": "FA",
                 "mean": fa, "median": fa, "std": 0.01, "count": 50}]
        _roi_table(dwi / f"sub-{sub}_ses-01_desc-JHUlabels_stats.tsv", rows)
        _roi_table(dwi / f"sub-{sub}_ses-01_desc-roiStats_stats.tsv", rows, source="JHUlabels")
        anat = out / f"sub-{sub}" / "ses-01" / "anat"
        _roi_table(anat / f"sub-{sub}_ses-01_desc-aseg_stats.tsv", [
            {"roi_name": "Left-Hippocampus", "model": "Structural", "metric": "Volume",
             "mean": 4000 + int(sub), "median": 4000 + int(sub), "std": 0},
        ])
        # A tractometry table has another schema and is skipped, not fatal.
        (dwi / f"sub-{sub}_ses-01_desc-tractometry_stats.tsv").write_text("tract\tFA\nAF_L\t0.5\n")
    # Logs are never read.
    _roi_table(out / "sub-01" / "ses-01" / "log" / "RUN" / "sub-01_desc-x_stats.tsv", [])
    return out


def test_combined_tables_replace_the_per_source_tables_they_contain(tmp_path):
    names = [p.name for p in find_roi_tables(_derivatives(tmp_path))]
    assert "sub-01_ses-01_desc-JHUlabels_stats.tsv" not in names
    assert "sub-01_ses-01_desc-roiStats_stats.tsv" in names
    assert "sub-01_ses-01_desc-aseg_stats.tsv" in names


def test_group_tables_are_tidy_and_wide(tmp_path):
    out = _derivatives(tmp_path)
    bids = tmp_path / "bids"
    bids.mkdir()
    (bids / "participants.tsv").write_text("participant_id\tage\tsex\nsub-01\t30\tF\nsub-02\t41\tM\n")
    result = build_group_tables(out, bids_dir=bids, statistics=["mean", "median"])

    long = pd.read_csv(result.paths["long"], dtype={"participant_id": str, "session_id": str})
    fa = long[(long.metric == "FA") & (long.statistic == "mean")]
    assert list(fa.participant_id) == ["01", "02"]
    assert list(fa.value) == [0.40, 0.45]
    assert set(fa.datatype) == {"dwi"} and set(fa.source) == {"JHUlabels"}
    volume = long[(long.metric == "Volume") & (long.statistic == "mean")]
    assert list(volume.value) == [4001, 4002] and set(volume.datatype) == {"anat"}
    assert len(long) == len(long.drop_duplicates(["participant_id", "source", "roi_name", "metric", "statistic"]))

    wide = pd.read_csv(result.paths["wide_mean"], dtype={"participant_id": str, "session_id": str})
    assert list(wide.participant_id) == ["01", "02"]
    assert list(wide["age"]) == [30, 41]
    assert list(wide["dwi:JHUlabels:DTI:FA:CC"]) == [0.40, 0.45]
    assert list(wide["anat:aseg:Structural:Volume:Left-Hippocampus"]) == [4001, 4002]
    assert result.paths["wide_median"].is_file()

    metadata = json.loads(result.paths["metadata"].read_text())
    assert len(metadata["Sources"]) == 6
    assert any("tractometry" in s for s in metadata["Skipped"])


def test_group_tables_cli(tmp_path):
    from qmri_neuropipe.cli import app

    out = _derivatives(tmp_path)
    result = CliRunner().invoke(app, ["group-tables", str(out), "--statistic", "median"])
    assert result.exit_code == 0, result.output
    assert (out / "group" / "roi_stats_long.csv").is_file()
    assert (out / "group" / "roi_stats_wide_median.csv").is_file()
    bad = CliRunner().invoke(app, ["group-tables", str(out), "--statistic", "max"])
    assert bad.exit_code != 0


def test_empty_derivatives_give_empty_tables(tmp_path):
    result = build_group_tables(tmp_path)
    assert result.long.empty
    assert result.paths["long"].read_text().startswith("participant_id,session_id,datatype")
