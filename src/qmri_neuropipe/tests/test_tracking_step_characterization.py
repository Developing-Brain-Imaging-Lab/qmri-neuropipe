"""Characterization (golden-record) tests for ``TrackingStep.run``.

Each scenario builds an output tree and a pipeline context, runs the step
against a fake study tracker, and records every tracker call in order. The
recorded calls must match ``tests/data/tracking_step_golden.json``.

Regenerate the golden file only when a behavior change is intended:

    QMRI_REGEN_TRACKING_GOLDEN=1 pytest src/qmri_neuropipe/tests/test_tracking_step_characterization.py
"""

from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.lib.common.tracking import TrackingStep

GOLDEN = Path(__file__).parent / "data" / "tracking_step_golden.json"
REGEN = os.environ.get("QMRI_REGEN_TRACKING_GOLDEN") == "1"


class FakeTracker:
    def __init__(self, root: Path):
        self.excel_path = root / "study_tracker.xlsx"
        self.calls: list = []

    def _record(self, name, *args, **kwargs):
        self.calls.append([name, list(args), dict(sorted(kwargs.items()))])

    def update_metadata(self, *args, **kwargs):
        self._record("update_metadata", *args, **kwargs)

    def update_status(self, *args, **kwargs):
        self._record("update_status", *args, **kwargs)

    def add_metrics(self, *args, **kwargs):
        self._record("add_metrics", *args, **kwargs)

    def log_processing_step(self, *args, **kwargs):
        self._record("log_processing_step", *args, **kwargs)

    def add_roi_stats(self, *args, **kwargs):
        self._record("add_roi_stats", *args, **kwargs)

    def save(self, *args, **kwargs):
        self._record("save", *args, **kwargs)


# --------------------------------------------------------------------------- #
# Disk fixtures                                                               #
# --------------------------------------------------------------------------- #

def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _disk_outliers(out, ses_root, prefix):
    _write_json(out / f"{prefix}_run-1_desc-outliers_stats.json", {
        "removed_volumes": 3, "total_volumes": 60,
        "bvalue_stats": [{"b_value": 0, "total": 6, "removed": 0},
                         {"b_value": 1000, "total": 54, "removed": 3}],
    })


def _disk_outliers_broken(out, ses_root, prefix):
    (out / f"{prefix}_run-2_desc-outliers_stats.json").parent.mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}_run-2_desc-outliers_stats.json").write_text("{bad")


def _disk_quad(out, ses_root, prefix):
    _write_json(out / "qc" / "eddy_quad_run1" / "qc.json", {
        "qc_mot_abs": 0.5, "qc_mot_rel": 0.2, "qc_s2s_b0_avg": 30.0,
        "qc_outliers_tot": 1.5,
        "cnr": [{"Metric": "b0 SNR", "Value": 25.0}, {"Metric": "b1000 CNR", "Value": 2.0}],
    })


def _disk_quad_summary(out, ses_root, prefix):
    _write_json(out / "qc" / "eddy_quad_run2" / "qc_summary.json", {
        "DWI_Motion_Abs_mm": 0.7, "DWI_Custom": "n/a", "Other": 1,
    })


def _disk_report(out, ses_root, prefix):
    _write_json(ses_root / "report_data.json", {
        "dmri": {"steps": [
            {"name": "Quality Control", "details": {"Tool": "eddy_quad"}, "tables": [
                {"title": "Motion", "rows": [
                    {"Metric": "Absolute motion", "Value": "0.9"},
                    {"Metric": "Relative motion", "Value": 0.3},
                    {"Metric": "Other", "Value": None}]},
                {"title": "Shell CNR", "rows": [{"Shell": "Shell 1 (CNR)", "Value": "14.96"}]},
                {"title": "Outliers Summary", "rows": [
                    {"Metric": "Total Outliers (%)", "Value": "2.5%"},
                    {"Metric": "Total Outliers (%)", "Value": "n/a"}]},
            ]},
            {"name": "Eddy", "details": {}, "tables": [
                {"rows": [{"Metric": "Iterations", "Value": 5, "figures": ["x.png"]}, {"figures": []}]}]},
        ]},
        "anat": {"steps": [{"name": "Bias", "details": {"Method": "N4"}}, {"name": "Empty"}]},
    })


def _disk_report_in_out(out, ses_root, prefix):
    _write_json(out / "report_data.json", {"anat": {"steps": [{"name": "Mask", "details": {"Method": "bet"}}]}})


def _disk_stats_tsv(out, ses_root, prefix):
    _touch(ses_root / "statistics" / f"{prefix}_desc-JHU_stats.tsv")
    _touch(out / "statistics" / f"{prefix}_desc-JHU_stats.tsv")


def _disk_stats_csv(out, ses_root, prefix):
    _touch(ses_root / "statistics" / f"{prefix}_desc-HO_stats.csv")


def _disk_stats_nodesc(out, ses_root, prefix):
    _touch(out / "statistics" / f"{prefix}_stats.tsv")


def _disk_outlier_map(out, ses_root, prefix):
    (out).mkdir(parents=True, exist_ok=True)
    (out / f"{prefix}.eddy_outlier_map").write_text("header\n0 1 0\n1 1 0\n")


def _disk_freesurfer(out, ses_root, prefix):
    _touch(ses_root.parent.parent / "freesurfer" / prefix / "mri" / "brain.mgz")


def _disk_fsl_anat(out, ses_root, prefix):
    _touch(ses_root / "anat" / f"{prefix}_T1w.anat" / "T1_biascorr_brain.nii.gz")


def _disk_anat_markers(out, ses_root, prefix):
    for desc in ("brain_mask", "denoised", "gibbs", "bias", "reorient", "coreg", "norm"):
        _touch(ses_root / "anat" / f"{prefix}_desc-x{desc}_T1w.nii.gz")


def _disk_dwi_markers(out, ses_root, prefix):
    for name in ("desc-denoised_dwi", "desc-gibbs_dwi", "desc-preproc_dwi", "desc-topup_x", "coreg"):
        _touch(ses_root / "dwi" / f"{prefix}_{name}.nii.gz")
    (ses_root / "qc" / "synb0_run1").mkdir(parents=True, exist_ok=True)


def _disk_relax_markers(out, ses_root, prefix):
    _touch(ses_root / "relax" / f"{prefix}_desc-motion_relaxed.nii.gz")
    _touch(ses_root / "relax" / f"{prefix}_desc-denoised_VFA.nii.gz")


def _disk_model_dirs(out, ses_root, prefix):
    for name in ("dti", "noddi"):
        (ses_root / name).mkdir(parents=True, exist_ok=True)
    (ses_root / "models" / "DESPOT1").mkdir(parents=True, exist_ok=True)


DISK = {
    "outliers": _disk_outliers,
    "outliers_broken": _disk_outliers_broken,
    "quad": _disk_quad,
    "quad_summary": _disk_quad_summary,
    "report": _disk_report,
    "report_in_out": _disk_report_in_out,
    "stats_tsv": _disk_stats_tsv,
    "stats_csv": _disk_stats_csv,
    "stats_nodesc": _disk_stats_nodesc,
    "outlier_map": _disk_outlier_map,
    "freesurfer": _disk_freesurfer,
    "fsl_anat": _disk_fsl_anat,
    "anat_markers": _disk_anat_markers,
    "dwi_markers": _disk_dwi_markers,
    "relax_markers": _disk_relax_markers,
    "model_dirs": _disk_model_dirs,
}


# --------------------------------------------------------------------------- #
# Context fixtures                                                            #
# --------------------------------------------------------------------------- #

def _current_image(out: Path):
    img = out / "cur_dwi.nii.gz"
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 4), np.float32), np.diag([1.5, 1.5, 2.0, 1.0])), img)
    bval = out / "cur_dwi.bval"
    np.savetxt(bval, [[0, 995, 1000, 2005]], fmt="%g")
    return DWIFile(img=img, entities={"sub": "01"}, bval=bval)


CONTEXT = {
    "statuses": lambda out: {
        "denoising_status": "Complete", "eddy_status": "Failed",
        "custom_thing_status": "Complete", "not_a_status": "x", "count_status": 3,
    },
    "seg_status": lambda out: {"recon_all_status": "Completed", "fsl_anat_status": "complete"},
    "b1_status": lambda out: {"b1_mapping_status": "Complete", "b1_method": "AFI"},
    "b1_status_nomethod": lambda out: {"b1_mapping_method_status": "completed (cached)"},
    "overall": lambda out: {"overall_status_status": "Partial"},
    "roi": lambda out: {"roi_stats_files": {"Schaefer": str(out / "s.tsv"), "AAL": str(out / "a.tsv")}},
    "models_list": lambda out: {"models_fitted": ["NODDI", "DTI"]},
    "models_str": lambda out: {"model_fits": "DESPOT1"},
    "qc_metrics": lambda out: {"qc_metrics": {
        "QC_DWI_SNR": 11.0, "DWI_Motion_Abs_mm": 9.9, "DWI_Extra": 1, "Other": 2}},
    "qc_registry": lambda out: {"qc_registry": {"img": {
        "QC_DWI_Motion_Rel_mm": 0.11, "DWI_Reg": 4, "Ignore": 1}}},
    "outlier_stats": lambda out: {"outlier_stats": {
        "total_volumes": 70, "removed_volumes": 5, "percent_removed": 7.1,
        "bvalue_stats": [{"b_value": 2000, "total": 10, "removed": 2},
                         {"b_value": 3000, "total": 0, "removed": 0}]}},
    "current_image": lambda out: {"current_image": _current_image(out)},
    "metadata": lambda out: {"subject_metadata": {"Age": 4, "Sex": "F"}},
    "study_ctx": lambda out: {"study_name": "HBCD"},
}

MODALITY_DIRS = ["dwi", "anat", "relax", "func", "statistics"]


def _scenarios():
    rng = random.Random(1234)
    disk_keys = sorted(DISK)
    ctx_keys = sorted(CONTEXT)
    scenarios = [
        {"id": "disabled", "enabled": False, "modality": "dwi", "session": "01", "disk": [], "ctx": []},
        {"id": "no_subject", "modality": "dwi", "session": "01", "disk": [], "ctx": [], "subject": None},
        {"id": "nan_study", "modality": "dwi", "session": "01", "disk": [], "ctx": [], "study": "nan"},
        {"id": "config_study", "modality": "anat", "session": None, "disk": [], "ctx": [], "study": "Cohort"},
        {"id": "dwi_all", "modality": "dwi", "session": "01", "disk": disk_keys, "ctx": ctx_keys},
        {"id": "anat_all", "modality": "anat", "session": "01", "disk": disk_keys, "ctx": ctx_keys},
        {"id": "relax_all", "modality": "relax", "session": "ses-02", "disk": disk_keys, "ctx": ctx_keys},
        {"id": "func_all", "modality": "func", "session": "01", "disk": disk_keys, "ctx": ctx_keys},
        {"id": "dwi_empty", "modality": "dwi", "session": None, "disk": [], "ctx": []},
        {"id": "relax_empty", "modality": "relax", "session": "01", "disk": [], "ctx": []},
    ]
    for modality in MODALITY_DIRS:
        for disk in disk_keys:
            scenarios.append({"id": f"{modality}_disk_{disk}", "modality": modality,
                              "session": "01", "disk": [disk], "ctx": []})
        for ctx in ctx_keys:
            scenarios.append({"id": f"{modality}_ctx_{ctx}", "modality": modality,
                              "session": "01", "disk": [], "ctx": [ctx]})
    for i in range(60):
        scenarios.append({
            "id": f"random_{i:02d}",
            "modality": rng.choice(MODALITY_DIRS),
            "session": rng.choice(["01", None]),
            "disk": sorted(rng.sample(disk_keys, rng.randint(0, len(disk_keys)))),
            "ctx": sorted(rng.sample(ctx_keys, rng.randint(0, len(ctx_keys)))),
        })
    return scenarios


SCENARIOS = _scenarios()


# --------------------------------------------------------------------------- #
# Runner                                                                      #
# --------------------------------------------------------------------------- #

def _normalize(value, root: str):
    if isinstance(value, dict):
        return {str(k): _normalize(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize(v, root) for v in value]
    if isinstance(value, Path):
        value = str(value)
    if isinstance(value, str):
        return value.replace(root, "<ROOT>")
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return round(float(value), 9)
    return value


def _normalize_calls(calls, root: str):
    out = []
    for name, args, kwargs in calls:
        args = _normalize(args, root)
        if name == "update_metadata" and len(args) > 2 and isinstance(args[2], dict):
            args[2]["Last_Seen_Date"] = "<NOW>"
        out.append([name, args, _normalize(kwargs, root)])
    # Glob order is filesystem-dependent; compare runs of add_roi_stats as sets.
    result, i = [], 0
    while i < len(out):
        j = i
        while j < len(out) and out[j][0] == "add_roi_stats":
            j += 1
        if j > i:
            result.extend(sorted(out[i:j], key=json.dumps))
            i = j
        else:
            result.append(out[i])
            i += 1
    return result


def run_scenario(base: Path, scenario: dict) -> list:
    root = base / "case"
    sub = "01"
    session = scenario["session"]
    ses_clean = str(session).replace("ses-", "") if session else None
    ses_root = root / "derivatives" / f"sub-{sub}" / (f"ses-{ses_clean}" if ses_clean else "")
    out = ses_root / scenario["modality"]
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"sub-{sub}" + (f"_ses-{ses_clean}" if ses_clean else "")

    for key in scenario["disk"]:
        DISK[key](out, ses_root, prefix)

    context = {"subject": scenario.get("subject", sub), "session": session}
    for key in scenario["ctx"]:
        context.update(CONTEXT[key](out))

    config_data = {"tracker": {"enabled": scenario.get("enabled", True)}}
    if "study" in scenario:
        config_data["study_name"] = scenario["study"]
    config = PipelineConfig(bids_dir=root / "bids", output_dir=root / "derivatives", config_data=config_data)
    tracker = FakeTracker(root)
    config.tracker = tracker

    returned = TrackingStep(config, logging.getLogger("tracking-characterization")).run(context, out)
    assert returned is context
    return _normalize_calls(tracker.calls, str(root))


@pytest.fixture(scope="module")
def golden():
    if REGEN or not GOLDEN.exists():
        return None
    return json.loads(GOLDEN.read_text())


@pytest.fixture(scope="module")
def recorded():
    return {}


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_tracking_step_matches_golden(scenario, tmp_path_factory, golden, recorded):
    base = tmp_path_factory.mktemp("trk")
    calls = run_scenario(base, scenario)
    recorded[scenario["id"]] = calls
    if REGEN:
        return
    assert golden is not None, f"Golden file missing: {GOLDEN}"
    assert calls == golden[scenario["id"]]


def test_context_outlier_counts_used_when_no_stats_files(tmp_path_factory):
    calls = run_scenario(tmp_path_factory.mktemp("trk"), {
        "id": "ctx_outliers", "modality": "dwi", "session": "01", "disk": [], "ctx": ["outlier_stats"],
    })
    metrics = next(args[2] for name, args, _ in calls if name == "add_metrics")
    assert metrics["DWI_Outliers_Removed_Volumes"] == 5
    assert metrics["DWI_Outliers_Total_Volumes"] == 70
    assert metrics["DWI_Outliers_Removed_Pct"] == 7.1


def test_stats_files_win_over_context_outlier_counts(tmp_path_factory):
    calls = run_scenario(tmp_path_factory.mktemp("trk"), {
        "id": "both_outliers", "modality": "dwi", "session": "01",
        "disk": ["outliers"], "ctx": ["outlier_stats"],
    })
    metrics = next(args[2] for name, args, _ in calls if name == "add_metrics")
    assert metrics["DWI_Outliers_Removed_Volumes"] == 3
    assert metrics["DWI_Outliers_Total_Volumes"] == 60


def test_zero_outliers_recorded_when_nothing_known(tmp_path_factory):
    calls = run_scenario(tmp_path_factory.mktemp("trk"), {
        "id": "no_outliers", "modality": "dwi", "session": "01", "disk": [], "ctx": [],
    })
    metrics = next(args[2] for name, args, _ in calls if name == "add_metrics")
    assert metrics["DWI_Outliers_Removed_Volumes"] == 0
    assert metrics["DWI_Outliers_Removed_Pct"] == 0.0


def test_write_golden(recorded):
    if not REGEN:
        pytest.skip("Set QMRI_REGEN_TRACKING_GOLDEN=1 to regenerate")
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")


def test_golden_covers_every_scenario():
    if REGEN:
        pytest.skip("regenerating")
    data = json.loads(GOLDEN.read_text())
    assert sorted(data) == sorted(s["id"] for s in SCENARIOS)
