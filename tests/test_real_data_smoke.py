"""
End-to-end smoke test on a small real diffusion dataset.

DIPY ships ``small_101D``: a 6x10x10 crop of a real multi-shell acquisition
(102 volumes, 2.5 mm). It is installed with DIPY, so CI needs no download.

The test runs one subject through ``BasePipeline.run`` with real steps:
DTI fitting (DIPY), ROI statistics (``StatsExtractionStep``), the per-subject
report with visual QC, the output provenance manifest, and the group tables.
It checks the results against values recorded from this dataset, so a step
that quietly stops running, or a fit that silently changes, fails CI.

Run it alone with ``pytest -m real_data``.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from qmri_neuropipe.core import BasePipeline, PipelineConfig
from qmri_neuropipe.core.layout import RUN_ID_ENV
from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.lib.common.analysis import StatsExtractionStep
from qmri_neuropipe.lib.group_tables import build_group_tables
from qmri_neuropipe.lib.reporting.report import ReportGenerator

pytestmark = pytest.mark.real_data

RUN_ID = "20261220-000000_realdata"
# Recorded from small_101D (a white-matter crop) with DIPY 1.x WLLS tensor
# fits inside the b0 > 0 mask (600 voxels). The 2 % tolerance allows for
# numerical differences between DIPY releases.
EXPECTED_MEDIAN = {"FA": 0.43627, "MD": 0.000504}


def _dataset(tmp_path: Path) -> Path:
    from dipy.data import get_fnames

    nifti, bval, bvec = get_fnames(name="small_101D")
    bids = tmp_path / "bids"
    dwi = bids / "sub-01" / "ses-01" / "dwi"
    dwi.mkdir(parents=True)
    stem = dwi / "sub-01_ses-01_dwi"
    nib.save(nib.load(nifti), f"{stem}.nii.gz")
    shutil.copy(bval, f"{stem}.bval")
    shutil.copy(bvec, f"{stem}.bvec")
    Path(f"{stem}.json").write_text(json.dumps({"PhaseEncodingDirection": "j", "TotalReadoutTime": 0.05}))
    (bids / "dataset_description.json").write_text(json.dumps({"Name": "small_101D", "BIDSVersion": "1.11.2"}))
    (bids / "participants.tsv").write_text("participant_id\tage\nsub-01\t34\n")
    return bids


class RealDataPipeline(BasePipeline):
    """A minimal real pipeline: mask -> DTI -> ROI statistics -> report."""

    @property
    def name(self):
        return "realdata"

    @property
    def version(self):
        return "1.0"

    def _initialize_pipeline(self):
        self.stats = StatsExtractionStep(self.config, self.logger, self.provenance)

    def process_subject(self, subject, session=None):
        from qmri_neuropipe.interfaces.dipy.dti import fit_dti

        raw = Path(self.config.bids_dir) / f"sub-{subject}" / f"ses-{session}" / "dwi"
        out = self._get_output_dir(subject, session)
        dwi_dir, models = out / "dwi", out / "dwi" / "models"
        models.mkdir(parents=True, exist_ok=True)
        dwi_dir.mkdir(parents=True, exist_ok=True)
        entities = {"sub": subject, "ses": session, "suffix": "dwi"}

        # Stand-in for preprocessing: the raw series is the "preprocessed" DWI.
        preproc = dwi_dir / f"sub-{subject}_ses-{session}_desc-preproc_dwi"
        for extension in (".nii.gz", ".bval", ".bvec"):
            shutil.copy(raw / f"sub-{subject}_ses-{session}_dwi{extension}", f"{preproc}{extension}")
        img = nib.load(raw / f"sub-{subject}_ses-{session}_dwi.nii.gz")
        bvals = np.loadtxt(raw / f"sub-{subject}_ses-{session}_dwi.bval")
        b0 = np.asanyarray(img.dataobj)[..., bvals <= 50].mean(axis=-1)
        mask = dwi_dir / f"sub-{subject}_ses-{session}_desc-brain_mask.nii.gz"
        nib.save(nib.Nifti1Image((b0 > 0).astype(np.uint8), img.affine), mask)
        # Two ROIs: the lower and upper halves of the slab.
        atlas_data = np.ones(b0.shape, dtype=np.int16)
        atlas_data[:, :, b0.shape[2] // 2:] = 2
        atlas = dwi_dir / f"sub-{subject}_ses-{session}_desc-halves_dseg.nii.gz"
        nib.save(nib.Nifti1Image(atlas_data, img.affine), atlas)

        dwi = DWIFile(
            entities=entities,
            img=raw / f"sub-{subject}_ses-{session}_dwi.nii.gz",
            bval=raw / f"sub-{subject}_ses-{session}_dwi.bval",
            bvec=raw / f"sub-{subject}_ses-{session}_dwi.bvec",
        )
        maps = fit_dti(dwi, models, mask_file=mask, fit_method="WLLS", metrics=["fa", "md"])
        modeling = {"DTI": {"FA": Path(maps["fa"]), "MD": Path(maps["md"])}}
        context = {
            "subject": subject, "session": session, "current_image": dwi,
            "modeling_results": modeling,
            "segmentations": {"Atlases": {"halves": atlas}},
        }
        self.stats(context, dwi_dir)
        ReportGenerator(out, title=f"sub-{subject} ses-{session}").generate()


@pytest.fixture
def processed(tmp_path, monkeypatch):
    monkeypatch.setenv(RUN_ID_ENV, RUN_ID)
    bids = _dataset(tmp_path)
    config = PipelineConfig(bids_dir=bids, output_dir=tmp_path / "derivatives", skip_existing=False)
    stats = RealDataPipeline(config).run(pairs=[("01", "01")])
    assert stats["n_success"] == 1, stats
    return tmp_path, bids, tmp_path / "derivatives"


def test_dti_maps_match_the_recorded_values(processed):
    _, _, out = processed
    models = out / "sub-01" / "ses-01" / "dwi" / "models"
    for metric, expected in EXPECTED_MEDIAN.items():
        data = nib.load(models / f"sub-01_ses-01_model-DTI_{metric}.nii.gz").get_fdata()
        values = data[data > 0]
        assert values.size == 600, f"{metric} map does not cover the mask"
        assert np.median(values) == pytest.approx(expected, rel=0.02), metric
    fa = nib.load(models / "sub-01_ses-01_model-DTI_FA.nii.gz").get_fdata()
    assert fa.min() >= 0 and fa.max() <= 1


def test_roi_statistics_and_group_tables(processed):
    _, bids, out = processed
    [combined] = list(out.rglob("*_desc-roiStats_stats.tsv"))
    table = pd.read_csv(combined, sep="\t")
    assert set(table["metric"]) == {"FA", "MD"}
    assert set(table["roi_name"]) == {"Label_1", "Label_2"}

    group = build_group_tables(out, bids_dir=bids)
    long = group.long
    assert set(long["participant_id"]) == {"01"} and set(long["session_id"]) == {"01"}
    assert len(long[long.statistic == "mean"]) == 4  # 2 ROIs x FA, MD
    wide = pd.read_csv(group.paths["wide_mean"])
    assert wide.loc[0, "age"] == 34
    fa_columns = [c for c in wide.columns if ":FA:" in c]
    assert len(fa_columns) == 2 and all(0 < wide.loc[0, c] < 1 for c in fa_columns)


def test_report_logs_and_provenance(processed):
    _, bids, out = processed
    html = (out / "sub-01_ses-01.html").read_text()
    for section in ("Quality Control", "Brain masks", "Quantitative maps"):
        assert section in html
    assert (out / "log" / RUN_ID / "realdata.log").is_file()
    log_dir = out / "sub-01" / "ses-01" / "log" / RUN_ID
    assert "StatsExtractionStep completed" in (log_dir / "sub-01_ses-01_realdata.log").read_text()

    run = json.loads((log_dir / "sub-01_ses-01_realdata_provenance.json").read_text())
    assert run["execution"]["status"] == "complete"
    assert [s["step"] for s in run["steps"]] == ["StatsExtractionStep"]

    manifest = json.loads((out / "sub-01" / "ses-01" / "sub-01_ses-01_provenance.json").read_text())
    fa_key = "sub-01/ses-01/dwi/models/sub-01_ses-01_model-DTI_FA.nii.gz"
    assert manifest["outputs"][fa_key]["sha256"] == hashlib.sha256((out / fa_key).read_bytes()).hexdigest()
    assert manifest["outputs"][fa_key]["run_id"] == RUN_ID
    inputs = {entry["path"] for entry in manifest["runs"][RUN_ID]["inputs"]}
    assert "sub-01/ses-01/dwi/sub-01_ses-01_dwi.nii.gz" in inputs
    assert manifest["runs"][RUN_ID]["software"]["dipy"] not in {"not installed", "unknown"}
