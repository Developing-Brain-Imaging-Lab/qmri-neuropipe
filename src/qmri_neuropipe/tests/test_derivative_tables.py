import json

import nibabel as nib
import numpy as np
import pandas as pd

from qmri_neuropipe.core.types import ImageFile
from qmri_neuropipe.io.derivative_tables import roi_stats_path
from qmri_neuropipe.lib.common.analysis import StatsExtractionStep


def test_roi_tables_preserve_run_and_read_legacy_csv(tmp_path):
    atlas = tmp_path / "atlas.nii.gz"
    metric = tmp_path / "metric.nii.gz"
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2), dtype=np.int16), np.eye(4)), atlas)
    nib.save(nib.Nifti1Image(np.full((2, 2, 2), 0.5), np.eye(4)), metric)
    legacy = tmp_path / "sub-01_desc-old_stats.csv"
    legacy.write_text("roi_name,mean\nregion,0.2\n")
    entities = {"sub": "01", "run": "2", "suffix": "dwi"}
    shifted = tmp_path / "shifted.nii.gz"
    shifted_affine = np.eye(4)
    shifted_affine[0, 3] = 10
    nib.save(nib.Nifti1Image(np.ones((2, 2, 2)), shifted_affine), shifted)
    context = {
        "current_image": ImageFile(entities=entities, img=metric),
        "modeling_results": {"DTI": {"FA": metric, "Shifted": shifted}},
        "segmentations": {"Atlases": {"JHU labels": atlas}},
        "segmentation_stats": [legacy, legacy],
    }

    result = StatsExtractionStep({}, None, None).run(context, tmp_path)

    per_atlas = result["roi_stats_files"]["JHU labels"]
    assert per_atlas.parent == tmp_path / "statistics"
    assert per_atlas.name.startswith("sub-01_run-2_desc-JHUlabels")
    assert per_atlas.name.endswith("_stats.tsv")
    assert per_atlas != roi_stats_path(per_atlas.parent, entities, "JHU-labels")
    assert pd.read_csv(per_atlas, sep="\t")["mean"].tolist() == [0.5]
    assert pd.read_csv(per_atlas, sep="\t")["metric"].tolist() == ["FA"]
    metadata = json.loads(per_atlas.with_suffix(".json").read_text())
    assert metadata["roi_name"]["Description"]
    assert "JHU labels" in metadata["Description"]

    combined = result["roi_stats_combined_tsv"]
    assert combined.name == "sub-01_run-2_desc-roiStats_stats.tsv"
    assert pd.read_csv(combined, sep="\t")["source"].tolist() == ["old", "JHU labels"]
    assert "n/a" in combined.read_text()
    assert combined.with_suffix(".json").is_file()
