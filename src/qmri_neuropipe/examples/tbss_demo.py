"""Create and optionally run a synthetic TBSS cohort in an explicit custom grid."""

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from ..lib.group_analysis import make_plan, run_group_plan
from ..lib.tbss import plan_tbss, run_tbss


def make_example(directory):
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    shape = (32, 32, 32)
    x, y, z = np.indices(shape, dtype=np.float32)
    ridge = .78 * np.exp(-((x - 15) ** 2 + (y - 16) ** 2) / 18 - (z - 15) ** 2 / 100)
    ridge += .4 * np.exp(-((x - 21) ** 2 + (y - 12) ** 2 + (z - 20) ** 2) / 12)
    ridge[ridge < .04] = 0
    target = root / "target_FA.nii.gz"
    rules = root / "search-rule-mask.nii.gz"
    nib.save(nib.Nifti1Image(ridge, np.eye(4)), target)
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=np.uint8), np.eye(4)), rules)
    for sub, scale in (("001", 1), ("002", .9)):
        derivatives = root / "derivatives" / f"sub-{sub}" / "ses-01" / "dwi"
        derivatives.mkdir(parents=True)
        nib.save(nib.Nifti1Image(ridge * scale, np.eye(4)), derivatives / f"sub-{sub}_ses-01_FA.nii.gz")
    config = root / "synthetic-fnirt.cnf"
    config.write_text(
        "--applyrefmask=0\n--applyinmask=0\n--subsamp=2\n--miter=2\n--infwhm=2\n"
        "--reffwhm=2\n--lambda=80\n--warpres=10,10,10\n--estint=0\n",
        encoding="utf-8",
    )
    cohort = root / "cohort.tsv"
    cohort.write_text("participant_id\tsession_id\nsub-002\tses-01\nsub-001\tses-01\n", encoding="utf-8")
    plan = plan_tbss(derivatives=root / "derivatives", cohort=cohort, target=target, search_mask=rules,
                     fnirt_config=config, threshold=.15)
    (root / "tbss-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return root, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for the synthetic example")
    parser.add_argument("--run", action="store_true", help="Run preparation and inference with local FSL")
    args = parser.parse_args()
    root, plan = make_example(args.directory)
    if args.run:
        prep = root / "tbss-preparation"
        run_tbss(plan, prep)
        inference = make_plan("tbss", prep / "projected-images.tsv", prep / "mean_FA_skeleton_mask.nii.gz",
                              permutations=16)
        run_group_plan(inference, root / "group-analysis")
    print(root)


if __name__ == "__main__":
    main()
