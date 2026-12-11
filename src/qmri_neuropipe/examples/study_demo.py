"""Create a synthetic NeuroSett-style longitudinal MWF example for Workbench."""

import argparse
import csv
from pathlib import Path

import pandas as pd

from ..lib.study_analysis import (
    cohort_visits,
    longitudinal_script,
    study_manifest,
    study_measurements,
    study_series,
)


def make_example(directory):
    """Write synthetic visit exports, ROI derivatives, and a reproducible R script."""
    directory = Path(directory).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cohort, ages, derivatives = directory / "cohort.tsv", directory / "form1.tsv", directory / "derivatives"
    visits = [
        ("001", "01", 4, .043), ("001", "02", 11, .074),
        ("002", "01", 7, .052), ("002", "02", 17, .109),
        ("003", "01", 10, .067), ("003", "02", 21, .121),
        ("004", "01", 9, None),
    ]
    for path, headers, rows in (
        (cohort, ["participant_id", "session_id", "indexed_images", "submitted_forms", "defined_forms"],
         [(f"sub-{sub}", f"ses-{ses}", 1, 1, 1) for sub, ses, _, _ in visits]),
        (ages, ["participant_id", "session_id", "age_at_scan"],
         [(f"sub-{sub}", f"ses-{ses}", age) for sub, ses, age, _ in visits]),
    ):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, delimiter="\t")
            writer.writerow(headers)
            writer.writerows(rows)
    for sub, ses, _, mwf in visits:
        if mwf is None:
            continue
        location = derivatives / f"sub-{sub}" / f"ses-{ses}" / "anat"
        location.mkdir(parents=True)
        path = location / f"sub-{sub}_ses-{ses}_desc-roiStats_stats.tsv"
        path.write_text(
            f"source\troi_name\troi_id\tmodel\tmetric\tmean\n"
            f"Atlas\tCorpus callosum\t1\tmcDESPOT\tMWF\t{mwf}\n",
            encoding="utf-8",
        )
    measurement = study_series(derivatives, "roi")[0]["value"]
    rows = study_manifest(cohort_visits(None, cohort), study_measurements(derivatives, "roi"),
                          measurement, "mean", ages, "age_at_scan", "months")
    pd.DataFrame(rows).to_csv(directory / "study-inputs.tsv", sep="\t", index=False, na_rep="n/a")
    (directory / "longitudinal.R").write_text(longitudinal_script(), encoding="utf-8")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New directory for the synthetic example")
    args = parser.parse_args()
    print(make_example(args.directory))


if __name__ == "__main__":
    main()
