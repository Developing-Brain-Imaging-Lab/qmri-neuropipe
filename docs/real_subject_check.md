# Real-subject container check

ANTsPyNet (brain masking), NiFreeze (motion/eddy correction) and pyAFQ
(tractography and tract profiles) have only been tested with stand-ins. This
check runs them on one real subject inside the container, using
[`real_subject_check.yaml`](../src/qmri_neuropipe/examples/configs/real_subject_check.yaml).

## 1. Set your paths

```bash
REPO=/path/to/qmri-neuropipe            # this branch, checked out
SIF=/path/to/qmri-neuropipe.sif         # an image built with the default extras
BIDS=/path/to/bids                      # needs a T1w and a DWI for the subject
OUT=/path/to/derivatives/realcheck      # a new, empty folder
SUB=01                                  # participant label
SES=01                                  # session label (drop --session-label if none)
```

## 2. Run

To use this branch's code without rebuilding the image, put its `src/`
first on the container's `PYTHONPATH`:

```bash
APPTAINERENV_PYTHONPATH=/qmri-src \
qneuro container \
  --container-image "$SIF" \
  --config "$REPO/src/qmri_neuropipe/examples/configs/real_subject_check.yaml" \
  --bids-dir "$BIDS" --output-dir "$OUT" \
  --participant-label "$SUB" --session-label "$SES" \
  --bind "$REPO/src:/qmri-src:ro" \
  --log-dir "$OUT/../realcheck-logs" \
  --n-cpus 8
```

On a machine with an image built from this branch, leave out the
`APPTAINERENV_PYTHONPATH=` line and the `--bind` line.

## 3. Check

```bash
# Run status and errors
grep -h -E "ERROR|Traceback|completed successfully" "$OUT"/../realcheck-logs/*/*.log | tail -20

# Report with visual QC: open it in a browser
ls "$OUT"/reports/sub-${SUB}_ses-${SES}.html

# Output provenance: every output, its SHA-256 and the run that wrote it
python -c "import json,sys; m=json.load(open(sys.argv[1])); print(len(m['outputs']), 'outputs'); [print(k, v['run_id']) for k, v in list(m['outputs'].items())[:5]]" \
  "$OUT/provenance/sub-${SUB}_ses-${SES}_provenance.json"

# Group table (also works on a whole study)
qneuro group-tables "$OUT" --bids-dir "$BIDS"
```

| Backend | What passing looks like |
| --- | --- |
| ANTsPyNet | Report, **Brain masks**: the red outline follows the brain on the T1w and on the mean b=0. |
| NiFreeze | Report, **Head motion**: a plot with smooth traces; no NiFreeze errors in the log. |
| Coregistration | Report, **Registration**: yellow T1w contours follow the ventricles and brain edge on the b=0. |
| pyAFQ | Tract profiles and bundles under `sub-$SUB/ses-$SES/dwi/`; no pyAFQ errors in the log. |
| DTI | Report, **Quantitative maps**: FA and MD snapshots look anatomical. |

Send the run log (in `realcheck-logs/<run id>/`) and a screenshot of the
report if anything fails.
