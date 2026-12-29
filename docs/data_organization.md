# Data Organization

`qmri-neuropipe` adheres to the [BIDS (Brain Imaging Data Structure)](https://bids.neuroimaging.io/) standard for inputs and produces structured derivatives.

## Input: BIDS Dataset

The pipeline expects a valid BIDS dataset.

If multiple anatomical acquisitions exist, they may all be present in `anat/`.
You can choose a specific `T1w` or `T2w` in the config using
`anat.input.t1w_match` / `anat.input.t2w_match`.

### Required Structure
```text
/path/to/bids/
├── dataset_description.json
├── sub-01/
│   ├── ses-01/
│   │   ├── anat/
│   │   │   ├── sub-01_ses-01_T1w.nii.gz
│   │   │   ├── sub-01_ses-01_T1w.json
│   │   │   ├── sub-01_ses-01_T2w.nii.gz  (Optional)
│   │   │   └── sub-01_ses-01_T2w.json
│   │   ├── dwi/
│   │   │   ├── sub-01_ses-01_dwi.nii.gz
│   │   │   ├── sub-01_ses-01_dwi.json
│   │   │   ├── sub-01_ses-01_dwi.bval
│   │   │   └── sub-01_ses-01_dwi.bvec
│   │   └── fmap/ (Optional for Distortion Correction)
│   │       ├── sub-01_ses-01_dir-AP_epi.nii.gz
│   │       └── sub-01_ses-01_dir-PA_epi.nii.gz
└── ...
```

### Fieldmaps for TOPUP

Reverse phase-encoded b=0 scans for TOPUP go in `fmap/` with the `_epi`
suffix. A fieldmap is used only for the DWI it is linked to; file names alone
do not pair them. Link it in one of two ways:

- `IntendedFor` in the fieldmap's JSON sidecar, naming the DWI
  (`"bids::sub-01/ses-01/dwi/sub-01_ses-01_dwi.nii.gz"`, or the path relative
  to the subject folder), or
- the same value in `B0FieldIdentifier` (fieldmap sidecar) and
  `B0FieldSource` (DWI sidecar).

Each sidecar needs `PhaseEncodingDirection` (for example `j` or `j-`) and
`TotalReadoutTime`. The `dir-` label is used only when
`PhaseEncodingDirection` is missing, and only for `AP`, `PA`, `LR`, `RL`,
`SI` and `IS`. The fieldmap must be on the same voxel grid as the DWI unless
`dmri.preprocessing.distcorr.topup_inputs` is `fmap_register`. To choose which
b=0 images TOPUP uses, see
[Choosing TOPUP inputs](workflows/diffusion.md#choosing-topup-inputs).

## BIDS Entities and File Names

The pipeline follows the BIDS 1.11.2 entity rules for every file it reads
and writes.

**Inputs are found in a fixed order.** Files are ordered by their BIDS
entities in spec order (`sub`, `ses`, `task`, `acq`, ..., `dir`, `run`,
`echo`, ...). Number entities (`run`, `echo`, `flip`, `inv`, `mt`, `chunk`,
`split`) sort as numbers, so `run-2` comes before `run-10`. The same data
always give the same order, so merged DWI volumes and their gradient tables
come out the same on every run and every node.

**Output names keep the source entities.** A derivative carries the BIDS
entities that were in its source file name, written in spec order with the
pipeline's own `desc-` last:

| Source | Output |
| --- | --- |
| `sub-01_acq-spgr_flip-3_run-2_VFA.nii.gz` | `sub-01_acq-spgr_run-2_flip-3_desc-preproc_VFA.nii.gz` |
| `sub-01_inv-1_part-mag_MP2RAGE.nii.gz` | `sub-01_inv-1_part-mag_desc-preproc_MP2RAGE.nii.gz` |
| `sub-01_dwi.nii.gz` | `sub-01_desc-preproc_dwi.nii.gz` |

- Optional entities are never added. A file without `run-` gets no `run-`.
- Keys that are not BIDS entities (for example `foo-bar`) are not carried.
- Pipeline entities outside BIDS (`model-`, and `from-`/`to-`/`mode-` on
  transforms) are written just before `desc-`.

**Merged DWI names.** When several DWI files are merged, the merged file
keeps only entities that all inputs share. Merging `dir-AP_run-1` and
`dir-PA_run-2` gives `sub-01_desc-merged_dwi.nii.gz`; merging
`acq-multishell_dir-AP_run-1` and `acq-multishell_dir-PA_run-1` keeps
`acq-multishell_run-1`.

**Choosing inputs.** Use `dmri.inputs.select` to pick files by entity
(for example only `run: [1]`) and `dmri.inputs.separate_by` to process
groups (for example each `run`) separately. See the
[Diffusion workflow](workflows/diffusion.md#selecting-and-grouping-inputs).

## Output: Derivatives

Outputs are saved to the specified `--output-dir`. A `derivatives/qmri-neuropipe` folder is created if not already present (though currently the pipeline writes directly to the output dir structure if specified as such).

### Structure
```text
/path/to/derivatives/
├── dataset_description.json   (BIDS derivative metadata; see Reproducibility)
├── reports/
│   ├── sub-01_ses-01.html                (per-subject report with visual QC)
│   └── sub-01_ses-01_report-data.json    (data the report is rebuilt from)
├── provenance/
│   └── sub-01_ses-01_provenance.json     (provenance of every output)
├── log/
│   └── <run_id>/
│       ├── <pipeline>.log                          (run-level log)
│       ├── sub-01_ses-01_<pipeline>.log            (subject/session log)
│       └── sub-01_ses-01_<pipeline>_provenance.json
├── group/                     (group tables, from `qmri-neuropipe group-tables`)
├── sub-01/
│   ├── ses-01/
│   │   ├── anat/
│   │   │   ├── sub-01_ses-01_desc-preproc_T1w.nii.gz
│   │   │   ├── sub-01_ses-01_desc-preproc_T1w.json
│   │   │   ├── sub-01_ses-01_desc-preproc_mask.nii.gz
│   │   │   └── ...
│   │   ├── dwi/
│   │   │   ├── sub-01_ses-01_desc-preproc_dwi.nii.gz
│   │   │   ├── sub-01_ses-01_desc-preproc_dwi.bval
│   │   │   ├── sub-01_ses-01_desc-preproc_dwi.bvec
│   │   │   ├── sub-01_ses-01_desc-brain_mask.nii.gz
│   │   │   ├── qc/
│   │   │   └── ...
└── ...
```

### Reports, provenance and logs

BIDS has no rule for logs or reports. qmri-neuropipe keeps them out of the
subject folders, which hold only imaging derivatives. Each kind of file has
one folder at the derivatives root:

- **Report:** `<derivatives>/reports/sub-<label>[_ses-<label>].html` (and `.pdf`
  when WeasyPrint is installed). It opens with a Quality Control section:
  brain masks over the T1w and mean b=0, T1w contours over the mean b=0
  (registration), motion plots from `*_motion.tsv` and FSL eddy output, and
  snapshots of FA, MD, T1 and other maps. Rebuild it from existing
  derivatives with `qmri-neuropipe report <derivatives> -p 01 -s 01`.
  The data it is built from is `reports/sub-*_[ses-*_]report-data.json`.
- **Provenance:** `<derivatives>/provenance/sub-<label>[_ses-<label>]_provenance.json`
  lists every output with its checksum and the run that wrote it (see
  [Reproducibility and Provenance](reproducibility.md)).
- **Run id:** each run gets an id such as `20261220-205816_1a2b3c4d`. Every
  log of that run, including those of parallel workers, goes in a folder
  with that name, so runs never overwrite each other.
- **Logs:** every log of a run is in `<derivatives>/log/<run_id>/`: the run
  log `<pipeline>.log` and each subject's `sub-*_[ses-*_]<pipeline>.log`
  with its `_provenance.json`. Nothing log-related is written inside the
  subject folders.
- **`--log-dir LOG_DIR`** (or `log_dir:` in the config, or `--log-dir` on
  the `qneuro container` launcher) puts every log in `LOG_DIR/<run_id>/`
  instead. Subject logs keep `sub-` and `ses-` in their names, so one folder
  holds all subjects without clashes. `reports/` and `provenance/` stay in
  the derivatives folder.

Runs made before this layout wrote `report.html`, `report_data.json` and
`sub-*_provenance.json` inside the session folders and logs to `log/` or
`logs/` there. Those files are left where they are; the next run reads the
old `report_data.json` once and writes the new files. The old files can then
be deleted.

`dataset_description.json` and the `log/` provenance files are described in
[Reproducibility and Provenance](reproducibility.md). Keep both with the
derivatives.

### Working Directory
Intermediate files are stored in the work directory (default: `output_dir/work` or specified via `--work-dir`). These can be massive and should be cleaned up after successful processing if space is a concern.
