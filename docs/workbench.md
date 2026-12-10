# qNeuro Workbench

The Workbench is a local app for running the pipeline, viewing images, and
reviewing QC. Start it with:

```bash
qneuro workbench            # desktop window
qneuro workbench --browser  # in your web browser at http://127.0.0.1:8051
```

It accepts connections only from this computer.

## Pipeline tab: jobs

Fill in the run configuration and press **Run pipeline** or **Dry run**. Each
press adds a job to a queue; jobs run one at a time, in the order you added
them. You can keep adding jobs while one runs.

| Control | What it does |
| --- | --- |
| **Jobs** table | The ten most recent jobs: when queued, participant, Run or Dry run, status, exit code |
| **Job** list | Pick a job to show its log. Empty = the running job, or the latest one |
| **Cancel job** | Removes the selected job if it is waiting, or stops it if it is running (with every tool it started). With no job selected, stops the running job |

Status values: `queued`, `running`, `finished`, `failed`, `cancelled`, and
`interrupted` (the Workbench closed while the job was queued or running).

**Saved logs.** Every job is saved in the derivatives directory you entered:

```text
<derivatives>/logs/workbench/
  20261210-130512_sub-01_ses-02_a1b2c3.log    command line + all output
  20261210-130512_sub-01_ses-02_a1b2c3.json   status, times, exit code
```

The list shows these saved jobs too, so earlier runs stay visible after the
Workbench restarts. Jobs started from the QC tab are listed the same way.

## QC tab: infQC decisions

Record Keep or Exclude, with a reason, for flagged diffusion volumes, then
**Save decisions**, **Dry run with decisions**, or **Run diffusion with
decisions** (the run is queued in the Pipeline tab).

Enter your name in **Reviewer** first; the Workbench keeps it for the rest of
the browser session. Each saved decision file
(`<report>-<id>_decisions.json`) records:

| Field | Content |
| --- | --- |
| `reviewer` | The name entered in Reviewer |
| `created_at` | When the decisions were saved (UTC) |
| `decisions`, `excluded` | Each decision and the resulting excluded volumes |
| `report`, `baseline` | The infQC report and settings the decisions apply to |

These are format version 2. Every save writes a new file, so earlier reviews
are kept. Version 1 files (no reviewer or time) still open and run.

## Synthetic MRI tab

Compute an image from quantitative maps and look at it in the Viewer.

1. Choose the map files. Either type a path in a map box, or use
   **Browse for maps**: go to a folder, select a file, then press the box it
   belongs in (**T1 map**, **T2 map**, **M0 map** or **ADC map**). The button
   that matches the file name (for example `T1map`, `PD`, `MD`) is
   highlighted as a suggestion; you choose. In the desktop window each map
   box also has a **Browse…** button that opens the system file dialog.
   T1, T2 and ADC maps are needed by the sequences below; M0 (proton
   density) is optional (1000 everywhere when empty).
2. Pick a sequence and set its timing. Only the settings the sequence uses
   are shown. Times use the unit of your T1/T2 maps (normally ms).
3. Press **Generate and view**. The image opens in the Viewer as the base
   image, on the maps' grid, so slicing, colour scales, overlays and figure
   export all work. **Save image** writes it as NIfTI.

| Sequence | Maps | Settings |
| --- | --- | --- |
| Spin echo (SE) | T1, T2 | TR, TE |
| Spoiled gradient echo (SPGR / FLASH) | T1 | TR, flip angle |
| Inversion recovery (IR) | T1, T2 | TR, TE, TI |
| FLAIR | T1, T2 | TR, TE, TI |
| Balanced SSFP (bSSFP) | T1, T2 | TR, flip angle |
| MPRAGE | T1 | TR, TI, flip angle |
| Diffusion-weighted (DWI) | ADC | b-value (s/mm², ADC in mm²/s) |

All maps must be on the same grid. To open the tab with maps filled in:

```bash
qneuro viewer --t1 T1map.nii.gz --t2 T2map.nii.gz --m0 M0map.nii.gz
```

## Viewer memory

The viewer keeps recently shown image frames and resampled overlays in
memory so scrolling stays fast. It keeps at most 2 GB of them; the least
recently used are dropped first. Set `QNEURO_VIEWER_CACHE_MB` before
starting the Workbench to change the limit (for example `512` on a small
laptop).

## Viewer: ROI masks

ROIs drawn in the viewer are saved on the base image's grid. The file is
written next to the target and moved into place when complete, so a failed
save never damages an existing ROI.
