# qNeuro Workbench

The Workbench is a local app for running the pipeline, viewing images, and
reviewing QC. Start it with:

```bash
qneuro workbench            # desktop window
qneuro workbench --browser  # in your web browser at http://127.0.0.1:8051
```

It accepts connections only from this computer.

Page tabs are grouped as **Run** (Pipeline, YAML Builder, QC), **View**
(Viewer, Synthetic MRI, 3D Print) and **Analyze** (Study, Analysis, Group
Analysis, Tractometry). The bar under the tabs holds the BIDS directory,
participant/session and derivatives directory; every page uses them.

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

**Run monitor.** Under the jobs table, one row per participant/session shows
its latest run: status, a progress bar, steps done and the current step or the
last error. Steps are read from the job log (each step logs `Starting …`,
`… completed successfully` or `… failed`). The progress bar appears once the
same pipeline has finished for any participant, because that run sets the
expected number of steps.

| Control | What it does |
| --- | --- |
| Participant link | Shows that job's steps and log |
| **Rerun from step** | Queues the job's command again, for real, with `--rerun-from-step <step>`. The failed step is chosen for you |
| **Show only warnings and errors** | Filters the job log |

## YAML Builder tab

The form sets the common choices for each workflow: pipelines and resources
(threads, GPU, intermediates), masking, diffusion preprocessing (Eddy, TOPUP
and Synb0, TORTOISE v4), models (DTI, NODDI, CSD, MAP-MRI), tractography, and
anatomical and relaxometry steps. Every step accepts more settings than the
form shows, including options passed straight to FSL Eddy, MRtrix, ANTs, DIPY,
dmipy and TORTOISE.

The form only shows what applies to the current choices. A step's options
appear when the step is turned on (for example the TORTOISE settings once
TORTOISE is selected, the Eddy settings once Eddy is the motion correction,
or the infQC model folder once infQC is the outlier method). Groups and
settings for workflows that are not in the pipeline plan are hidden;
anatomical settings stay visible for diffusion plans because the diffusion
workflow runs anatomical preprocessing. Hiding a setting never removes it from
the YAML.

Each step also has a collapsed **More … settings** section, placed right
under that step's own settings (for example **More DTI settings** under the
DTI choices, or **More Eddy settings** under the Eddy flags), with every other documented
setting for that step: solvers, fit methods, algorithms, thresholds and
backend-specific options. Choices come from the option reference, and a
method's own settings appear only for that method (for example the DIPY-only
DTI settings, the dmipy-only NODDI settings, or the ANTs settings for ANTs
motion correction). Leave a field empty to keep the pipeline default shown in
it.

Under **All settings for a step**, choose a step to see every documented
setting with its type, default and description. **Insert all settings as
comments** writes them into the step editor as commented YAML, nested the way
the file needs them. Uncomment the lines you want, set the values, and choose
**Apply step settings** to merge them into the main YAML. The list comes from
the [Pipeline Option Reference](options_reference.md), so the two always match.

When you open or validate a YAML, the Builder names any key that the option
reference does not list, for example a misspelt key or
`dmri.preprocessing.eddy.use_gpu` (Eddy follows the global `use_gpu` and
`gpu_ids`). The pipeline may ignore such keys. Keys inside pass-through blocks
such as `eddy.options` or `solver_kwargs` are not checked, because the backend
defines them.

Open and **Validate** also check the values of the settings that are set:

- a choice that is not one of the documented options (for example an unknown
  DKI fit method or tracking algorithm);
- a number, whole number, true/false or list in the wrong form, or a number
  outside its documented range;
- settings that do not work together, for example Eddy `mporder` without
  `slspec` or `json: true`, multi-tissue CSD with a response algorithm other
  than `dhollander`, a connectome without `nodes`, header-only alignment onto
  the anatomical grid, or a distortion `fallback` with a method other than
  TOPUP.

These notes appear under **Check these values** and do not change the YAML.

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

Compute an image from quantitative maps. The image is shown in the tab and
updates as you change the sequence, a setting, or the slice.

1. Choose the map files. Either type a path in a map box, or use
   **Browse for maps**: go to a folder, select a file, then press the box it
   belongs in (**T1 map**, **T2 map**, **M0 map** or **ADC map**). The button
   that matches the file name (for example `T1map`, `PD`, `MD`) is
   highlighted as a suggestion; you choose. In the desktop window each map
   box also has a **Browse…** button that opens the system file dialog.
   M0 (proton density) is optional (1000 everywhere when empty).
2. **T1/T2 map unit**: *Detect* reads maps with a median under 20 as
   seconds and converts them to ms; choose *ms* or *s* to override. ADC maps
   in 10⁻³ mm²/s (values near 0.8) are converted to mm²/s. The message under
   the image says which units were used.
3. Pick a sequence. Its typical 3 T settings are filled in; change them with
   the slider or type a value in the box (the box accepts values beyond the
   slider's range). Only the settings the sequence uses are shown. Times are
   in ms.
4. The sequence and its settings sit in a bar above the image; the image
   controls are in the sidebar under **Display**, with the Viewer's icon
   buttons: three planes or one plane (then **S**, **C** or **A**), the
   three-plane layout (row, column or grid), crosshairs, and orientation
   letters, plus a slice slider per plane. Click or drag on an image to move
   the crosshairs (the other planes follow), and scroll over an image to step
   through its slices. Images use the Viewer's display
   orientation (closest to RAS, neurological: the subject's left on the
   left), with L/R, P/A and I/S letters at the edges; letters are hidden for
   oblique grids, as in the Viewer. Hover a setting's name for its full
   description. The image fills the window height; the column layout or one
   plane gives the largest images in a wide window.
5. Under **Open or save**, **Open in Viewer** shows the full volume in the Viewer (on the maps'
   grid, with all viewer tools). **Save image** writes the full volume as
   NIfTI.

| Sequence | Maps | Settings | Typical values filled in |
| --- | --- | --- | --- |
| Spin echo (SE) | T1, T2 | TR, TE | 500, 15 |
| Spoiled gradient echo (SPGR / FLASH) | T1 | TR, flip angle | 20, 25° |
| Inversion recovery (IR) | T1; T2 optional | TR, TE, TI | 5000, 10, 700 |
| FLAIR | T1, T2 | TR, TE, TI | 9000, 100, 2500 |
| Balanced SSFP (bSSFP) | T1, T2 | TR, flip angle | 5, 50° |
| MPRAGE | T1 | TR, TI, flip angle, echo spacing, readout pulses | 2300, 900, 9°, 7, 176 |
| Diffusion-weighted (DWI) | ADC | b-value (s/mm²) | 1000 |

**IR without T2.** When no T2 map is given, T2 decay is ignored
(exp(−TE/T2) = 1), so the image shows T1 and M0 contrast only.

**MPRAGE model.** The signal is the steady-state magnetization-prepared
gradient-echo model (Deichmann et al., NeuroImage 2000): each cycle is an
inversion, a delay, a train of *readout pulses* excitations at the *flip
angle* spaced *echo spacing* apart, and a delay before the next inversion.
*TR* is the time between inversions and *TI* the time from inversion to the
centre of k-space (the middle of the train, linear ordering). TI must be at
least half the train and TR at least TI plus half the train. T2* decay is
ignored. The result matches a pulse-by-pulse simulation to machine precision
and gives WM > GM > CSF at the typical settings.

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

## Viewer: ROI statistics

Open **ROI stats** in the bottom panel. The table updates after each stroke
you draw (press **D**) and when layers or the frame change. Each drawn label
value (the **#** box) is its own region. Choose a mask or segmentation overlay
instead of the drawing to get statistics inside it (one region per label).
Values are read on the base image's grid, as the viewer shows them; hidden
layers are included, overlays on another grid need display resampling.
**Save table…** downloads the rows as TSV.

## Viewer: scenes

**File > Scenes** saves the images, layer settings, cursor, frame and view
options to a `.qneuro-scene.json` file and opens it again. Paths are stored
absolute and relative to the scene, so a scene kept inside a study folder
opens after the folder moves. Missing files are listed and left out.

## Viewer: QC ratings

The **QC** dock tab rates the selected participant/session Pass, Check or
Fail with notes. **Save and next** moves to the next participant; with
**Open the same images for each participant** ticked, the viewer opens the
same files for that participant (matching `sub-`/`ses-` labels). Ratings are
kept in one table, one row per participant, session and reviewer:

```text
<derivatives>/qc/qneuro_qc_ratings.tsv    participant_id, session_id, reviewer, rating, notes, image, rated_at
<derivatives>/qc/qneuro_qc_ratings.json   column descriptions
```

## Viewer: linked views and pyAFQ tracts

**Layout > Linked views** (or **L**) adds one small panel per layer under the
GPU canvas, each on its own voxel grid. Moving the cursor in any panel moves
it in all of them and in the main view, in the browser, so it stays real-time.
Layers on a different grid, which the main view rejects, still get a panel.
Up to six panels are shown.

The **Tracts** bottom tab finds the selected participant's pyAFQ outputs
(any `*afq*` folder under the derivatives or models directory, or a folder you
enter). Tick bundles and press **Show bundles** to draw them as streamlines,
one colour per bundle; the profile plot uses the same colours. A group
profiles CSV (with `subjectID`) is drawn as the group mean ± SD with this
participant on top.
