# Changelog

All notable changes to qmri-neuropipe are documented here.

## Unreleased

### EPI distortion correction from a T2w

- New `dmri.preprocessing.distcorr.method: registration` (alias `t2wreg`)
  corrects susceptibility distortion without reverse phase-encoded data or
  TORTOISE. The mean b0 is warped to a T2w along the phase-encoding axis, and
  every volume is resampled once, with Jacobian modulation. Without an
  acquired T2w, SuperSynth makes one. Options are under
  `distcorr.registration`.
- `distcorr.registration.reference_image` registers to any acquired structural
  image (`T1w`, `FLAIR`, ... or a file) instead of a T2w; `acquired` picks the
  subject's T2w, else T1w, else FLAIR. A non-T2w contrast is matched to the b0
  first. Default `auto` keeps the T2w behaviour.
- A missing reference image now stops the subject before processing starts.
- `method: registration` was not recognised before: the pipeline logged
  "Unknown distcorr method" and left the data uncorrected.

### Full disk during an ANTs step

- When the disk or quota fills up while ANTs writes an image, the step now
  stops with an error that says so and removes the partial file. Before, ANTs
  reported nothing: coregistration failed with "output is corrupt/truncated",
  and other steps could pass the partial file on.

### Best b0 first

- `dmri.preprocessing.motion_correction.reference_selection.reorder: true`
  moves the best b0 to volume 0 before merging and TOPUP, so TOPUP and
  motion/eddy-current correction use the same image. b-values, b-vectors,
  diffusion timings, acquisition rows and manual outlier indices stay matched
  to their volumes. Off by default.

### Outlier removal on merged series

- Removing outlier volumes from merged runs now also removes them from Eddy's
  index file and from the per-run volume ranges used by native DRBUDDI. Before,
  both still described the full series, so Eddy received more index entries
  than volumes.

### Relaxometry

- mcDESPOT now fits with `gsc` by default instead of `src`, in the workflow, the
  Python interface and `qneuro` command line. This matches the default of the qMRI fitters.
  Set `relaxometry.modeling.mcdespot.algo: src` to keep the earlier behavior.

### Reports, provenance and logs move to the derivatives root

- Subject folders now hold only imaging derivatives.
- Reports: `<derivatives>/reports/sub-01_ses-01.html`, with the report data
  beside it as `sub-01_ses-01_report-data.json` (was `report_data.json` in
  the session folder; the old file is still read, and the tracker finds
  either).
- Provenance: `<derivatives>/provenance/sub-01_ses-01_provenance.json` (was
  in the session folder).
- HTCondor output collection keeps `reports/` and `provenance/` at the root.
- Subject/session logs and their per-run provenance files are now written to
  `<derivatives>/log/<run_id>/` beside the run log (named
  `sub-01_ses-01_<pipeline>.log`), not to `sub-*/ses-*/log/`. Subject folders
  hold no log folders. Old `log/` and `logs/` folders from earlier runs are
  left in place and can be deleted.

### Model-based eddy-current correction

- `dmri.preprocessing.eddy.method` now accepts `nifreeze` (alias `niifreeze`),
  `shoreline` and `shard`. They run the same model-based motion and
  eddy-current correction as `motion_correction.method`, instead of failing
  with "Unknown eddy current correction method". Option blocks are read from
  `motion_correction.<method>` or `eddy.<method>`.
- TOPUP is now applied after `ants`, `ants_native`, `nifreeze`, `shoreline`
  and `shard` motion correction. Before, the TOPUP field was only applied
  inside FSL Eddy, so these methods left susceptibility distortion
  uncorrected. Each volume is unwarped with the TOPUP row of its own phase
  encoding (`applytopup --method=jac`).
- `eddy.second_pass` chooses the second stage of `eddy.method: two-pass`:
  `eddy-correct` (default, unchanged), `nifreeze`, `shoreline` or `shard`.
- Workbench: the menu is now labeled "Motion and eddy-current correction" and
  shows the model-based method when a config sets it through `eddy.method`.

### Workbench review tools

- Viewer: live ROI statistics (voxels, volume, mean, SD, median, min, max)
  for the drawn ROI, per label value, or inside a mask/segmentation overlay,
  with TSV export.
- Viewer: save and open scenes (`.qneuro-scene.json`) with images, layer
  settings, cursor, frame and view options.
- Viewer: QC tab to rate each participant/session Pass, Check or Fail while
  browsing; ratings go to `<derivatives>/qc/qneuro_qc_ratings.tsv`.
- Viewer: linked views, one panel per layer with a shared cursor, and a
  Tracts tab for pyAFQ bundles and along-tract profiles.
- Pipeline page: run monitor with per-participant step progress, a filter for
  warnings and errors, and rerun from a failed step.

### Provenance, QC reports, group tables and log layout

- Reports and logs follow the BIDS-Apps layout: the report is
  `<derivatives>/sub-01_ses-01.html`; logs go in `log/<run_id>/` at the
  derivative root (run log) and in each subject folder (subject log, named
  `sub-01_ses-01_<pipeline>.log`). Older `report.html` and `logs/` files are
  left in place. `report_data.json` stays in the session folder.
- New `--log-dir` (CLI, `log_dir:` in the config, and the `qneuro container`
  launcher) puts every log in `<log-dir>/<run_id>/`.
- New output provenance manifest per subject/session,
  `sub-01_ses-01_provenance.json`: every output with its SHA-256 and the run
  that wrote it; each run with its config hash, code and container identity,
  software versions and the raw inputs with their SHA-256. Settings
  `provenance.outputs` and `provenance.checksums`.
- Software versions in provenance now cover the optional backends
  (ANTsPyNet, pyAFQ, NiFreeze, TractSeg, ...), are read from package metadata
  without importing them, are looked up once per process, and read FSL's
  version from `$FSLDIR/etc/fslversion`.
- The report opens with a Quality Control section: brain-mask and
  registration overlays, motion plots (motion tables and FSL eddy) and map
  snapshots. The relaxometry pipeline now writes the report too. New
  `qmri-neuropipe report` rebuilds a report from existing derivatives.
- New `qmri-neuropipe group-tables`: one tidy CSV of every ROI value (DTI,
  DESPOT, volumes, ...) across subjects, plus wide tables with
  `participants.tsv`/`sessions.tsv` columns joined. It reads the per-subject
  ROI tables, needs no lock and can run while subjects are processing. The
  study tracker workbook is unchanged.
- CI runs an end-to-end test on DIPY's bundled real dataset (`small_101D`):
  DTI fit, ROI statistics, report, provenance and group tables, checked
  against recorded values (`pytest -m real_data`).
- HTCondor output collection keeps the root-level report and `log/` folder in
  place.

### Workbench and viewer layout

- Page tabs are grouped as Run (Pipeline, YAML Builder, QC), View (Viewer,
  Synthetic MRI, 3D Print) and Analyze (Study, Analysis, Group Analysis,
  Tractometry).
- The BIDS directory, participant/session and derivatives directory move
  from the Pipeline page to a bar under the tabs, shown on every page.
- Viewer: each toolbar fits one row. Panels, Focus and Help sit at the right
  of the main toolbar; zoom and annotation toggles are in a "Zoom and
  annotations" menu; the ortho arrangement is in the Layout menu.
- Viewer dock tabs are Layer, View and Inspect. Selecting the base row shows
  base image settings in the Layer tab; colour bar settings are in View.
  The canvas snapshot and figure export share one camera menu.
- Faster cursor moves on the GPU canvas: the server no longer cuts Plotly
  slice images it does not show, and automatic display ranges are cached
  per file and frame.
- Page styles moved to `lib/assets/workbench.css`; unused rules removed.

### Brain masking, PyAFQ and SynthSeg fixes

- Behaviour change: `brain_masking.method: ants` now runs ANTsPyNet
  `brain_extraction` (needs the `antspynet` extra) instead of stopping with
  `NotImplementedError`. New `brain_masking.ants_modality` picks the model;
  default `t2` for diffusion b0 input, `t1` otherwise. `ants` is now offered in
  the Workbench masking menus.
- Behaviour change: PyAFQ now honours `profile` (`baby` uses BabyAFQ bundles
  and the pediatric template), `tractography_method`, `segmentation_params`,
  `cleaning_params`, `overwrite` and `n_cpus`; adds `exports` and `t1_file`.
  pyAFQ 3 needs a T1w aligned to the DWI: the step passes the coregistered T1w.
- `freesurfer.mri_synthseg(parc=True)` now adds `--parc`; it was ignored.
- New `anat.fsl_volumes`: FSL FAST tissue volumes (CSF, GM, WM, TIV) and FSL
  FIRST subcortical volumes from the preprocessed T1w, written as
  `desc-fast` / `desc-first` stats TSVs and tracker `Volume_Statistics` rows.
  Restores the FAST/FIRST volume options removed in February 2026.
- Fix the older-DIPY Synb0 import fallback (NameError).
- Remove unused code: `interfaces/qc.py`, `lib/common/stats.py`, a duplicate
  `RunLedger` in `interfaces/freesurfer.py`, and unreferenced helpers.

### Diffusion motion correction: NiFreeze, SHORELine, SHARD

- `motion_correction.method: nifreeze` (alias `niifreeze`) now works with the
  NiFreeze 0.2 API. The old step never ran: it used a removed model name
  (`b0`), read a stale context key, returned the input on any error, and
  copied unrotated b-vectors. Behaviour change: the step now realigns b=0
  volumes, keeps the acquired volume order, rotates b-vectors, writes
  `*_motion.tsv`, and fails loudly. Settings moved from top-level keys to
  `motion_correction.nifreeze`.
- New `motion_correction.method: shoreline`: SHORELine (3D-SHORE
  leave-one-volume-out prediction) on the NiFreeze engine, for any q-space
  sampling including DSI.
- New `motion_correction.method: shard`: SHARD slice-to-volume correction
  through the MRtrix3 shard-recon module.
- The `nifreeze` extra now pins `nifreeze>=0.2,<0.3` and needs Python >= 3.12.

### Python 3.13 container

- The Apptainer image moves from Python 3.10 to 3.13 (conda numpy pinned to
  2.3) and now installs the `nifreeze` and `mriqc` extras. MRIQC 26 and
  NiFreeze 0.2 resolve together (both use nitransforms 25.1).
- The `mriqc` extra is now `mriqc>=26.1` on Python >= 3.13 (was `>=24.0`
  on Python < 3.12). CI adds Python 3.13. `requires-python` stays `>=3.10`.
- FreeSurfer's Python 3.8, FSL's own conda environment and TORTOISE are
  unchanged.
- FireANTs 1.5.0 pins SimpleITK 2.2.1, which has no wheels for Python 3.12+.
  The image installs FireANTs with `--no-deps` on SimpleITK 2.5 (FireANTs
  uses only stable SimpleITK I/O calls; affine and greedy registration were
  checked). `/opt/qmri-neuropipe/pip-check.sh` runs `pip check` and waives
  only those FireANTs pins.
- TractSeg 2.10's two checkpoint loaders are patched in the image to call
  `torch.load(..., weights_only=False)`. Its pretrained weights are legacy
  pickles that PyTorch >= 2.6 refuses to load by default.
- `LICENSE` and `THIRD_PARTY_NOTICES.md` are copied into the build context
  (setuptools stops accepting missing license files after 2027-02-18).

### TOPUP input selection

- New `dmri.preprocessing.distcorr.topup_inputs` chooses which b=0 images
  TOPUP uses when the DWI has dedicated reverse-PE fieldmaps in `fmap/`:
  `all` (default, unchanged behaviour), `fmap_only` (MRtrix3 `-rpe_pair`),
  `fmap_align_b0` (MRtrix3 `-rpe_pair -align_seepi`) and `fmap_register`
  (rigidly register the same-PE fieldmap b=0 to the first DWI b=0, apply the
  transform to every fieldmap b=0, then run TOPUP). Eddy still uses `--topup`.
- `fmap_register` also accepts a fieldmap on a different grid from the DWI
  and resamples it onto the DWI grid. Its FLIRT cost and interpolation are
  set in `distcorr.fmap_registration`.
- New docs: "Choosing TOPUP inputs" in the Diffusion workflow page and
  "Fieldmaps for TOPUP" in Data Organization.

### Repository layout (roadmap Phase 4)

- Tests moved from `src/qmri_neuropipe/tests/` to a top-level `tests/` folder,
  so they are no longer installed with the package. `pytest` now collects
  `tests/` only; the golden-file regeneration commands use the new paths.
- HTCondor helpers moved from `qmri_neuropipe.examples.condor` to
  `qmri_neuropipe.hpc.condor`. The `qneuro-condor` command is unchanged
  (re-run `pip install -e .` to refresh it). The old module paths still work
  for imports and `python -m`.
- Removed stray build and cache files from `src/` (an image in
  `generated_images/`, `.ruff_cache/`, `qmri_neuropipe.egg-info/`); none were
  tracked. CI lint now also checks `tests/`.
- CI installs the `viewer`, `tracker` and `print3d` extras so the Workbench,
  tracker and 3D-print tests run instead of failing on missing `dash` or
  `openpyxl`.
- Tests no longer depend on the machine: two CLI tests ignore terminal colour
  codes, and the Workbench layout snapshot ignores the home folder.
- `qneuro container` runs a study through Apptainer/Singularity (same runner and
  options as `qmri-neuropipe container`), so every command is now under `qneuro`.
- `qmri-neuropipe` and `qmri-tools` still work unchanged. Run at a terminal, they
  print one line on stderr naming the matching `qneuro` command (never in
  scripts, logs, Condor jobs or containers; `QNEURO_NO_DEPRECATION_NOTE=1` hides
  it). The docs now use `qneuro` throughout, with an old-to-new table in Usage.
  Re-run `pip install -e .` to refresh the command entry points.
- Wider Ruff rules: whitespace (`W`), import order (`I`), Python 3.10 syntax
  (`UP`), likely bugs and simplifications (`B`, `SIM`). Fixes are code-quality
  only: docstring whitespace, sorted imports, `list`/`dict`/`X | None` type
  hints (with `from __future__ import annotations` where needed), unused loop
  variables renamed, and list defaults replaced by `None` (same default values).
  Line length and a few style-only rules stay off.
- Errors raised while handling another error now name it as the cause
  (`raise ... from err`), so tracebacks read "direct cause" instead of
  "during handling". Messages and exit codes are unchanged.
- Every `zip` states whether lengths must match. Where two lists are paired
  item by item (DWIs with masks or entities, subjects with sessions, fixed with
  moving images, sidecars with series, volumes with transforms, overlays with
  layers) a length mismatch now raises an error instead of silently dropping
  the extra items. Zips that are meant to differ in length (neighbour pairs,
  fixed key lists, DWI lists before and after a merge step) keep the old
  behaviour (`strict=False`).
- macOS: the Workbench and Viewer windows now keep the qNeuro Dock icon. macOS
  replaced the icon with Python's as the app finished launching; it is now set
  again once the window appears.
- YAML Builder shows settings only when they apply: a step's options appear
  when the step is on (TORTOISE, Eddy, infQC, Synb0, tractography, models and
  more), TORTOISE hides the Eddy settings, and workflows outside the pipeline
  plan are hidden. Dependent settings are indented under the switch that
  controls them. Runs in the browser; hidden settings stay in the YAML.
- YAML Builder: more form settings (GPU use and ID, intermediates, stop on
  error, Eddy memory and common Eddy flags, TORTOISE v4 options, TOPUP config
  and Synb0 device, alignment target and grid, DTI fit method and maps, NODDI
  backend/solver/device, CSD, MAP-MRI, tractography cutoff/lengths/filtering/TDI,
  anatomical alignment and a T1w search pattern), more steps in the step editor
  (each anatomical step, each diffusion model, MRtrix, TractSeg, pyAFQ and
  bundle analysis), a table of every documented setting for the chosen step, a
  button that inserts them as commented YAML, and a note naming keys the option
  reference does not list (for example `eddy.use_gpu`, which is not read).
  The list is generated from `docs/options_reference.md`
  (`lib/assets/options_reference.json`; a test keeps them in step).
- YAML Builder: every documented scalar setting of each step is now in the
  form, in a collapsed "More … settings" section placed directly under that
  step's own settings (DTI, DKI,
  free-water DTI, MAP-MRI, CSD, NODDI, SANDI, microglia, NEXI, denoising,
  motion correction, Eddy, TOPUP/Synb0/DR-BUDDI, alignment, tractography and
  anatomical steps), with documented choice lists for solvers, fit methods and
  algorithms. Method-specific settings show only for that method. New curated
  choices: DKI fit method, SANDI backend, microglia, NEXI and pyAFQ switches,
  FreeSurfer alignment, MRtrix `iFOD1` and `FACT`.
- YAML Builder: Open and Validate now check setting values (documented
  choices, numbers, ranges, true/false, lists) and settings that conflict
  (Eddy `mporder` without slice timing, multi-tissue CSD without `dhollander`,
  a connectome without `nodes`, header-only alignment onto the anatomical grid,
  a distortion fallback without TOPUP). Notes only; the YAML is not changed.
- YAML Builder: form controls use one pattern-matching id each and visibility
  is one class list on the form, so the browser handles hundreds of settings
  quickly (page load about 2 s and Open about 0.5 s, instead of over a minute).
  Only changed form values are sent back. Placeholder text is easier to read.
- Option reference: verified choice lists for DTI/DKI/free-water DTI fit
  methods, CSD response algorithms, NODDI distributions, denoising thresholds,
  MRtrix algorithms, streamline and connectome statistics, and every motion
  correction method with its ANTs and native settings.
- Option reference: new TORTOISE v4 and Eddy option tables; infQC keys;
  `reorient.orientation`; Synb0 `registration` and `registration_backend`
  aliases; `skull_strip` object keys; `distcorr.skull_strip`; MRtrix `tdi` and
  `act.anatomical_source`; TractSeg/pyAFQ blocks; anatomical search patterns
  and paths; FastSurfer/DeepPrep; `level`.
- Workbench tabs reordered: Pipeline, YAML Builder, Viewer, Study, QC, Analysis,
  Group Analysis, Tractometry, 3D Print, Synthetic MRI.
- Logo: the brain fills more of the icon tile (about 1.3x larger) in the Dock
  icon, browser tab icon, Workbench/Viewer header and docs.
- `interfaces/dipy.py` (2,066 lines) is now the package `interfaces/dipy/`, split
  by job: `preprocessing` (Patch2Self, MP-PCA, NLMeans, Gibbs, Synb0),
  `parallel` (fit drivers), `gnl`, `tensors`, `dti`, `dki`, `mapmri`,
  `mapmri_metrics` and `fwe_dti`. Function bodies are unchanged and every name
  is still importable from `qmri_neuropipe.interfaces.dipy`.
- The dmipy modules are now the package `interfaces/dmipy/`: `dmipy.py` became
  `dmipy/fitting.py` (re-exported by the package) and `dmipy_<name>.py` became
  `dmipy/<name>.py`. The old `qmri_neuropipe.interfaces.dmipy_<name>` paths are
  aliases of the new modules. The SANDI reference model's factory is now
  reported as `qmri_neuropipe.interfaces.dmipy.models` (`qneuro dmipy-model-info`).
- `constraints.txt` records the tested dependency versions; CI installs with
  it, and a new `Dependency audit` workflow runs `pip-audit` on push and weekly.

### Workbench and viewer (roadmap Phase 3)

- `create_workbench` (978 lines, 32 inner callbacks) split into a 39-line
  assembler plus `_workbench_layout`, `_index_string`,
  `_restrict_to_local_browser` and six `_register_*` groups (viewer shell,
  navigation, run controls, image browser, slice viewer, ROI/export).
  Callback bodies moved unchanged. A golden-record test
  (`test_workbench_structure.py`) checks five app variants for identical
  layout, page shell, callbacks (inputs, outputs, state, body source),
  client-side callbacks and routes.

- ROI masks drawn in the viewer are written beside the target and renamed
  into place, so a failed save no longer leaves a half-written file over an
  existing ROI.

- **New: Workbench job queue with saved logs.** Run and Dry run add jobs to
  a queue that runs them one at a time (buttons stay enabled while a job
  runs). Each job's command, status and output are saved under
  `<derivatives>/logs/workbench/`; the Pipeline tab lists current and saved
  jobs, shows any job's log, and can cancel a waiting or running job (whole
  process group). Jobs left queued or running by a closed Workbench show as
  `interrupted`.
- **New: infQC review records v2.** Saved decisions include `reviewer` and
  `created_at` (UTC); the QC tab has a Reviewer field kept for the browser
  session and requires it to save or run. Version 1 records still load.
- Docs: new *qNeuro Workbench* page.

- **One viewer.** Synthetic MRI moved into a new Workbench *Synthetic MRI*
  tab: choose T1/T2/M0/ADC maps, a sequence (SE, SPGR, IR, FLAIR, bSSFP,
  MPRAGE, DWI) and its timing; the image opens in the Viewer on the maps'
  grid and can be saved as NIfTI. `qneuro viewer --t1/--t2/--m0/--adc` now
  opens this tab. Removed the separate Plotly viewer (`lib/plotly_viewer.py`)
  and the unused napari viewer (`lib/viewer.py`). Sequences now require their
  maps (SE/IR/FLAIR/bSSFP need T2; the old viewer silently used zeros).

- **Synthetic MRI: live preview and corrected MPRAGE.**
  - The image is shown in the Synthetic MRI tab and updates as settings
    change (one slice is computed per update, a few ms). Each setting is a
    slider with a number box; choosing a sequence fills in typical 3 T
    values. *Open in Viewer* and *Save image* use the full volume.
  - MPRAGE now uses the steady-state magnetization-prepared gradient-echo
    model (inversion, delay, readout train, delay) with new echo spacing and
    readout-pulse settings; TR is the inversion repetition time and TI the
    time to the k-space centre. The old formula (IR magnitude × sin α) gave
    wrong contrast. Verified against a pulse-by-pulse simulation.
  - IR works without a T2 map (T2 decay ignored).
  - The preview shows the three planes (or one) with the Viewer's
    orientation, L/R, P/A, I/S letters, crosshairs, row/column/grid layout,
    and a slice slider per plane.
  - Layout: sequence and settings in a compact bar above the image; image
    controls (Viewer icon buttons for view, plane, layout, crosshairs,
    letters; slice sliders) in the sidebar; maps and open/save in collapsible
    sections. The image fills the window height.
  - Click or drag on the Synthetic MRI preview to move the crosshairs, and
    scroll to step slices, using the Viewer's pointer navigation.
- qNeuro logo (midline brain with the corpus callosum and fibres drawn as
  myelinated axons in diffusion direction colours): Workbench and Viewer header, browser tab icon, desktop window
  and Dock icon, docs and README. The browser tab title is now "qNeuro
  Workbench" or "qNeuro Viewer".
  - T1/T2 maps in seconds and ADC maps in 10⁻³ mm²/s are detected and
    converted (or set the unit).
- Synthetic MRI tab: **Browse for maps** panel (folder, subfolders, file
  list) with one button per map box; the button matching the file name is
  highlighted. Desktop window adds **Browse…** to each map box.
- Viewer image cache is now limited by memory (default 2 GB,
  `QNEURO_VIEWER_CACHE_MB`) as well as count; before, 8 frames were kept
  whatever their size.
- Workbench pages (Viewer study images, 3D Print, Tractometry, QC) find a
  participant's files with one shared helper (`workbench_discovery`). All
  now skip hidden folders and list each file once.

### Pipeline hardening (roadmap Phase 2)

- **Removed `Dockerfile`.** It had fallen about four months behind
  `Apptainer.def` (no FireANTs, no baked-in model weights). `Apptainer.def`
  is the one supported image. Docker stays available as a runtime for
  FastSurfer, DeepPrep and fMRIPrep.
- **Fix:** fMRIPrep via Docker ran `docker run --rm -it`; commands run with
  captured output have no terminal, so Docker stopped with "the input device
  is not a TTY". The command is now `docker run --rm`.
- **Container build manifest and download pins.** `Apptainer.def` downloads
  micromamba, the FSL installer, FreeSurfer, SuperSynth and Convert3D
  through one helper that records each URL and SHA-256 and, when a
  `*_SHA256` build argument is set, stops on a mismatch. `MICROMAMBA_VERSION`
  and `FSL_VERSION` can be pinned. The image now records its exact conda and
  pip packages, FSL/FreeSurfer versions and model-weight checksums under
  `/opt/qmri-neuropipe/build-manifest/`. Defaults (`unpinned`, `latest`)
  build the same software as before.
- `core/threads.py`: one helper (`set_thread_env`, `thread_env`) and named
  variable groups replace ~50 hand-written thread-count environment writes
  in the CLI, `run_cmd`, ANTs, DIPY, dmipy and registration code. Each site
  sets the same variables to the same values as before.
- **New: parallel timeouts and retries.** `parallel.timeout_hours` (default
  none) stops a subject that runs too long, together with every tool it
  started (its own process group), and reports it as `timed_out`.
  `parallel.retries` (default 0) reruns failed or timed-out subjects after
  the batch. Attempts are logged, listed in the run summary, and recorded in
  provenance (`runtime.scheduler`). With both unset, the runner behaves as
  before (one process pool, one attempt). The pool and UI loops were also
  merged into one code path.
- **Fix (study tracker):** the live tracker object and the YAML `tracker:`
  section were stored under one key. Setting the tracker at start-up erased
  `tracker.enabled`, so the end-of-subject update (QC metrics, ROI stats,
  model fits, atlases) was skipped; with no tracker file yet it failed with
  `'dict' object has no attribute 'excel_path'`. `to_dict()` also dropped the
  section, so parallel workers ran with the tracker off. The live tracker is
  now held apart from the configuration store; `to_dict()` keeps the
  `tracker:` settings and never includes the live object.
- **Fix (study tracker):** outlier volume counts from the outlier-removal step
  are now used when no `*desc-outliers_stats.json` files exist; before, zeros
  were written first and the real counts were ignored. Stats files still win.
- `TrackingStep.run` (study tracker update, ~490 lines) split into a
  ~40-line orchestrator plus named phases: baseline metadata, per-modality
  statuses, atlases, model fits, QC metrics (outlier files, eddy_quad,
  report fallback, context, scan metadata, outlier slices), report details
  and ROI stats. Lookup tables (`STEP_STATUS_COLUMNS`, `EDDY_QUAD_METRICS`,
  `DIFFUSION_MODEL_DIRS`) are module constants. No behavior change: a
  221-scenario golden-record test (`test_tracking_step_characterization.py`,
  94% line coverage) records every tracker call and passes before and after.
- **BIDS entities (behavior change):**
  - Output names use the BIDS 1.11.2 entity order with `desc-` last
    (`..._run-2_flip-3_desc-preproc_VFA`, was `..._run-2_desc-preproc_flip-3_VFA`).
    Derivatives whose names include `echo-`, `flip-`, `inv-`, `mt-`, `part-`
    or `chunk-` get new names, so existing ones are recomputed on rerun.
  - All BIDS entities are now recognized (`part-`, `proc-`, `hemi-`, `res-`,
    `label-`, ...), so files that differ only by them no longer share an
    output name. Non-BIDS keys are still ignored; no optional entity is added.
  - Inputs (DWI, T1w/UNIT1, T2w, other anat, relaxometry) are found in BIDS
    entity order with numeric runs (`run-2` before `run-10`). DWI order was
    previously random per process, so merged volume order could differ
    between reruns.
  - The merged DWI keeps only entities shared by all inputs (it was named
    after the first input's `run-`/`acq-`).
  - `bids_collect_series` groups on all entities, so `echo-`/`part-`/`inv-`
    variants no longer overwrite each other.
- Tests for eddy `acqparams.txt`/`index.txt` with mixed phase-encoding runs.
- **Behavior change:** anatomical brain masking now defaults to `synthstrip`
  when `anat.preprocessing.brain_masking.method` is not set. The old default,
  `ants`, was never implemented (it produced no mask, and after Phase 1 it
  raised an error). Configs that name a method are unaffected.
- Derivative `dataset_description.json` now records `CodeURL` and, inside
  an Apptainer image, `GeneratedBy[].Container` (`Type: apptainer`, `URI`,
  and `Tag: sha256:<digest>`). An existing file is refreshed when the
  package version, code URL or container differ; only this pipeline's
  `GeneratedBy` entry changes and every user-written field is kept. Files
  that are unreadable or name no qmri-neuropipe entry are left as they are.
- Documentation: new *Reproducibility and Provenance* page (provenance
  files, derivative metadata, container isolation, paths with spaces) and a
  Changelog page; Getting Started, CLI guide, registration, SOP and
  migration pages are now in the table of contents; in-page section links
  resolve; masking tables say `ants` is not implemented; API pages point at
  the current `lib.common` denoise/gibbs/bias modules.
- External commands now keep paths with spaces or quotes as one argument.
  `run_cmd` splits command strings with `shlex.split`, but most wrappers
  built them with unquoted f-strings or `" ".join(...)`, so a path such as
  `My Study/sub 01/...` broke into several arguments. Every interpolated path
  in the FSL, FreeSurfer, c3d, dcm2niix, dcm2bids, MRtrix (`tensor2metric`),
  TORTOISE, TractSeg, MRIQC and fMRIPrep wrappers, and in segmentation,
  denoising, import, resampling, coregistration and relaxometry steps, now
  goes through `quote_arg` (new in `core.run`) or `shlex.join`. Ordinary
  paths are unchanged, so command strings for normal data are byte-identical.
  Free-form `extra_args` and config-supplied `custom_args` are still passed
  as written.
- `interfaces.ants` no longer uses `shell=True`; `antsApplyTransforms`
  collapse commands are built as argument lists.

- `CoregistrationStep.run` (1,287 lines) is split into named phases that
  share one `_CoregRun` state object: input resolution, output planning,
  estimation images, output grid, skip check, registration options,
  register-and-apply (one method per backend for MRtrix and native
  application), b-vector rotation, result, verification, mask, transform
  records and context. `run()` is now 40 lines; no method exceeds 87.
  The `locals()` lookups are gone. No behavior change.
- New characterization suite (`tests/test_coregistration_characterization.py`)
  pins 177 scenarios (method x input x backend x resolution x mode, plus
  registration pairs, skull stripping, masks, reruns, bbregister, BBR,
  inferred targets and timing sidecars) against a golden record generated
  from the code before the split. It covers 80% of the original method.

### Traceability and visible failures (roadmap Phase 1)

- Each subject/session run now writes `<log name>_provenance.json` beside its
  log in `sub-*/[ses-*]/logs/`, on success and on failure. It records the
  steps run, their parameters and commands, SHA-256 checksums of file inputs
  and outputs, the resolved configuration and its SHA-256, the package version
  and git commit, and the container image and digest. Writing it never stops
  a run.
- File checksums in provenance use SHA-256 instead of MD5.
- `container_runner` hashes the SIF once (cached in
  `~/.cache/qmri-neuropipe/container_sha256.json` until the file changes) and
  passes `QMRI_CONTAINER_IMAGE` and `QMRI_CONTAINER_SHA256` into the container.
  Dry runs skip the hash.
- **Behavior change:** `container_runner` now runs containers with
  `--cleanenv` and `--containall` by default, so host environment variables,
  `$HOME` and host `/tmp` no longer reach the run. Use `--no-cleanenv` or
  `--no-contain-all` (or `cleanenv: false` / `contain_all: false` in a
  settings file) to opt out. `--cleanenv` and `--contain-all` are still
  accepted.
- **Behavior change:** `mask.method: ants` now raises `NotImplementedError`
  instead of silently returning without a mask. Existing outputs from an
  earlier run are still reused.
- **Behavior change:** `dcm2bids(force_dccm=True)` now raises a clear
  `ValueError`; it used to pass `--forceDccm`, which dcm2bids does not accept.
- Fixed: comparing a flagged volume in the Workbench QC tab crashed with
  `NameError: dcc`.
- Removed an unused import in `workflows/pipelines/anat.py`, so Ruff passes
  in CI again.
- 29 `except: pass` sites now log what failed. Paths that change processing
  (unreadable headers treated as 3D, unreadable sidecars treated as empty,
  FreeSurfer mask derivation, stale split outputs, PDF reports) log at
  WARNING; cleanup and fallback paths log at DEBUG. Control flow is unchanged,
  except that a bare `except:` no longer swallows Ctrl-C.

### dmipy 2.x backend

- Replaced the legacy `dmipy>=1.0` integration with the supported
  `dmipy-fit>=2.3,<2.4` analytical fitting backend.
- Added installation profiles for native CPU, JAX CPU, and CUDA 12 JAX
  execution.
- Added `--solver`, `--device`, `--gpu-device`, optimizer batching, persistent
  JAX compilation caching, compile diagnostics, and liveness heartbeats.
- Added a registry-driven `fit-dmipy` command and integrated pipeline support
  for running multiple allow-listed dmipy models.
- Added model inspection commands and construction, simulation, forward-parity,
  and synthetic optimizer-recovery merge gates.
- Migrated NODDI, SANDI, and microglia fitting through shared dmipy model
  factories and execution infrastructure.
- Added the Garcia-Hernandez et al. microglia/astrocyte activation model using
  dmipy's finite-pulse S4 Gaussian-phase sphere implementation.
- Added separate small-delta, big-Delta, and echo-time acquisition inputs for
  timing-sensitive and multi-echo models.
- Added voxel-parallel gradient-nonlinearity correction for compatible JAX
  full-signal models.
- Added model-independent BIDS-style derivative names and JSON provenance
  sidecars.
- Added atomic completion manifests that invalidate incomplete, modified, or
  configuration-mismatched registry fits.
- Explicitly disabled dmipy-fit 2.3 NEXI JAX fitting because its released JAX
  parameterization is inconsistent with the native model.

### Licensing

- Adopted `AGPL-3.0-only` for qmri-neuropipe.
- Added third-party notices for the dual-licensed dmipy 2.x packages used under
  their AGPL terms.
