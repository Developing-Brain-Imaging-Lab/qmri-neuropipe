# Diffusion motion and eddy-current correction

The diffusion preprocessing workflow accepts a unified
`dmri.preprocessing.motion_correction.method` setting for individual motion
backends, plus a top-level `dmri.preprocessing.tortoise_v4` stream for the
integrated TORTOISE preprocessing chain:

- `eddy`: existing FSL eddy backend. Set `reference_selection.enabled: true`
  to pass the native optimal b0 index through `--ref_scan_no`.
- `tortoise_v4`: TORTOISEV4 `TORTOISEProcess`. Earlier neuropipe outputs are
  passed explicitly with `--up_data`, `--ub`, and `--uv`; JSON files are staged
  beside their matching NIfTI files as required by v4. Corrected TORTOISE
  `.bvals/.bvecs` are returned as a normal `DWIFile`.
- `ants`: rigid volume motion correction with finite-strain b-vector rotation.
- `ants_native`: experimental local motion/eddy backend using ANTs affine
  volume registration and optional overlapping-slice-group-to-volume rigid
  refinement. The affine rotation component is extracted with polar
  decomposition and converted from ANTs LPS physical coordinates to NIfTI
  voxel coordinates before rotating FSL bvecs.
- `nifreeze` (alias `niifreeze`): NiFreeze 0.2 leave-one-volume-out
  correction. A DIPY model fit to the other volumes predicts each held-out
  volume; ANTs registers the volume to the prediction. `models: auto` picks
  DTI (single-shell), DKI (multi-shell) or GQI (DSI).
- `shoreline`: the NiFreeze engine with a 3D-SHORE predictor, as in QSIPrep's
  SHORELine (Cieslak et al., 2021). Works for any q-space sampling, DSI
  included. Two passes by default.
- `shard`: SHARD slice-to-volume reconstruction (Christiaens et al., 2021)
  through the MRtrix3 `shard-recon` module.

The native b0 selector is TORTOISE-inspired. It finds all volumes at or below
`b0_threshold`, aligns their foreground centers, evaluates pairwise local
squared normalized cross-correlation, writes the best pair average, and uses
one member of that pair as the zero-based reference index. Selection metrics
are written to `optimal_b0_selection.json`.

`reference_selection.reorder: true` runs the same selector on the input series,
before merging and TOPUP, and moves the chosen b0 to volume 0. Every backend
then uses volume 0 as its reference instead of selecting again.

For slice-to-volume ANTs correction, a single 3xN FSL bvec table can represent
only the global volume rotation. The backend therefore also writes
`*_slicewise.bvec.npy` with shape `(volume, slice, xyz)` and records its path in
the JSON sidecar. Conventional downstream models continue to receive the
globally rotated FSL bvecs; slice-aware/voxelwise models can consume the
slicewise table.

TORTOISEV4 is incompatible with TORTOISEV3. This integration targets the v4
executables `TORTOISEProcess` and `TORTOISEProcess_cuda`.

## Complete TORTOISEV4 workflow

The adapter can let TORTOISE own the full preprocessing and final-data chain:

```yaml
dmri:
  preprocessing:
    tortoise_v4:
      denoising: for_final
      gibbs: true
      drift: linear
      correction_mode: quadratic
      slice_to_volume: true
      repol: true
      synb0_repol_policy: disable
      niter: 3
      nthreads: 8
      epi: DRBUDDI
      use_reverse_pe: true
      coregistration_to_anatomy:
        enabled: true
        reference: auto
        output_resolution: anatomical
      output_data_combination: JacConcat
      output_signal_redist_method: LSR
```

The presence of the top-level block enables the stream unless `enabled: false`
is set. The older `motion_correction.method: tortoise_v4` plus nested
`motion_correction.tortoise_v4` form remains a compatibility alias.

`nthreads` overrides the pipeline-wide `n_cpus` value for TORTOISE only. The
runner exports OpenMP, ITK, MKL, and OpenBLAS limits, including the hard
`OMP_THREAD_LIMIT` ceiling for TORTOISE's internal OpenMP configuration.

All images passed to TORTOISEProcess are staged as uncompressed `.nii` files,
including up/down DWI data, structural images, and the reorientation target;
the original `.nii.gz` files are not modified. TORTOISE is also given an
uncompressed output path. After it finishes successfully, neuropipe atomically
gzips and validates the image as a 4D NIfTI before exposing the final `.nii.gz`
to downstream steps. This avoids TORTOISE V4 compressed-NIfTI compatibility and
output-content/filename-extension mismatches.

The desired voxel-axis convention is explicit and defaults to RAS:

```yaml
dmri:
  preprocessing:
    reorient:
      enabled: true
      orientation: RAS  # Any valid code, for example LAS, LPS, or RPI
```

`target_orientation` is accepted as an alias for `orientation`. This is a
lossless axis permutation/flip based on the NIfTI affine, similar in purpose to
`fslreorient2std`; it is not registration or normalization to a template.

When reorientation and the TORTOISE stream are both enabled, neuropipe keeps
the acquired 4D DWI orientation for TORTOISE input and delegates the requested
orientation to TORTOISE's final-output `--reorientation` reference. TORTOISE
assumes that `SliceTiming` describes NIfTI axis 3 during
input processing; permuting the acquired slice axis before TORTOISE can make it
pad or crop the DWI to the number of timing entries. The final reference is a
3D b0 derived from the input and permuted/flipped without resampling, so its
matrix, resolution, affine, and field of view remain data-driven. Neuropipe
also rejects an input timing/axis mismatch before TORTOISE can crop it.

When TORTOISE owns a stage, neuropipe skips its duplicate denoising, Gibbs,
resampling, distortion-correction, and anatomical-coregistration steps. Native
opposite-PE series remain separate and are passed as `--up_data/--down_data`.
For `epi: DRBUDDI`, native reverse-PE input is inferred when neither reverse-PE
nor Synb0 behavior is specified explicitly.

For a single acquired PE series, a generated Synb0 can be passed as the
DRBUDDI down image:

```yaml
dmri:
  preprocessing:
    tortoise_v4:
      synb0:
        anatomical_input: auto
        registration: direct
        registration_backend: synthmorph
        # SynthMorph uses rigid T1w-to-DWI and affine T1w-to-MNI models by
        # default. Optional global or stage-specific linear overrides:
        # synthmorph_model: affine
        # synthmorph_rigid_model: rigid
        # synthmorph_affine_model: affine
        # synthmorph_register_args: ""
```

`registration_backend` accepts `fsl`, `ants`, or `synthmorph`
(`mri_synthmorph` is also accepted as an alias). SynthMorph produces explicit
forward and inverse linear transforms, which are converted to ITK format before
the existing Synb0 transform chains are applied. Deformable SynthMorph models
are intentionally rejected here because Synb0 requires composable linear
T1w-to-DWI and T1w-to-MNI transforms.

The presence of `synb0` enables it unless `enabled: false` is set and implies
`epi: DRBUDDI`. When a synthetic reverse-PE series is generated, the adapter
requires `JacSep`, returning only the corrected acquired up series to downstream
modeling rather than merging or concatenating derived duplicate signal.

For cohorts containing a mix of acquired reverse-PE pairs and single-direction
datasets, set `synthetic_reverse_pe.fallback_only: true`. The workflow then uses
the acquired up/down pair whenever one is detected and generates the synthetic
reverse-PE input only when no native pair exists. Synb0 remains available as the
DRBUDDI structural reference in both branches. Without `fallback_only`, synthetic
mode retains its strict behavior and rejects datasets with acquired reverse-PE
groups.

```yaml
dmri:
  preprocessing:
    tortoise_v4:
      epi: DRBUDDI
      synb0:
        enabled: true
      synthetic_reverse_pe:
        enabled: true
        fallback_only: true
```

TORTOISE V4.1.1 segfaults in its final WLLS outlier model when `repol` is used
with a b0-only Synb0 down series. The adapter therefore defaults
`synb0_repol_policy` to `disable`, logs the change, and records requested versus
applied outlier replacement in the output JSON. `error` fails before execution;
`allow` preserves the raw TORTOISE behavior for testing newer releases. The
equivalent nested spelling is
`synthetic_reverse_pe.repol_policy: allow`. Native
reverse-PE DWI pairs continue to support `repol: true` normally.

An opt-in full-series mode can instead unwarp the acquired DWI with the
Synb0-derived TOPUP field and forward-warp every volume with the opposite PE
sign. It copies the acquired b-values and b-vectors to the synthetic series, so
DRBUDDI receives matching full-shell up/down inputs and TORTOISE `repol` remains
enabled by default for this explicitly experimental mode:

```yaml
dmri:
  preprocessing:
    tortoise_v4:
      epi: DRBUDDI
      repol: true
      niter: 3
      synb0:
        enabled: true
      synthetic_reverse_pe:
        enabled: true
        series_mode: full_dwi
```

The undistorted Synb0 b0 is still passed separately as DRBUDDI's structural
reference, and `JacSep` ensures the synthetic volumes are not concatenated into
the final modeling DWI. The separately corrected synthetic series is retained
with a `_down` suffix for QC. This mode is not equivalent to an acquired reverse-PE
series: both PE streams contain the same underlying signal, motion, dropout,
and outliers. It can exercise DRBUDDI/repol with a complete gradient table, but
it adds no independent information and cannot restore signal absent from the
acquired data. Outputs record `StatisticallyIndependentAcquisition: false` and
must be treated as experimental in QC and analysis.

For genuinely acquired reverse-PE DWI pairs, the adapter explicitly requests
TORTOISE's native `Merge` default. Matching up/down B-matrices are combined into
one corrected series; TORTOISE can fall back to `JacConcat` when they differ.
Set `output_data_combination: JacSep` to retain acquired up/down series
separately instead. The corrected down series is preserved with a `_down`
suffix, while the acquired up series remains the pipeline's downstream DWI.

`epi: T2Wreg` instead performs TORTOISE's b0-to-undistorted-T2W susceptibility
correction. `t2w_fallback.source: auto` (the default) prefers an acquired T2w;
when none exists, it runs `mri_super_synth` on the selected T1w or other
anatomical scan and converts the synthesized T2w to NIfTI. Set the source to
`synthesized` to prefer SuperSynth even when an acquired T2w exists, or to
`acquired` to prohibit synthesis.

For `epi: DRBUDDI`, set `t2w_fallback.use_for_drbuddi: true` to pass the same
selected T2w as TORTOISE's structural input. This works with native reverse-PE
data and with a Synb0-generated down image. If no acquired or synthesized T2w
is available, DRBUDDI uses the selected T1w instead; if neither structural is
available, correction continues without the optional structural input.
Explicit `structural_file` remains the highest-priority override. `T2Wreg`
remains strict and still requires an undistorted T2-weighted image.

Any acquired or synthesized anatomy passed to TORTOISE can be skull-stripped
privately with `structural_brain_masking.enabled: true`. `method` accepts the
pipeline's structural masking backends, including `synthstrip`, and `apply_to`
can be `structural`, `reorientation`, `all`, or a list. The source image remains
unchanged, image geometry is verified after masking, and the generated brain
image and mask are recorded in the processing context. For example:

```yaml
structural_brain_masking:
  enabled: true
  method: synthstrip
  apply_to: [structural, reorientation]
```

`coregistration_to_anatomy.output_resolution: native` passes the original DWI
voxel sizes and matrix dimensions to TORTOISE. `anatomical` passes the selected
anatomical reference's voxel sizes, matrix dimensions, and orientation. The
final-grid reference is selected independently from the T2w used for EPI
correction when an explicit reference is requested. With `reference: auto`, the
acquired or synthesized T2w selected for TORTOISE EPI correction is preferred
for `--reorientation`; only when no selected T2w exists does it fall back to the
other anatomical inputs. Set `reference: synthesized` to require creation or
reuse of the SuperSynth T2w. With `output_resolution: anatomical`, the selected
reference also defines the exact output grid.

TORTOISEV4 does not expose a direct input for an FSL topup field or a
conventional fieldmap in Hz; use DRBUDDI, Synb0-as-reverse-PE, or T2Wreg.

## Post-TORTOISE Synb0 and Topup

For a single acquired phase-encoding direction, neuropipe can let TORTOISE own
denoising, Gibbs correction, motion/eddy correction, slice-to-volume motion,
and outlier replacement, then run Synb0 and FSL Topup afterward:

```yaml
dmri:
  preprocessing:
    tortoise_v4:
      denoising: for_final
      gibbs: true
      drift: linear
      correction_mode: quadratic
      slice_to_volume: true
      repol: true
      epi: off

    distcorr:
      method: synb0
      application: post_tortoise
      apply_method: jac
      synb0:
        registration_backend: ants
```

The resulting order is `TORTOISEProcess`, Synb0 estimation from the corrected
DWI, `topup`, and `applytopup`. The acquired b0 is deliberately the first Topup
input and `applytopup` uses acquisition row 1. TORTOISE's corrected b-values and
b-vectors are retained because susceptibility unwarping does not add a rigid
gradient rotation.

This mode performs a second interpolation during `applytopup`. It requires
`tortoise_v4.epi: off`, exactly one post-TORTOISE DWI stream, and an anatomical
image for Synb0. Native reverse-PE input is not yet supported in this mode; it
requires separately processing and retaining aligned up/down TORTOISE streams
before Topup estimation and application.

## infQC volume scoring

The published [infQC checkpoint](https://github.com/jmweaver-uw/infQC_pub)
scores each acquired DWI volume before merging, reorientation, or motion
correction. Install TensorFlow in the pipeline environment and make a local
copy of the checkpoint directory (the upstream example uses `models/fold1`).
For container runs, mount that directory and use its in-container path.

```yaml
dmri:
  preprocessing:
    outliers:
      enabled: true
      method: infqc
      model_path: /models/infQC_pub/models/fold1
      threshold: 0.5
      batch_size: 1
      remove: false
```

The CPU inference step normalizes intensities per volume and uses centered
cropping or zero padding on the native voxel axes to produce the model's
128 × 128 × 70 input. Scores and zero-based indices are written to
`sub-*/[ses-*/]dwi/qc/*_infqc.tsv`. A score strictly above the threshold is
flagged. Set `remove: true` to exclude flagged volumes and their corresponding
gradient and timing entries before further processing. A series that would
lose all its b=0 volumes requires review. With `skip_existing: true`, infQC
reuses verified reports and any filtered DWI outputs when its inputs, model,
and settings match. Older reports without cache metadata are regenerated
the next time the step runs. To bypass the infQC cache or refresh an already
published preprocessing result, use `--rerun-from-step infqc`.

For a new cohort, start with score-only QC and compare against a manually
rated subset to calibrate the threshold. If calibration is insufficient,
fine-tune or retrain separately from preprocessing. Use per-volume labels
with participant-level splits, and reserve a held-out test set covering the
protocols, sites, and age groups where the model will be used. Use the same
input preprocessing for training and inference. Export the candidate as a
TensorFlow SavedModel with a `serving_default` signature accepting a float32
tensor shaped `[None, 128, 128, 70, 1]` and returning one artifact probability
per volume. Point `model_path` to the versioned export after validation.

## NiFreeze and SHORELine

```yaml
dmri:
  preprocessing:
    motion_correction:
      method: shoreline        # or nifreeze
      reference_selection:
        b0_threshold: 50
      shoreline:
        iterations: 2
        radial_order: 6
        transform: affine      # rigid for motion only
      nifreeze:
        models: [dti]          # chain, e.g. [avgdwi, gp]
```

Requirements: `pip install 'qmri-neuropipe[nifreeze]'` (NiFreeze 0.2,
Python >= 3.12) and `antsRegistration` on `PATH`. The container image
(Python 3.13) includes both.

NiFreeze estimates only the diffusion-weighted volumes and treats b <= 50 as
b=0. The step therefore runs in three parts and keeps the acquired series:

1. The native b0 selector picks the b=0 reference (`b0_reference/`).
2. Each b=0 volume is rigidly realigned to it (NiFreeze `b0-to-b0` preset);
   their median is the b=0 map the models use.
3. The diffusion-weighted volumes run through the model chain: an optional
   DWI-to-b0 rigid stage (`b0_init`), then the models. With
   `transform: affine` the model stages use NiFreeze's affine preset, which
   also absorbs linear eddy-current distortion.

Every volume is resampled once, and the volumes are written back in
acquisition order. B-vectors are rotated by the rotation of each inverse
volume affine (polar decomposition), expressed in the FSL b-vector frame,
which flips the first voxel axis when the image determinant is positive.
Outputs beside the series: `*_motion.tsv` (translations in mm, XYZ rotations
in radians and framewise displacement per volume), `*_motion-affines.npy`
(4x4 RAS affines, reference to acquired), and the mean/max framewise and mean
absolute displacement in the JSON sidecar.

Susceptibility distortion is not corrected by these methods; as with `ants`,
TOPUP/DRBUDDI outputs are applied only through Eddy or TORTOISE.

## SHARD

```yaml
dmri:
  preprocessing:
    motion_correction:
      method: shard
      shard:
        mb: auto               # from MultibandAccelerationFactor/SliceTiming
        slice_order: 2,1
```

Requires the `shard-recon` module (MRtrix 3.0.5, Eigen 3.4) with `bin/` on
`PATH`. `dwimotioncorrect` estimates rigid motion per slice or multiband
excitation, weights outlier slices, and writes a multi-shell SH
reconstruction (`*_shard-sh.mif`). `mssh2amp` samples it on the acquired
gradient table, so the acquired b-vectors stay valid. Motion traces and slice
weights are kept (`*_shard-motion.txt`, `*_shard-sliceweights.txt`).
Slices must lie along the third image axis (`SliceEncodingDirection: k`).
The corrected signal is the SH reconstruction, so its angular detail is
limited by the per-shell `lmax`.

