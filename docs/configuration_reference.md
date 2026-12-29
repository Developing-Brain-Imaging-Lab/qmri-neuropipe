# Configuration Reference

This page summarizes the pipeline steps, supported methods, and configuration keys available in YAML or JSON configuration files.

For the complete field-by-field reference—including types, defaults, accepted
values, compatibility aliases, and backend pass-through behavior—see
[Pipeline Option Reference](options_reference.md). This page remains the
task-oriented overview and set of representative configurations.

The examples use YAML. The same structure can be represented directly as JSON by replacing indentation with nested objects and using `true`/`false` booleans.

## General Pattern

Most processing steps follow this structure:

```yaml
<workflow>:
  preprocessing:
    <step_name>:
      enabled: true
      method: <method_name>
      options:
        key: value
```

Many steps also accept step-specific keys directly under the step block. When both direct keys and `options` or `parameters` are supported, nested values are flattened by the workflow builder before the step is created.

## Resume and Step-Level Reruns

When `skip_existing: true`, the pipeline normally reuses existing derivative files and skips completed steps. To rerun from a specific step while still allowing earlier steps to use cached outputs, set `rerun_from_step` at the relevant workflow scope. The selected step and every subsequent step in that workflow are forced to run even if their intermediate outputs already exist.

Accepted key aliases are `rerun_from_step`, `force_from_step`, `start_at_step`, and `resume_from_step`.

```yaml
dmri:
  preprocessing:
    rerun_from_step: eddy

dmri:
  modeling:
    rerun_from_step: dti

anat:
  preprocessing:
    rerun_from_step: brain_masking

relaxometry:
  preprocessing:
    rerun_from_step: motion_correction
```

Common step aliases include `merge`, `reorient`, `denoise`, `gibbs`/`degibbs`, `topup`/`distcorr`, `eddy`, `bias`, `coregistration`, `brain_masking`, `normalization`, `freesurfer`/`recon_all`, `supersynth`, `segmentation`, `motion_correction`, `b1`, `modeling`, `atlas`, `stats`, and `acqparams`.

## Command and Provenance Reporting

Every command executed through `qmri_neuropipe.core.run.run_cmd()` is recorded with:

- timestamp
- command label
- exact command string
- working directory, when provided
- explicit environment overrides, when provided
- return code

Command records are written to the normal log at DEBUG level, attached to per-step records in the run's `log/<run_id>/*_provenance.json` ([Reproducibility and Provenance](reproducibility.md)), and included in the HTML/PDF report command appendix. dMRI steps reported through the execution engine also show their step-specific commands in the step section.

## Anatomical Workflow

Root key: `anat`

```yaml
anat:
  preprocessing:
    rerun_from_step: null
    reorient:
      enabled: true
    denoising:
      enabled: true
      method: ants
    degibbs:
      enabled: true
      method: mrtrix
    bias_correction:
      enabled: true
      method: ants
    brain_masking:
      enabled: true
      method: synthstrip
    coregistration:
      enabled: true
      method: ants
    normalization:
      enabled: true
      method: ants
      template: /path/to/template.nii.gz
    recon_all:
      enabled: false
      method: standard
      longitudinal:
        enabled: false
        # timepoints: [baseline, followup]  # Optional; defaults to all BIDS sessions
        # base_id: sub-{subject}_base      # Optional; defaults per subject
  super_synth:
    enabled: false
  fsl_volumes:
    enabled: false
    fast: true     # CSF/GM/WM/TIV from FAST partial-volume maps
    first: true    # subcortical volumes from run_first_all
```

| Step | Key | Methods | Notes |
| --- | --- | --- | --- |
| Resample | `anat.preprocessing.resample` | FreeSurfer `mri_convert` | Configure with `enabled: true` and `resolution` |
| Reorient | `anat.preprocessing.reorient` | FSL `fslreorient2std` | No `method` switch currently |
| Denoising | `anat.preprocessing.denoising` | `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian` | Anatomical default is commonly `ants` |
| Gibbs unringing | `anat.preprocessing.degibbs` or `anat.preprocessing.gibbs` | `mrtrix`, `dipy` | `degibbs` takes precedence over `gibbs` |
| Bias correction | `anat.preprocessing.bias_correction` | `ants`, `mrtrix` | `mrtrix` is primarily DWI-oriented and requires gradients for DWI inputs |
| Sharpening | `anat.preprocessing.sharpen` | `ants` | Optional ANTs sharpening |
| T1w/T2w coregistration | `anat.preprocessing.coregistration` | `ants`, `fsl`, `freesurfer` | Can use SuperSynth references |
| Brain masking | `anat.preprocessing.brain_masking` | `synthstrip` (default), `fsl`, `mrtrix`, `freesurfer`, `hd-bet`, `ants` | `use_gpu` is available for GPU-capable tools; `ants_modality` picks the ANTsPyNet model |
| FreeSurfer reconstruction | `anat.preprocessing.recon_all` | `standard`, `clinical` | Defaults to `<output_dir>/freesurfer`; `longitudinal.enabled` adds cross-sectional, unbiased base, and longitudinal runs |
| Normalization | `anat.preprocessing.normalization` | `ants`, `fsl` | `ants` is the primary nonlinear mode; `fsl` is affine-oriented |
| Segmentation/statistics | `anat.segmentation` | atlas-driven extraction | Configure `atlas_file`, `atlas_labels`, `metrics`, `atlas_threshold` |
| SuperSynth | `anat.super_synth` | FreeSurfer `mri_super_synth` | Produces segmentation and synthetic T1w/T2w/FLAIR when available |
| FSL volumes | `anat.fsl_volumes` | FSL `fast`, `run_first_all` | FAST on the skull-stripped T1w, FIRST on the whole-head T1w; writes `desc-fast` / `desc-first` stats TSVs and tracker `Volume_Statistics` rows (FIRST normalized by FAST TIV) |

### Anatomical Coregistration Options

```yaml
anat:
  preprocessing:
    coregistration:
      enabled: true
      method: ants
      reference_image: T1w          # auto | T1w | T2w (the fixed scan)
      moving_image: supersynth      # native | supersynth
      fixed_image: supersynth       # native | supersynth
      supersynth_mode: invivo
      supersynth_device: cpu
      supersynth_registration: multivariate
      transform_type: Rigid
      interpolation: linear
```

| Key | Values | Notes |
| --- | --- | --- |
| `method` | `ants`, `fsl`, `freesurfer`, `synthmorph` | Transform estimation backend |
| `reference_image` | `auto`, `T1w`, `T2w` | Fixed scan; the other contrast is moved onto it |
| `moving_image` | `native`, `supersynth` | Moving side used to estimate the transform |
| `fixed_image` | `native`, `supersynth` | Fixed side used to estimate the transform |
| `supersynth_registration` | `single`, `multivariate` | Multivariate (ANTs) adds the synthetic T2w pair; needs `supersynth` on both sides |
| `transform_type` | `Rigid`, `Affine`, `SyN`, `SyNOnly` | Used by ANTs paths |
| `cost` | FSL cost names such as `normmi`, `mutualinfo`, `corratio` | Used by FSL paths |
| `dof` | integer | Used by FSL paths |

Coregistration is set by three independent keys (dMRI and anatomical):

- `reference_image` picks the anatomical scan to align to: `auto` (T1w if
  present, else T2w), `T1w` or `T2w`.
- `moving_image` and `fixed_image` pick, for each side, the image used to
  estimate the transform: the acquired image or its SuperSynth synthetic T1w.

For dMRI, `moving_image` is `auto` (mean DWI), `mean_dwi`, `mean_b0` or
`supersynth` (synthetic T1w from the mean b0):

| moving_image | fixed_image | Estimated between |
| --- | --- | --- |
| `auto` | `native` | mean DWI and the anatomical scan (default) |
| `mean_b0` | `native` | mean b0 and the anatomical scan (e.g. a T2w) |
| `mean_b0` | `supersynth` | mean b0 and the synthetic T1w of the anatomical scan |
| `supersynth` | `native` | synthetic T1w of the mean b0 and the anatomical scan |
| `supersynth` | `supersynth` | the two synthetic T1w images |

The transform is always applied to the original image (the 4D DWI, or the
moving anatomical scan). `supersynth_registration: multivariate` adds the
synthetic T2w pair with ANTs and needs `supersynth` on both sides; other
backends fall back to the synthetic T1w pair. Mixed pairs differ in contrast,
so use a multimodal cost (ANTs mutual information, FSL `normmi`). FreeSurfer
uses `mri_coreg` when the transform is estimated from SuperSynth images.

Deprecated: `reference_image: supersynth` (also `synthT1w`, `synthetic_t1w`)
still works and means `supersynth` on both sides, with the scan taken from
`supersynth_input`; `supersynth_multivariate` also sets
`supersynth_registration: multivariate`. A warning names the replacement.

### SuperSynth Options

```yaml
anat:
  super_synth:
    enabled: true
    mode: invivo
    sharpen_synths: false
    device: cpu
    compute_volumes: true
```

| Key | Values | Notes |
| --- | --- | --- |
| `mode` | `invivo`, `exvivo`, `cerebrum`, `left-hemi`, `right-hemi` | Passed to `mri_super_synth` |
| `device` | `cpu`, `cuda`, null | Omit or null to use FreeSurfer default |
| `sharpen_synths` | bool | Sharpen synthetic contrasts |
| `compute_volumes` | bool | Compute per-label volumes from SuperSynth segmentation |

## Diffusion Preprocessing

Root key: `dmri.preprocessing`

```yaml
dmri:
  preprocessing:
    rerun_from_step: null
    reorient:
      enabled: true
    distcorr:
      method: synb0
      fallback: false
      synb0:
        device: cpu
        t1w_source: dwi_supersynth
    grad_check:
      enabled: true
    denoising:
      enabled: true
      method: mrtrix
    degibbs:
      enabled: true
      method: mrtrix
    motion_correction:
      method: eddy
    eddy:
      method: eddy
    bias_correction:
      enabled: true
      method: mrtrix
    coregistration:
      enabled: true
      method: fsl
    brain_masking:
      enabled: true
      method: synthstrip
```

| Step | Key | Methods | Notes |
| --- | --- | --- | --- |
| Merge | `dmri.preprocessing.merging` | internal merge | Used when multiple DWI series need shared downstream correction |
| Reorient | `dmri.preprocessing.reorient` | MRtrix `mrconvert` | Standardizes stride/orientation and gradient sidecars |
| Resample | `dmri.preprocessing.resample` | FreeSurfer `mri_convert` | Configure `resolution` |
| Distortion correction | `dmri.preprocessing.distcorr.method` | `none`, `topup`, `synb0`, `drbuddi`, `topup+drbuddi`, `registration` | `topup+drbuddi` runs native TOPUP then native DRBUDDI refinement |
| Gradient nonlinearity | `dmri.preprocessing.grad_nonlin` | `tortoise`, `native_ge`, `native`, `latest_native` | Aliases normalize to TORTOISE or native GE paths |
| Gradient check | `dmri.preprocessing.grad_check` | MRtrix `dwigradcheck` | Exports corrected FSL gradient tables |
| Denoising | `dmri.preprocessing.denoising` | `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian` | MP-PCA uses `patch_radius`, `block_radius`, `pca_method` |
| Gibbs unringing | `dmri.preprocessing.degibbs` | `mrtrix`, `dipy` | Removes Gibbs ringing |
| Motion and eddy-current correction | `dmri.preprocessing.motion_correction.method` | `none`, `eddy`, `ants`, `ants_native`, `nifreeze`, `shoreline`, `shard` | `eddy` delegates to `dmri.preprocessing.eddy.method`; `ants_native`, `nifreeze`, `shoreline` and `shard` correct motion and eddy currents without FSL; `nifreeze`/`shoreline` need the `nifreeze` extra (Python >= 3.12); `shard` needs MRtrix3 shard-recon |
| Eddy backend | `dmri.preprocessing.eddy.method` | `eddy`, `eddy-correct`, `two-pass`, `nifreeze`, `shoreline`, `shard` | `eddy` also enables EddyQuad QC; `nifreeze`, `shoreline` and `shard` run the model-based correction, the same as setting them in `motion_correction.method`; `two-pass` runs FSL Eddy, then `eddy.second_pass` (`eddy-correct` default, or `nifreeze`, `shoreline`, `shard`) |
| TOPUP application | `dmri.preprocessing.distcorr.method: topup` or `synb0` | FSL `applytopup` | FSL Eddy applies the field itself; after `ants`, `ants_native`, `nifreeze`, `shoreline` or `shard` it is applied to the motion-corrected series |
| Native DRBUDDI refinement | `dmri.preprocessing.distcorr.drbuddi` | ANTs registration | Requires eddy-corrected data for current workflow |
| Outlier removal | `dmri.preprocessing.outliers.method` | `manual`, `threshold`, `eddy_qc`, `deep_learning` | `deep_learning` is a placeholder/experimental method path |
| Bias correction | `dmri.preprocessing.bias_correction` | `ants`, `mrtrix` | `mrtrix` uses `dwibiascorrect` |
| Coregistration | `dmri.preprocessing.coregistration` | `ants`, `fsl`, `freesurfer` | Can target acquired or SuperSynth anatomical references |
| Brain masking | `dmri.preprocessing.brain_masking` | `fsl`, `mrtrix`, `freesurfer`, `synthstrip`, `hd-bet`, `ants` | `mask_input` can use `b0` or `average` |
| Final GNL tensor alignment | `dmri.preprocessing.grad_nonlin.enabled` | internal | Aligns GNL tensor to final DWI space when GNL correction is enabled |

### Synb0 Options

```yaml
dmri:
  preprocessing:
    distcorr:
      method: synb0
      synb0:
        device: cpu
        gpu_ids: 0
        t1w_source: dwi_supersynth
        supersynth_input: dwi
        supersynth_mode: invivo
        supersynth_device: cpu
        supersynth_sharpen_synths: false
```

| Key | Values | Notes |
| --- | --- | --- |
| `device` | `cpu`, `gpu` | Controls TensorFlow execution for DIPY Synb0. `cpu` hides GPUs with `CUDA_VISIBLE_DEVICES=-1` |
| `gpu_ids` | int, list, string | Exposed to TensorFlow when `device: gpu` |
| `t1w_source` | `raw`, `supersynth`, `prefer_supersynth`, `dwi_supersynth`, `supersynth_dwi`, `diffusion_supersynth`, `b0_supersynth` | Selects acquired or synthetic T1w source |
| `supersynth_input` | `auto`, `T1w`, `T2w`, `dwi`, `b0`, `diffusion`, `mean_b0` | `dwi`/aliases synthesize T1w from a 3D mean b0 extracted from the DWI |
| `supersynth_mode` | SuperSynth modes | Passed to `mri_super_synth` |
| `supersynth_device` | `cpu`, `cuda`, null | Device for SuperSynth, separate from Synb0 TensorFlow device |
| `supersynth_sharpen_synths` | bool | Sharpen SuperSynth outputs |

### Coregistration Options

```yaml
dmri:
  preprocessing:
    coregistration:
      enabled: true
      method: ants
      reference_image: auto        # auto | T1w | T2w
      moving_image: supersynth     # auto | mean_dwi | mean_b0 | supersynth
      fixed_image: supersynth      # native | supersynth
      transform_type: Rigid
      interpolation: linear
      apply_method: native
      output_resolution: anatomical
```

| Key | Values | Notes |
| --- | --- | --- |
| `method` | `ants`, `fsl`, `freesurfer`, `synthmorph` | Registration backend |
| `reference_image` | `auto`, `T1w`, `T2w` | Anatomical scan to align to |
| `moving_image` | `auto`, `mean_dwi`, `mean_b0`, `supersynth` | DWI-derived image used to estimate the transform |
| `fixed_image` | `native`, `supersynth` | Anatomical image used to estimate the transform |
| `apply_method` | `native`, `mrtrix` | `mrtrix` applies transforms with gradient handling when supported |
| `output_resolution` | `anatomical`, `dwi`, `native` | Output grid |
| `transform_type` | `Rigid`, `Affine`, `SyN`, `SyNOnly` | ANTs transform |
| `interpolation` | `linear`, `nearestNeighbor`, `bSpline`, `genericLabel` | ANTs interpolation |
| `cost` | FSL cost names | FSL registration cost |
| `dof` | integer | FSL degrees of freedom |

## Diffusion Modeling

Root key: `dmri.modeling`

```yaml
dmri:
  modeling:
    rerun_from_step: null
    dti:
      enabled: true
      method: dipy
      fit_method: WLLS
      metrics: [fa, md, ad, rd]
    dki:
      enabled: false
      method: dipy
    csd:
      enabled: false
      method: msmt_csd
    noddi:
      enabled: false
      method: dmipy
    dmipy:
      models:
        - name: verdict
          solver: jax
          device: gpu
          gpu_device: 0
          solver_options:
            batch_size: 4000
        - name: mte_sandi
    tractography:
      mrtrix:
        enabled: false
        algorithm: iFOD2
        select: 10000000
        act:
          enabled: false
          algorithm: fsl
          validate: true
          seed_gmwmi: true
        filtering:
          method: none
      tractseg:
        enabled: false
      pyafq:
        enabled: false
      tract_specific:
        enabled: false
        bundles: []
        metrics: []
```

| Model | Key | Methods | Common options |
| --- | --- | --- | --- |
| DTI | `dmri.modeling.dti` or `dmri.modeling.tensor` | `dipy`, `fsl`, `mrtrix` | `fit_method`, `metrics` |
| DKI | `dmri.modeling.dki` | `dipy` | `fit_method`, `metrics` |
| CSD/FOD | `dmri.modeling.csd` | `msmt_csd`, `csd` | `lmax`, response options |
| NODDI | `dmri.modeling.noddi` | `dmipy`, `amico` | Model-specific parameters |
| SANDI | `dmri.modeling.sandi` | `dmipy`, `amico` | Model-specific parameters |
| Microglia | `dmri.modeling.microglia` | `dmipy` | Model-specific parameters |
| dmipy 2.x registry models | `dmri.modeling.dmipy.models` | `dmipy-fit` | One or more allow-listed models |
| NEXI | `dmri.modeling.nexi` | `nexi` | Model-specific parameters |
| MAPMRI | `dmri.modeling.mapmri` | `dipy` | MAPMRI model options |
| Free-water DTI | `dmri.modeling.fwe_dti` or `dmri.modeling.fwdti` | `dipy` | `fit_method` |
| MRtrix tractography | `dmri.modeling.tractography.mrtrix` | `iFOD2`, `SD_STREAM`, `Tensor_Det`, `Tensor_Prob` | `select`, `cutoff`, `minlength`, `maxlength`, `act`, `filtering` |
| TractSeg | `dmri.modeling.tractography.tractseg` | `tractseg` | `options` passed to TractSeg wrapper |
| pyAFQ | `dmri.modeling.tractography.pyafq` | `pyafq` | `options`: `profile` (`default` or `baby`), `tractography_method` (`probabilistic`/`deterministic`), `segmentation_params`, `cleaning_params`, `t1_file`, `exports`, `overwrite`; other keys go to pyAFQ unchanged |
| Tract-specific analysis | `dmri.modeling.tractography.tract_specific` | MRtrix | `bundles`, `metrics`, `track_density`, `connectome` |

pyAFQ 3 needs a T1w aligned to the DWI. The step uses the coregistered T1w
(`preprocessed_anat_coreg`) when there is one, else the preprocessed or raw T1w;
set `options.t1_file` to choose another. `n_cpus` sets pyAFQ's numba threads.

```yaml
dmri:
  modeling:
    tractography:
      pyafq:
        enabled: true
        options:
          profile: baby            # BabyAFQ bundles + pediatric template
          tractography_method: probabilistic
          exports: [bundles, profiles]
```

### dmipy 2.x registry models

`dmri.modeling.dmipy.models` accepts either a list of model entries or a
mapping keyed by registry model name:

```yaml
dmri:
  modeling:
    dmipy:
      models:
        ball:
          solver: brute2fine
        sandi:
          solver: jax
          device: gpu
          gradient_nonlinearity: true
          factory_kwargs: {}
          solver_options:
            batch_size: 4000
        nexi:
          enabled: false
```

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `name` | string | required in list form | Allow-listed name reported by `qneuro dmipy-models` |
| `enabled` | bool | true | Disable an entry without deleting it |
| `solver` | string | `brute2fine` | `brute2fine`, `mix`, or `jax`, subject to model capability validation |
| `device` | string | `auto` | `auto`, `cpu`, or `gpu`; GPU requires JAX |
| `gpu_device` | integer | null | Select one GPU from the devices visible to the job |
| `nthreads` | integer | pipeline CPU count | CPU threads for native fitting or JAX setup |
| `factory_kwargs` | mapping | `{}` | Keyword arguments passed to the registered model factory |
| `solver_options` | mapping | `{}` | dmipy solver controls such as `batch_size`, `maxiter`, and grid sizes |
| `gradient_nonlinearity` | bool | true | Use a GNL tensor from pipeline context when one is available |
| `jax_cache_dir` | path | null | Persistent JAX compilation cache |
| `jax_log_compiles` | bool | false | Print JAX compilation diagnostics |
| `heartbeat_interval` | seconds | 30 | Liveness message interval during JAX fitting |
| `delta_file` / `Delta_file` | path | DWI metadata | Separate small-delta and big-Delta timing files |
| `TE_file` | path | null | Echo-time file for models that require it |

The same model cannot be enabled twice, or in both this registry list and its
legacy `noddi`, `sandi`, or `microglia` block. Unsupported model/solver/GNL
combinations fail during capability validation rather than silently falling
back to another objective. Completed registry fits are skipped only when their
atomic `dmipy-completion.json` manifest matches the current inputs, dmipy-fit
version, solver options, and factory options and every declared derivative
remains valid.

### MRtrix tractography options

| Key | Type | Default | Notes |
| --- | --- | --- | --- |
| `mrtrix.enabled` | bool | false | Generate a whole-brain tractogram |
| `mrtrix.algorithm` | str | `iFOD2` | FOD or tensor tracking algorithm |
| `mrtrix.select` | int | 10000000 | Requested output streamline count |
| `mrtrix.cutoff` | float | MRtrix default | FOD amplitude cutoff |
| `mrtrix.minlength` / `maxlength` | float | MRtrix default | Streamline length constraints in mm |
| `mrtrix.act.enabled` | bool | false | Enable anatomically constrained tractography |
| `mrtrix.act.five_tt` | path | auto | Existing 5TT image; otherwise generate from T1w |
| `mrtrix.act.algorithm` | str | `fsl` | `5ttgen` backend |
| `mrtrix.act.validate` | bool | true | Run `5ttcheck` |
| `mrtrix.act.seed_gmwmi` | bool | true | Seed from the GMWMI image |
| `mrtrix.act.backtrack` | bool | true | Enable ACT backtracking |
| `mrtrix.act.crop_at_gmwmi` | bool | true | Crop endpoints at the GMWMI |
| `mrtrix.filtering.method` | str | `none` | `none`, `sift`, or `sift2` |
| `tract_specific.bundles` | list | [] | TractSeg names or ROI definitions |
| `tract_specific.metrics` | list | [] | `MODEL.METRIC` names or image mappings |
| `tract_specific.streamline_statistic` | str | `mean` | Statistic produced per streamline by `tcksample` |
| `tract_specific.profiles.enabled` | bool | false | Generate fixed-node along-tract profiles |
| `tract_specific.profiles.nodes` | int | 100 | Number of points per resampled streamline |
| `tract_specific.track_density.enabled` | bool | false | Create a TDI per extracted bundle |
| `tract_specific.connectome.enabled` | bool | false | Create a parcellation-based connectome |
| `tract_specific.connectome.nodes` | path | none | Required DWI-space integer node image |

The old flat `tractography.enabled`, `algorithm`, and `n_streamlines` keys are
translated for compatibility, but new configurations should use `mrtrix`.

### Modeling Fit Method Notes

| Model | Method | Fit options |
| --- | --- | --- |
| DTI DIPY | `dipy` | `WLLS`, `OLS`, `NLLS`, `RESTORE` |
| DTI FSL | `fsl` | FSL `dtifit` options |
| DTI MRtrix | `mrtrix` | MRtrix tensor fitting and `tensor2metric` outputs |
| DKI DIPY | `dipy` | `WLLS`, `OLS`, `IRLS`/weighted options depending on DIPY support |
| Free-water DTI DIPY | `dipy` | Usually `NLLS` or `WLS` |

## Relaxometry Workflow

Root key: `relaxometry`

```yaml
relaxometry:
  preprocessing:
    rerun_from_step: null
    reorient:
      enabled: true
    denoising:
      enabled: true
      method: mrtrix
    degibbs:
      enabled: true
      method: dipy
    motion_correction:
      enabled: true
      method: ants
    b1:
      enabled: false
      method: afi
  masking:
    enabled: true
    method: fsl
```

| Step | Key | Methods | Notes |
| --- | --- | --- | --- |
| Reorient | `relaxometry.preprocessing.reorient` | FSL `fslreorient2std` | No method switch currently |
| Denoising | `relaxometry.preprocessing.denoising` | `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian` | Same denoising step as anatomical/dMRI |
| Gibbs unringing | `relaxometry.preprocessing.degibbs` | `mrtrix`, `dipy` | Same Gibbs step |
| Motion correction | `relaxometry.preprocessing.motion_correction` | `ants`, `fsl` | Series registration |
| B1 mapping | `relaxometry.preprocessing.b1` | `afi`, `external`, `hifi` | `registration.method` can be `ants` or `fsl` |
| Brain masking | `relaxometry.masking` or `relaxometry.preprocessing.brain_masking` | `fsl`, `mrtrix`, `freesurfer`, `synthstrip`, `hd-bet`, `ants` | Uses common brain masking step |

## Import Workflow

Root key: `import`

```yaml
import:
  enabled: true
  method: dcm2bids
```

| Key | Methods | Notes |
| --- | --- | --- |
| `import.method` | `dcm2bids`, `dcm2niix` | DICOM import backend |

## fMRI Workflow

The fMRI workflow currently wraps external BIDS-app style tools.

| Step | Key | Methods / Tools |
| --- | --- | --- |
| fMRIPrep | fMRI workflow config | `fmriprep` |
| HCP-style workflow | fMRI workflow config | HCP wrapper where configured |

## Common Method Reference

### Denoising

```yaml
denoising:
  enabled: true
  method: mppca
  patch_radius: 2
  block_radius: 5
  pca_method: eig
  model: ridge
```

| Method | Backend | Key options |
| --- | --- | --- |
| `mrtrix` | MRtrix `dwidenoise` | `mask_dilation`, `noise_map` outputs |
| `ants` | ANTs `DenoiseImage` | ANTs defaults |
| `mppca` | DIPY MP-PCA | `patch_radius`, `block_radius`, `pca_method` |
| `patch2self` | DIPY Patch2Self | `model` |
| `nlmeans` | DIPY NLMeans | DIPY denoise options |
| `wavelets` | PyWavelets | `threshold_method` |
| `gaussian` | SciPy Gaussian filter | smoothing sigma options where exposed |

### Brain Masking

```yaml
brain_masking:
  enabled: true
  method: synthstrip
  mask_input: b0
  apply_mask: true
  use_gpu: false
```

| Method | Backend |
| --- | --- |
| `fsl` | FSL BET |
| `mrtrix` | MRtrix `dwi2mask` |
| `ants` | ANTsPyNet `brain_extraction` (needs the `antspynet` extra). `ants_modality` sets the model: default `t2` for diffusion b0 input, `t1` otherwise. |
| `freesurfer` | FreeSurfer tools |
| `synthstrip` | FreeSurfer SynthStrip |
| `hd-bet` | HD-BET |

### Registration and Normalization

| Step | Methods | Notes |
| --- | --- | --- |
| Coregistration | `ants`, `fsl`, `freesurfer` | Linear/cross-modal alignment |
| Nonlinear normalization | `ants`, `fsl` | ANTs is the primary nonlinear option |
| dMRI normalization | `ants`, `synthmorph`, `robust_iterative` | Used by dMRI normalization workflow where enabled |
