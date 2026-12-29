# Usage

`qmri-neuropipe` is run from the command line with the `qneuro` command.

```{note}
The older `qmri-neuropipe` and `qmri-tools` commands still work with the same
options and will be retired in a future release. At a terminal they print a
one-line note naming the matching `qneuro` command:

| Older command | Use instead |
| --- | --- |
| `qmri-neuropipe --config …` or `qmri-neuropipe run …` | `qneuro run …` |
| `qmri-neuropipe inspect` | `qneuro inspect` |
| `qmri-neuropipe import` | `qneuro convert dicom-to-bids` |
| `qmri-neuropipe container` | `qneuro container` |
| `qmri-tools fit-<model>` | `qneuro fit <model>` |
| `qmri-tools <command>` (all others) | `qneuro <command>` |

Set `QNEURO_NO_DEPRECATION_NOTE=1` to hide the note. It is never printed when
output goes to a file or pipe, or inside a container started by `qneuro container`.
```

## Basic Usage

The minimal command requires the BIDS input directory and an output directory:

```bash
qneuro run --bids-dir /path/to/bids --output-dir /path/to/derivatives
```

By default, this runs the **Diffusion MRI (`dmri`)** pipeline on all subjects.

## Select Pipeline

To run the Anatomical pipeline explicitly:

```bash
qneuro run --bids-dir /path/to/bids --output-dir /path/to/derivatives --pipeline anat
```

### Available Pipelines
*   `dmri` (default): Diffusion MRI processing (includes optional anatomical preprocessing).
*   `anat`: Anatomical MRI processing (T1w/T2w preprocessing).

## Data Import

`qmri-neuropipe` provides tools to convert raw DICOM data into BIDS-compliant NIfTI structures using `dcm2niix` or `dcm2bids`.

### Configuration

Add an `import` block to your configuration to enable automated conversion:

```yaml
import:
  method: "dcm2bids"  # Options: "dcm2bids", "dcm2niix"
  
  dcm2bids:
    config_file: "/path/to/dcm2bids_config.json"
    clobber: false
    
  dcm2niix:
    filename: "%p_%s_%t"
    compress: true
    bids: true
```

### Manual Usage

You can also run conversion directly via the library interfaces if needed for custom scripts.

### Import Override Matching

Import override rules for `import.gradient_overrides` and `import.metadata_overrides` can
match on more than BIDS entities. The `match` block now supports:

- `bids_name`
- `entities`
- `json_fields`
- `modality`: e.g. `dwi`, `anat`, `T1w`, `T2w`
- `resolution`: scalar isotropic voxel size or a 3-value list in mm
- `resolution_tolerance`: optional tolerance in mm, default `0.05`

Example:

```yaml
import:
  metadata_overrides:
    enabled: true
    rules:
      - match:
          modality: T1w
          resolution: [1.0, 1.0, 1.0]
          resolution_tolerance: 0.1
          entities:
            acq: MPRAGE
        metadata:
          SomeField: SomeValue
```

For metadata overrides, you can also request an import-time anatomical resample by
adding `resample_resolution` to the rule. This rewrites the imported NIfTI in place
at the requested voxel size and records the action in the JSON sidecar. The aliases
`resolution` and `voxel_size` are also accepted at the rule top level.

```yaml
import:
  metadata_overrides:
    enabled: true
    rules:
      - match:
          modality: T1w
        resample_resolution: [0.8, 0.8, 0.8]
```

## Select Subjects

Process specific subjects or sessions:

```bash
# Process only sub-01
qneuro run ... --participant-label 01

# Process sub-01 and sub-02
qneuro run ... --participant-label 01 02

# Process specific session
qneuro run ... --participant-label 01 --session-label 01
```

## Configuration

You can provide a configuration file (YAML or JSON) to control pipeline parameters. CLI arguments override config file settings.

```bash
qneuro run --config config.yaml
```

### Example `config.yaml`

```yaml
bids_dir: /path/to/bids
output_dir: /path/to/derivatives
n_cpus: 8

dmri:
  preprocessing:
    denoising:
      enabled: true
      method: "mrtrix"
    distcorr:
      method: "topup+drbuddi"
      fallback: true
      drbuddi:
        symmetric_pairwise: true
        pe_axis_constraint: 1.0
    outliers:
      enabled: true
      method: "manual"
      threshold: 0.05
    coregistration:
      enabled: true
      method: "ants"
  modeling:
    tensor:
      enabled: true
      metrics: ["fa", "md", "rd", "ad", "l1", "l2", "l3", "v1", "v2", "v3", "tensor_mrtrix"]

anat:
  input:
    # Optional selectors when multiple T1w/T2w acquisitions exist.
    # If specified, exactly one file must match.
    t1w_match:
      entities:
        acq: memprage
        run: "2"
    t2w_match:
      entities:
        acq: space
  preprocessing:
    denoising:
      enabled: true
    brain_masking:
      enabled: true
      method: "ants"
```

### Selecting Anatomical Inputs

If a subject has multiple `T1w` or `T2w` images in the BIDS `anat/` folder, you can
choose which one to use with `anat.input.t1w_match` and `anat.input.t2w_match`.

Example using BIDS entities:

```yaml
anat:
  input:
    t1w_match:
      entities:
        acq: memprage
        run: "2"
    t2w_match:
      entities:
        acq: space
```

Example using JSON sidecar fields:

```yaml
anat:
  input:
    t1w_match:
      json_fields:
        ProtocolName: MPRAGE_0p8mm
```

Matching is strict:
*   one match: the file is used
*   zero matches: the run fails
*   multiple matches: the run fails

## Command Line Arguments

| Argument | Description | Default |
| :--- | :--- | :--- |
| `--bids-dir` | Path to BIDS dataset directory (Required) | - |
| `--output-dir` | Path to output directory (Required) | - |
| `--work-dir` | Path to working directory | `output_dir/work` |
| `--config`, `-c` | Path to YAML/JSON config file | - |
| `--pipeline` | Pipeline to run (`dmri`, `anat`) | `dmri` |
| `--participant-label`, `-p` | Participant ID(s) to process | All |
| `--session-label`, `-s` | Session ID(s) to process | All |
| `--n-cpus` | Number of CPUs to use | 1 |
| `--memory-gb` | Memory limit in GB | 8.0 |
| `--use-gpu` / `--no-gpu` | Enable GPU acceleration | False |
| `--skip-existing` | Skip already processed subjects | True |
| `--dry-run` | Validate config without running | False |

For a full list, run:
```bash
qneuro --help
```

## Workflow Step Parameters (Quick Reference)

For full per-step defaults and options, see `docs/configuration_reference.md` and `docs/tool_reference.md`. Below is a compact map of the most commonly used keys.

## Logs, Reports, and Commands

The pipeline records command-line calls executed through the shared command runner.
Commands are:

- written to the log at DEBUG level
- stored per step in `log/<run_id>/sub-*_*_provenance.json` (see [Reproducibility and Provenance](reproducibility.md))
- included in the HTML/PDF report command appendix
- included in individual dMRI step sections when the step is reported by the execution engine

This lets users audit the exact tools and arguments used for each run.

### Diffusion (dMRI)

| Step | Key |
| --- | --- |
| Distortion correction | `dmri.preprocessing.distcorr` |
| Denoising | `dmri.preprocessing.denoising` |
| Gibbs unringing | `dmri.preprocessing.degibbs` |
| Eddy | `dmri.preprocessing.eddy` |
| Outliers | `dmri.preprocessing.outliers` |
| Bias correction | `dmri.preprocessing.bias_correction` |
| Coregistration | `dmri.preprocessing.coregistration` |
| Gradient nonlinearity | `dmri.preprocessing.grad_nonlin` |
| Brain masking | `dmri.preprocessing.brain_masking` |

Common methods:
- `distcorr`: `topup`, `synb0`, `drbuddi`, `topup+drbuddi`, `registration`, `none`
- `denoising`: `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian`
- `degibbs`: `mrtrix`, `dipy`
- `eddy`: `eddy`, `eddy-correct`, `two-pass`
- `outliers`: `manual`, `eddy_qc`, `threshold`
- `bias_correction`: `ants`, `mrtrix`
- `coregistration`: `ants`, `fsl`, `freesurfer`
- `grad_nonlin`: `native_ge`, `tortoise`
- `brain_masking`: `fsl`, `mrtrix`, `ants`, `freesurfer`, `synthstrip`, `hd-bet`
- `normalization.tool`: `ants`, `synthmorph`, `robust_iterative`

**Example**
```yaml
dmri:
  preprocessing:
    distcorr:
      method: topup
      fallback: true
    denoising:
      enabled: true
      method: mppca
    degibbs:
      enabled: true
      method: mrtrix
    eddy:
      enabled: true
      method: eddy
    outliers:
      enabled: true
      method: eddy_qc
    bias_correction:
      enabled: true
      method: ants
    coregistration:
      enabled: true
      method: ants
    grad_nonlin:
      enabled: false
    brain_masking:
      enabled: true
      method: mrtrix
```

### Resuming From a Specific Step

When `skip_existing: true`, completed outputs are reused. To regenerate a step and every later step while still using cached outputs before that point, set `rerun_from_step` in the relevant workflow section.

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

The aliases `force_from_step`, `start_at_step`, and `resume_from_step` are also accepted. Step names can use common aliases such as `denoise`, `gibbs`, `distcorr`, `eddy`, `coregistration`, `brain_masking`, `normalization`, `freesurfer`, `motion_correction`, `b1`, `modeling`, `atlas`, and `stats`.

### Anatomical (anat)

| Step | Key |
| --- | --- |
| Resample | `anat.preprocessing.resample` |
| Reorient | `anat.preprocessing.reorient` |
| Denoising | `anat.preprocessing.denoising` |
| Gibbs unringing | `anat.preprocessing.degibbs` |
| Bias correction | `anat.preprocessing.bias_correction` |
| Sharpen | `anat.preprocessing.sharpen` |
| Coregistration | `anat.preprocessing.coregistration` |
| Brain masking | `anat.preprocessing.brain_masking` |
| Recon-all | `anat.preprocessing.recon_all` |
| Normalization | `anat.preprocessing.normalization` |

Common methods:
- `denoising`: `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian`
- `degibbs`: `mrtrix`, `dipy`
- `bias_correction`: `ants`, `mrtrix`
- `sharpen`: `ants`
- `coregistration`: `ants`, `fsl`, `freesurfer`
- `brain_masking`: `fsl`, `mrtrix`, `ants`, `freesurfer`, `synthstrip`, `hd-bet`
- `recon_all.method`: `standard`, `clinical`
- `normalization`: `ants`

**Example**
```yaml
anat:
  preprocessing:
    resample:
      enabled: true
      resolution: 1.0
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
    sharpen:
      enabled: false
    coregistration:
      enabled: true
      method: fsl
      reference_image: t1w
    brain_masking:
      enabled: true
      method: ants
    recon_all:
      enabled: false
      subjects_dir: null   # default: <output_dir>/freesurfer
    normalization:
      enabled: false
```

### Relaxometry

| Step | Key |
| --- | --- |
| Denoising | `relaxometry.preprocessing.denoising` |
| Gibbs unringing | `relaxometry.preprocessing.degibbs` |
| Motion correction | `relaxometry.preprocessing.motion_correction` |
| B1 mapping | `relaxometry.preprocessing.b1` |
| Brain masking | `relaxometry.masking` |

Common methods:
- `reorient`: `fsl`
- `denoising`: `mrtrix`, `ants`, `mppca`, `patch2self`, `nlmeans`, `wavelets`, `gaussian`
- `degibbs`: `mrtrix`, `dipy`
- `motion_correction`: `ants`, `fsl`
- `b1`: `afi`, `external`, `hifi`
- `masking`: `fsl`, `mrtrix`, `ants`, `freesurfer`, `synthstrip`, `hd-bet`

**Example**
```yaml
relaxometry:
  preprocessing:
    denoising:
      enabled: true
      method: mrtrix
    degibbs:
      enabled: true
      method: mrtrix
    motion_correction:
      enabled: true
      method: ants
    b1:
      method: afi
      smoothing_fwhm: 0.0
  masking:
    enabled: true
    method: fsl
```

## Optional Extras

Install optional features via extras:

```bash
pip install -e .[all]
pip install -e .[amico]
pip install -e .[nifreeze]   # NiFreeze/SHORELine motion correction; Python >= 3.12
pip install -e .[pyafq]
pip install -e .[synb0]
pip install -e .[tracker]
pip install -e .[reporting]
```
