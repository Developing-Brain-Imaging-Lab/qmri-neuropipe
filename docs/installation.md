# Installation

`qmri-neuropipe` is a Python-based processing pipeline. It requires **Python 3.10+** (3.13 recommended; the `nifreeze` extra needs 3.12+ and `mriqc` needs 3.13) and several external neuroimaging tools.

## Prerequisites

The following tools must be installed and accessible in your system path:
*   [FSL](https://fsl.fmrib.ox.ac.uk/fsl/fslwiki) (e.g., `flirt`, `topup`, `eddy`)
*   [MRtrix3](https://www.mrtrix.org/) (e.g., `dwidenoise`, `mrdegibbs`)
*   [ANTs](http://stnava.github.io/ANTs/) (e.g., `N4BiasFieldCorrection`, `antsRegistration`)

## Setting up the Environment

It is highly recommended to use a virtual environment to manage dependencies and avoid conflicts. You can use either **Conda** or Python's built-in **venv**.

### Option 1: Using Conda (Recommended)

1.  **Install Miniforge or Anaconda**: [Download Miniforge](https://github.com/conda-forge/miniforge) (lighter) or [Anaconda](https://www.anaconda.com/products/distribution).
2.  **Create a new environment**:
    ```bash
    conda create -n qmri python=3.13
    ```
3.  **Activate the environment**:
    ```bash
    conda activate qmri
    ```
4.  **Install the pipeline**:
    ```bash
    # Ensure you are in the repository root
    pip install -e .
    ```

### Option 2: Using venv

1.  **Create a virtual environment**:
    ```bash
    python -m venv venv
    ```
2.  **Activate the environment**:
    *   **Linux/macOS**:
        ```bash
        source venv/bin/activate
        ```
    *   **Windows**:
        ```bash
        venv\Scripts\activate
        ```
3.  **Install the pipeline**:
    ```bash
    pip install -e .
    ```

## Installation Options

*   **Editable Install (Development)**:
    Use `pip install -e .` to install the package in editable mode. Changes to the source code will be immediately reflected without re-installing.
*   **Standard Install**:
    Use `pip install .` for a static installation.
*   **Tested versions**:
    Add `-c constraints.txt` (from the repository root) to install the exact
    dependency versions the test suite last passed with, for example
    `pip install -e ".[viewer]" -c constraints.txt`. On Python 3.10, pins
    that need a newer Python are skipped and the ranges in `pyproject.toml` apply.

## Optional Extras

Optional features are provided via extras. Install the ones you need:

```bash
# Everything
pip install -e .[all]

# Feature-specific
pip install -e .[amico]
pip install -e .[antspynet]
pip install -e .[tractseg]
pip install -e .[hdbet]
pip install -e .[nifreeze]   # NiFreeze/SHORELine motion correction; Python >= 3.12
pip install -e .[pyafq]
pip install -e .[tracker]
pip install -e .[reporting]
```

The Apptainer image installs the ANTs command-line tools, ANTsPy, ANTsPyNet,
TractSeg, MRtrix3, and HD-BET. In the image, the ANTsPyNet brain-extraction
networks, all TractSeg weights and the Synb0 weights are downloaded at build
time, so compute nodes need no network access. A native (pip) install
downloads them the first time a model is used.

## Building the Container

Build from the repository root:

```bash
apptainer build qmri-neuropipe.sif Apptainer.def
```

Every external download (micromamba, the FSL installer, FreeSurfer, the
SuperSynth model, Convert3D) is checked with SHA-256. The image records what
went into it under `/opt/qmri-neuropipe/build-manifest/`:

| File | Content |
| --- | --- |
| `downloads.tsv` | Each download's URL, SHA-256, and whether it was checked against a pin |
| `build-info.txt` | Base image, build date, requested versions, Python extras |
| `conda-explicit.txt`, `conda-list.txt` | Exact conda packages (MRtrix3, ANTs, AFNI, dcm2niix, ...) |
| `pip-freeze.txt`, `freesurfer-pip-freeze.txt` | Exact Python packages |
| `fsl-version.txt`, `freesurfer-build-stamp.txt` | FSL and FreeSurfer versions |
| `model-weights.sha256` | SHA-256 of every baked-in model weight file |

Read them from a built image with, for example:

```bash
apptainer exec qmri-neuropipe.sif cat /opt/qmri-neuropipe/build-manifest/downloads.tsv
```

**Pinning a build.** By default downloads are recorded but not enforced
(`unpinned`), and `micromamba` and FSL resolve to their latest releases. To
make later builds reproduce an image, copy its recorded values into build
arguments:

```bash
apptainer build \
  --build-arg MICROMAMBA_VERSION=2.0.5 \
  --build-arg FSL_VERSION=6.0.7.18 \
  --build-arg FREESURFER_SHA256=<sha256 from downloads.tsv> \
  qmri-neuropipe.sif Apptainer.def
```

Pin arguments: `MICROMAMBA_VERSION`, `MICROMAMBA_SHA256`, `FSL_VERSION`,
`FSL_INSTALLER_SHA256`, `FREESURFER_SHA256`, `SUPERSYNTH_SHA256`,
`C3D_SHA256`. With a `*_SHA256` set, the build stops if the file differs.
The version numbers above are examples; use the values from your manifest.

## Verify Installation

Check that the CLI tool is available:
```bash
qneuro --version
```
