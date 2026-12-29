"""Guided editing of pipeline YAML without replacing advanced settings."""

import json
import re
from dataclasses import dataclass
from difflib import unified_diff
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from ..core.config import ConfigLoader, PipelineConfig, UniqueKeyYamlLoader
from ..core.exceptions import ConfigurationError
from .workbench_options import (
    PASSTHROUGH,
    plain,
    reference,
    step_options,
    step_template,
    unknown_keys,
)


@dataclass(frozen=True)
class Control:
    path: str
    label: str
    kind: str = "check"
    options: tuple = ()
    fallback: str = ""
    minimum: int | float | None = None
    maximum: int | float | None = None
    fallback_by_value: bool = False
    aliases: tuple = ()      # other spellings read (and updated) when the canonical key is absent
    placeholder: str = ""
    description: str = ""


@dataclass(frozen=True)
class MoreSettings:
    """A collapsible "More … settings" section generated from the option reference."""
    step: str
    label: str
    controls: tuple


PIPELINES = {
    "anat": "Anatomical", "dmri": "Diffusion", "relaxometry": "Relaxometry",
    "fmri": "Functional MRI", "gratio": "Aggregate g-ratio",
}
TRACTOGRAPHY = "dmri.modeling.tractography"
DWI = "dmri.preprocessing"
ANAT = "anat.preprocessing"
RELAX = "relaxometry.preprocessing"
STRUCTURAL_MASK_METHODS = ("fsl", "synthstrip", "hd-bet", "freesurfer", "ants")
GIBBS_METHODS = ("mrtrix", "dipy")
VOLUME_DENOISERS = ("ants", "mrtrix", "mppca", "patch2self", "nlmeans", "wavelets", "gaussian")

GROUPS = {
    "Study and resources": (
        Control("pipelines", "Pipelines in execution order", "plan"),
        Control("bids_dir", "BIDS directory", "text"),
        Control("output_dir", "Derivatives directory", "text"),
        Control("work_dir", "Work directory", "text"),
        Control("anat.input.t1w_search_pattern", "T1w search pattern outside BIDS ({subject}, {session})", "text"),
        Control("n_cpus", "CPU threads", "integer"),
        Control("use_gpu", "Use GPUs where supported (Eddy, TORTOISE, JAX fits)", "boolean"),
        Control("gpu_ids", "GPU ID (edit the YAML for a list of GPUs)", "integer", minimum=0),
        Control("skip_existing", "Reuse existing outputs"),
        Control("save_intermediates", "Save intermediate derivatives", "boolean"),
        Control("stop_on_error", "Stop the batch at the first error", "boolean"),
    ),
    "Brain masking": (
        Control(f"{DWI}.brain_masking.enabled", "Generate a diffusion brain mask", fallback="do_brain_masking"),
        Control(f"{DWI}.brain_masking.method", "Diffusion masking method", "select",
                ("mrtrix", *STRUCTURAL_MASK_METHODS), fallback="masking_method"),
        Control(f"{DWI}.brain_masking.mask_input", "Diffusion mask input", "select", ("b0", "average")),
        Control(f"{DWI}.brain_masking.apply_mask", "Apply mask to the diffusion series", "boolean"),
        Control(f"{DWI}.brain_masking.use_gpu", "Diffusion masking GPU (SynthStrip or HD-BET)", "boolean"),
        Control(f"{ANAT}.brain_masking.enabled", "Generate an anatomical brain mask"),
        Control(f"{ANAT}.brain_masking.method", "Anatomical masking method", "select", STRUCTURAL_MASK_METHODS),
        Control(f"{ANAT}.brain_masking.use_gpu", "Anatomical masking GPU (SynthStrip or HD-BET)", "boolean"),
        Control(f"{ANAT}.skull_stripped_outputs", "Save skull-stripped anatomical images", "boolean",
                fallback=f"{ANAT}.brain_masking.output_skull_stripped", fallback_by_value=True),
        Control(f"{RELAX}.brain_masking.method", "Relaxometry reference masking method", "select",
                STRUCTURAL_MASK_METHODS, fallback="relaxometry.masking.method"),
    ),
    "Diffusion": (
        Control(f"{DWI}.reorient.enabled", "Reorient diffusion images"),
        Control(f"{DWI}.resample.enabled", "Resample diffusion images"),
        Control(f"{DWI}.grad_check.enabled", "Check gradient orientations"),
        Control(f"{DWI}.grad_nonlin.enabled", "Correct gradient nonlinearity"),
        Control(f"{DWI}.denoising.enabled", "Denoise"),
        Control(f"{DWI}.denoising.method", "Denoising method", "select", VOLUME_DENOISERS),
        Control(f"{DWI}.denoising.parameters.patch_radius", "Denoising patch radius (voxels)", "integer",
                fallback=f"{DWI}.denoising.patch_radius", fallback_by_value=True),
        Control(f"{DWI}.denoising.parameters.pca_method", "PCA solver (MP-PCA)", "select", ("eig", "svd"),
                fallback=f"{DWI}.denoising.pca_method", fallback_by_value=True),
        Control(f"{DWI}.denoising.mask_dilation", "Denoising mask dilation (voxels)", "integer", minimum=0),
        Control(f"{DWI}.degibbs.enabled", "Remove Gibbs ringing"),
        Control(f"{DWI}.degibbs.method", "Gibbs unringing method", "select", GIBBS_METHODS),
        Control(f"{DWI}.tortoise_v4.enabled", "Use the integrated TORTOISE v4 workflow"),
        Control(f"{DWI}.tortoise_v4.epi", "TORTOISE susceptibility correction", "select", ("off", "T2Wreg", "DRBUDDI")),
        Control(f"{DWI}.tortoise_v4.denoising", "TORTOISE denoising", "select", ("off", "for_reg", "for_final")),
        Control(f"{DWI}.tortoise_v4.drift", "TORTOISE signal-drift correction", "select", ("off", "linear", "quadratic")),
        Control(f"{DWI}.tortoise_v4.correction_mode", "TORTOISE motion/eddy model", "select", ("motion", "quadratic", "cubic")),
        Control(f"{DWI}.tortoise_v4.gibbs", "TORTOISE: Gibbs-ringing correction"),
        Control(f"{DWI}.tortoise_v4.slice_to_volume", "TORTOISE: slice-to-volume correction"),
        Control(f"{DWI}.tortoise_v4.repol", "TORTOISE: outlier replacement"),
        Control(f"{DWI}.tortoise_v4.niter", "TORTOISE iterations", "integer"),
        Control(f"{DWI}.tortoise_v4.use_reverse_pe", "TORTOISE: use acquired reverse-PE DWIs"),
        Control(f"{DWI}.motion_correction.method", "Motion and eddy-current correction", "select",
                ("none", "eddy", "ants", "ants_native", "nifreeze", "shoreline", "shard")),
        Control(f"{DWI}.eddy.mask_dilation", "Eddy mask dilation (voxels)", "integer", minimum=0),
        Control(f"{DWI}.eddy.optimize_memory", "Eddy: convert input to int16 to save memory"),
        Control(f"{DWI}.eddy.options.repol", "Eddy: replace outlier slices (--repol)"),
        Control(f"{DWI}.eddy.options.cnr_maps", "Eddy: write CNR maps (--cnr_maps)"),
        Control(f"{DWI}.eddy.options.data_is_shelled", "Eddy: data are shelled (--data_is_shelled)"),
        Control(f"{DWI}.eddy.options.mporder", "Eddy slice-to-volume order (--mporder)", "integer", minimum=0),
        Control(f"{DWI}.distcorr.method", "Susceptibility correction", "select", ("none", "topup", "synb0", "drbuddi", "topup+drbuddi", "registration", "t2wreg")),
        Control(f"{DWI}.distcorr.fallback", "Allow Synb0 fallback when TOPUP has no reverse phase encoding"),
        Control(f"{DWI}.distcorr.config", "TOPUP configuration file", "text"),
        Control(f"{DWI}.distcorr.synb0.device", "Synb0 device", "select", ("cpu", "gpu")),
        Control(f"{DWI}.bias_correction.enabled", "Correct bias field", fallback="do_bias_correction"),
        Control(f"{DWI}.bias_correction.method", "Bias correction method", "select", ("ants", "mrtrix"), fallback="bias_method"),
        Control(f"{DWI}.coregistration.enabled", "Align to anatomy", fallback="do_coregistration"),
        Control(f"{DWI}.coregistration.method", "Anatomical alignment method", "select",
                ("ants", "fsl", "freesurfer", "synthmorph"), fallback="coreg_method"),
        Control(f"{DWI}.coregistration.reference_image", "Anatomical scan to align to", "select", ("auto", "T1w", "T2w")),
        Control(f"{DWI}.coregistration.moving_image", "Diffusion image used for alignment", "select",
                ("auto", "mean_dwi", "mean_b0", "supersynth")),
        Control(f"{DWI}.coregistration.fixed_image", "Anatomical image used for alignment", "select", ("native", "supersynth")),
        Control(f"{DWI}.coregistration.output_resolution", "Aligned output grid", "select", ("anatomical", "dwi", "native")),
    ),
    "Diffusion models": (
        Control("dmri.modeling.dti.enabled", "Fit diffusion tensor (DTI)", fallback="dmri.modeling.tensor.enabled"),
        Control("dmri.modeling.dti.method", "DTI backend", "select", ("dipy", "mrtrix"),
                fallback="dmri.modeling.tensor.method"),
        Control("dmri.modeling.dti.fit_method", "DTI fit method", "select", ("WLLS", "OLS", "NLLS", "RESTORE")),
        Control("dmri.modeling.dti.metrics", "DTI maps (e.g. fa, md, ad, rd, color_fa)", "list"),
        Control("dmri.modeling.fwe_dti.enabled", "Fit free-water DTI", fallback="dmri.modeling.fwdti.enabled"),
        Control("dmri.modeling.dki.enabled", "Fit diffusion kurtosis (DKI)"),
        Control("dmri.modeling.dki.fit_method", "DKI fit method", "select", ("WLLS", "OLS", "NLLS", "IRLS", "CLS", "CWLS")),
        Control("dmri.modeling.noddi.enabled", "Fit NODDI"),
        Control("dmri.modeling.noddi.method", "NODDI backend", "select", ("dmipy", "amico")),
        Control("dmri.modeling.noddi.solver", "NODDI dmipy solver", "select", ("brute2fine", "mix", "jax")),
        Control("dmri.modeling.noddi.device", "NODDI dmipy device", "select", ("auto", "cpu", "gpu")),
        Control("dmri.modeling.sandi.enabled", "Fit SANDI"),
        Control("dmri.modeling.sandi.method", "SANDI backend", "select", ("amico", "dmipy")),
        Control("dmri.modeling.microglia.enabled", "Fit the microglia model (dmipy)"),
        Control("dmri.modeling.nexi.enabled", "Fit NEXI"),
        Control("dmri.modeling.mapmri.enabled", "Fit MAP-MRI"),
        Control("dmri.modeling.csd.enabled", "Fit constrained spherical deconvolution (CSD)"),
        Control("dmri.modeling.csd.method", "CSD method", "select", ("msmt_csd", "csd")),
        Control("dmri.modeling.csd.lmax", "CSD maximum harmonic order (lmax)", "integer"),
    ),
    "Diffusion QC": (
        Control("qc.mriqc.enabled", "Run MRIQC"),
        Control("dmri.preprocessing.outliers.enabled", "Enable volume outlier handling"),
        Control("dmri.preprocessing.outliers.method", "Outlier method", "select", ("infqc", "eddy_qc", "threshold", "manual")),
        Control("dmri.preprocessing.outliers.model_path", "infQC SavedModel directory", "text"),
        Control("dmri.preprocessing.outliers.remove", "Exclude volumes flagged by infQC"),
        Control(f"{DWI}.outliers.threshold", "Outlier threshold (fraction)", "number", minimum=0, maximum=1),
        Control(f"{DWI}.outliers.batch_size", "infQC batch size", "integer"),
        Control(f"{DWI}.outliers.volumes_file", "Manual outlier indices file", "text"),
    ),
    "Tractography and tractometry": (
        Control(f"{TRACTOGRAPHY}.tractseg.enabled", "Segment bundles with TractSeg"),
        Control(f"{TRACTOGRAPHY}.pyafq.enabled", "Run pyAFQ tractometry"),
        Control(f"{TRACTOGRAPHY}.mrtrix.enabled", "Generate a whole-brain tractogram"),
        Control(f"{TRACTOGRAPHY}.mrtrix.algorithm", "Tracking algorithm", "select",
                ("iFOD2", "iFOD1", "SD_STREAM", "FACT", "Tensor_Det", "Tensor_Prob")),
        Control(f"{TRACTOGRAPHY}.mrtrix.select", "Number of streamlines", "integer"),
        Control(f"{TRACTOGRAPHY}.mrtrix.cutoff", "FOD amplitude cutoff", "number", minimum=0),
        Control(f"{TRACTOGRAPHY}.mrtrix.minlength", "Minimum streamline length (mm)", "number", minimum=0),
        Control(f"{TRACTOGRAPHY}.mrtrix.maxlength", "Maximum streamline length (mm)", "number", minimum=0),
        Control(f"{TRACTOGRAPHY}.mrtrix.act.enabled", "Use anatomically constrained tractography"),
        Control(f"{TRACTOGRAPHY}.mrtrix.act.five_tt", "Existing 5TT image (optional)", "text"),
        Control(f"{TRACTOGRAPHY}.mrtrix.filtering.method", "Streamline filtering", "select", ("none", "sift", "sift2")),
        Control(f"{TRACTOGRAPHY}.mrtrix.tdi.enabled", "Write a whole-brain track density image"),
        Control(f"{TRACTOGRAPHY}.tract_specific.enabled", "Run bundle-specific analysis"),
        Control(f"{TRACTOGRAPHY}.tract_specific.bundles", "TractSeg bundle names (comma-separated)", "list"),
        Control(f"{TRACTOGRAPHY}.tract_specific.metrics", "Model maps (e.g. DTI.FA, DTI.MD)", "list"),
        Control(f"{TRACTOGRAPHY}.tract_specific.profiles.enabled", "Generate along-tract profiles"),
        Control(f"{TRACTOGRAPHY}.tract_specific.profiles.nodes", "Nodes per streamline", "integer"),
        Control(f"{TRACTOGRAPHY}.tract_specific.track_density.enabled", "Write track density maps"),
    ),
    "Anatomical": (
        Control(f"{ANAT}.reorient.enabled", "Reorient anatomical images"),
        Control(f"{ANAT}.resample.enabled", "Resample anatomical images"),
        Control(f"{ANAT}.denoising.enabled", "Denoise"),
        Control(f"{ANAT}.denoising.method", "Denoising method", "select", ("ants", "nlmeans", "wavelets", "gaussian")),
        Control(f"{ANAT}.degibbs.enabled", "Remove Gibbs ringing", fallback=f"{ANAT}.gibbs.enabled"),
        Control(f"{ANAT}.degibbs.method", "Gibbs unringing method", "select", GIBBS_METHODS, fallback=f"{ANAT}.gibbs.method"),
        Control(f"{ANAT}.bias_correction.enabled", "Correct bias field"),
        Control(f"{ANAT}.sharpen.enabled", "Sharpen anatomical images"),
        Control(f"{ANAT}.coregistration.enabled", "Align anatomical contrasts to each other"),
        Control(f"{ANAT}.coregistration.reference_image", "Anatomical alignment reference", "select", ("auto", "T1w", "T2w")),
        Control(f"{ANAT}.coregistration.moving_image", "Moving image used for alignment", "select", ("native", "supersynth")),
        Control(f"{ANAT}.coregistration.fixed_image", "Fixed image used for alignment", "select", ("native", "supersynth")),
        Control(f"{ANAT}.normalization.enabled", "Normalize to a template"),
        Control(f"{ANAT}.normalization.template", "Normalization template image", "text"),
    ),
    "Anatomical segmentation": (
        Control("anat.segmentation.enabled", "Run atlas-based segmentation"),
        Control("anat.segmentation.atlas_file", "Atlas label image", "text"),
        Control("anat.segmentation.atlas_labels", "Atlas label lookup file", "text"),
        Control("anat.preprocessing.recon_all.enabled", "Run FreeSurfer recon-all"),
        Control("anat.fastsurfer.enabled", "Run FastSurfer"),
        Control("anat.fastsurfer.mode", "FastSurfer mode", "select", ("segmentation", "full")),
        Control("anat.fastsurfer.runtime", "FastSurfer runtime", "select", ("native", "docker", "apptainer", "singularity")),
        Control("anat.fastsurfer.image", "FastSurfer container image", "text"),
        Control("anat.deepprep.enabled", "Run DeepPrep"),
        Control("anat.deepprep.runtime", "DeepPrep runtime", "select", ("native", "docker", "apptainer", "singularity")),
        Control("anat.deepprep.image", "DeepPrep container image", "text"),
        Control("anat.super_synth.enabled", "Run SuperSynth segmentation"),
        Control("anat.super_synth.compute_volumes", "Compute SuperSynth regional volumes"),
        Control("anat.fsl_volumes.enabled", "Compute FSL FAST/FIRST volumes"),
        Control("anat.fsl_volumes.fast", "FSL FAST tissue volumes (CSF, GM, WM, TIV)", "boolean"),
        Control("anat.fsl_volumes.first", "FSL FIRST subcortical volumes", "boolean"),
    ),
    "Relaxometry": (
        Control(f"{RELAX}.reorient.enabled", "Reorient relaxometry images"),
        Control(f"{RELAX}.denoising.enabled", "Denoise"),
        Control(f"{RELAX}.denoising.method", "Denoising method", "select", VOLUME_DENOISERS),
        Control(f"{RELAX}.degibbs.enabled", "Remove Gibbs ringing"),
        Control(f"{RELAX}.degibbs.method", "Gibbs unringing method", "select", GIBBS_METHODS),
        Control(f"{RELAX}.motion_correction.enabled", "Correct motion across contrasts"),
        Control(f"{RELAX}.motion_correction.reference_volume", "SPGR reference volume (0-based)", "integer", minimum=0),
        Control("relaxometry.normalization.enabled", "Normalize relaxometry maps"),
        Control("relaxometry.modeling.despot1.enabled", "Fit DESPOT1"),
        Control("relaxometry.modeling.despot1.use_hifi", "Use IR-SPGR for DESPOT1-HIFI"),
        Control("relaxometry.modeling.despot2.enabled", "Fit DESPOT2"),
        Control("relaxometry.modeling.despot2fm.enabled", "Fit DESPOT2-FM"),
        Control("relaxometry.modeling.mcdespot.enabled", "Fit mcDESPOT"),
    ),
    "Functional MRI": (
        Control("fmriprep.enabled", "Run fMRIPrep"),
        Control("fmriprep.container_path", "Apptainer image", "text"),
        Control("fmriprep.docker_image", "Docker image", "text"),
        Control("fmriprep.fs_license_file", "FreeSurfer license file", "text"),
    ),
}
# ---------------------------------------------------------------------------
# "More … settings": every other documented setting of a step, generated from
# the option reference (docs/options_reference.md) so the form stays complete.
STEP_FORMS = {
    "Brain masking": ((f"{DWI}.brain_masking", "diffusion masking"), (f"{ANAT}.brain_masking", "anatomical masking"),
                      (f"{RELAX}.brain_masking", "relaxometry masking")),
    "Diffusion": tuple((f"{DWI}.{step}", label) for step, label in (
        ("reorient", "reorientation"), ("resample", "resampling"), ("grad_nonlin", "gradient nonlinearity"),
        ("denoising", "denoising"), ("degibbs", "Gibbs"), ("tortoise_v4", "TORTOISE"),
        ("motion_correction", "motion and eddy-current correction"), ("eddy", "Eddy"), ("distcorr", "susceptibility correction"),
        ("bias_correction", "bias correction"), ("coregistration", "alignment"))),
    "Diffusion models": tuple((f"dmri.modeling.{model}", label) for model, label in (
        ("dti", "DTI"), ("dki", "DKI"), ("fwe_dti", "free-water DTI"), ("mapmri", "MAP-MRI"), ("csd", "CSD"),
        ("noddi", "NODDI"), ("sandi", "SANDI"), ("microglia", "microglia model"), ("nexi", "NEXI"))),
    "Diffusion QC": ((f"{DWI}.outliers", "outlier"),),
    "Tractography and tractometry": tuple((f"{TRACTOGRAPHY}.{block}", label) for block, label in (
        ("mrtrix", "tractography"), ("tract_specific", "bundle analysis"))),
    "Anatomical": (("anat.input", "anatomical input"),) + tuple((f"{ANAT}.{step}", label) for step, label in (
        ("reorient", "reorientation"), ("resample", "resampling"), ("denoising", "denoising"),
        ("degibbs", "Gibbs"), ("bias_correction", "bias correction"), ("sharpen", "sharpening"),
        ("coregistration", "alignment"), ("normalization", "normalization"))),
    "Relaxometry": tuple((f"{RELAX}.{step}", label) for step, label in (
        ("denoising", "denoising"), ("degibbs", "Gibbs"), ("motion_correction", "motion correction"),
        ("b1", "B1 correction"))),
}
_CURATED = {control.path for group in GROUPS.values() for control in group}
# Choices for settings whose reference description does not start with the list.
CHOICES = {
    "brain_masking.method": ("fsl", "mrtrix", "synthstrip", "hd-bet", "freesurfer", "ants"),
    "coregistration.method": ("ants", "fsl", "freesurfer", "synthmorph"),
    "coregistration.transform_type": ("Rigid", "Affine", "SyN", "SyNOnly"),
    "coregistration.interpolation": ("linear", "nearestNeighbor", "bSpline", "genericLabel", "sinc"),
    "denoising.method": ("mrtrix", "ants", "mppca", "patch2self", "nlmeans", "wavelets", "gaussian"),
    "noddi.solver": ("brute2fine", "mix", "jax"), "sandi.solver": ("brute2fine", "mix", "jax"),
    "microglia.solver": ("brute2fine", "mix", "jax"),
    "denoising.pca_method": ("eig", "svd"), "denoising.model": ("ridge", "ols", "lasso"),
    "bias_correction.method": ("ants", "mrtrix"), "sharpen.method": ("ants",),
    "normalization.method": ("ants", "fsl"), "brain_masking.mask_input": ("b0", "average"),
    "synb0.registration_method": ("direct", "supersynth"), "synb0.registration_tool": ("fsl", "ants", "synthmorph"),
    "coregistration.application_mode": ("resample", "header"),
    "coregistration.output_resolution": ("anatomical", "dwi", "native"),
    "coregistration.reference_image": ("auto", "T1w", "T2w"),
    "coregistration.supersynth_registration": ("single", "multivariate"),
    "coregistration.moving_image": ("auto", "native", "mean_dwi", "mean_b0", "supersynth"),
    "coregistration.fixed_image": ("native", "supersynth"),
    "supersynth_mode": ("invivo", "exvivo", "cerebrum", "left-hemi", "right-hemi"),
    "coregistration.cost": ("normmi", "mutualinfo", "corratio", "normcorr", "leastsq"),
    "coregistration.skull_strip_mask_input": ("b0", "average"),
}
# Settings that apply to one method of their step: (relative key prefix, controlling key, values).
METHOD_GATES = {
    f"{DWI}.motion_correction": (("ants.", "method", ("ants",)), ("native.", "method", ("ants_native",)),
                                 ("nifreeze.", "method", ("nifreeze", "niifreeze")),
                                 ("shoreline.", "method", ("shoreline",)), ("shard.", "method", ("shard",))),
    f"{DWI}.distcorr": (("synb0.", "method", ("synb0",)), ("drbuddi.", "method", ("drbuddi", "topup+drbuddi")),
                        ("coregister_inputs", "method", ("topup", "topup+drbuddi")),
                        ("topup_inputs", "method", ("topup", "topup+drbuddi")),
                        ("fmap_registration.", "method", ("topup", "topup+drbuddi")),
                        ("registration.", "method", ("registration", "t2wreg"))),
    **{f"{workflow}.denoising": (("patch_radius", "method", ("mppca", "nlmeans")),
                                 ("block_radius", "method", ("nlmeans",)), ("pca_method", "method", ("mppca",)),
                                 ("model", "method", ("patch2self",)), ("sigma", "method", ("nlmeans", "gaussian")),
                                 ("wavelet", "method", ("wavelets",)), ("threshold", "method", ("wavelets",)))
       for workflow in (DWI, ANAT, RELAX)},
    "dmri.modeling.dti": (("fit_method", "method", ("dipy", None)), ("b0_threshold", "method", ("dipy", None))),
    "dmri.modeling.noddi": tuple((key, "method", ("dmipy", None)) for key in (
        "model_type", "distribution", "parallel_diffusivity", "iso_diffusivity", "fiso_file", "solver", "device",
        "gpu_device", "jax_cache_dir", "jax_log_compiles", "heartbeat_interval")),
    "dmri.modeling.sandi": tuple((key, "method", ("amico", None)) for key in (
        "soma_radii", "neurite_diffusivities", "extra_diffusivities", "l1_regularization", "l2_regularization")) + tuple(
        (key, "method", ("dmipy",)) for key in ("solver", "device", "gpu_device", "jax_cache_dir", "jax_log_compiles",
                                                "heartbeat_interval", "Delta_file", "delta_file")),
}
_OBJECT_TYPES = {"object", "block", "boolean/object", "list/object"}


def _choices(path, option):
    for suffix, values in CHOICES.items():
        if path.endswith("." + suffix):
            return values
    lead = re.match(r"((?:`[^`]+`(?:, | or |, or ))+`[^`]+`)(?=[ .;(]|$)", option.description)
    values = tuple(re.findall(r"`([^`]+)`", lead.group(1))) if lead else ()
    default = plain(option.default).strip()
    return values if values and (default in values or default in {"", "null"}) else ()


def _kind(option, choices):
    kind = option.type.lower()
    if kind in {"boolean", "boolean/null"}:
        return "boolean"
    if kind == "integer":
        return "integer"
    if kind in {"number", "seconds", "number/null"}:
        return "number"
    if kind in {"string", "path", "glob", "string/null"}:
        return "select" if choices else "text"
    return "yaml"  # lists, pairs and mixed values are typed as YAML


# Names whose plain spelling would read wrongly (Delta_file and delta_file differ only in case).
LABEL_WORDS = {"Delta_file": "big delta (Δ) file", "delta_file": "small delta (δ) file", "TE_file": "TE file",
               "fwhm": "FWHM", "b0": "b0", "gpu": "GPU", "ids": "IDs", "lmax": "lmax", "fa": "FA", "ants": "ANTs"}


def _label(key):
    parts = [" ".join(LABEL_WORDS.get(word, word) for word in LABEL_WORDS.get(part, part).replace("_", " ").split(" "))
             for part in key.split(".")]
    text = " › ".join(parts)
    return text[:1].upper() + text[1:]


def _generated(step, label):
    rows = [(key, option) for key, option in step_options(step)
            if not option.alias_of and "*" not in key and not (set(key.split(".")) & PASSTHROUGH)]
    # Each block's settings together, its enabled switch first (later settings depend on it).
    rows.sort(key=lambda row: (row[0].rsplit(".", 1)[0] if "." in row[0] else "",
                               not row[0].endswith("enabled"), row[0]))
    parents = {key.rsplit(".", 1)[0] for key, _ in rows if "." in key}
    controls = []
    for key, option in rows:
        path = f"{step}.{key}"
        if option.type == "mixed" and "as DTI" in option.default:  # DKI/MAP-MRI rows that reuse the DTI keys
            option = next((other for other in reference() if other.path == f"dmri.modeling.dti.{key}"), option)
        if (path in _CURATED or key in parents or option.type.lower() in _OBJECT_TYPES
                or path in {control.path for control in controls}):
            continue
        choices = _choices(path, option)
        kind = _kind(option, choices)
        aliases = tuple(other.path for other in reference() if other.alias_of == path)
        default = plain(option.default)
        controls.append(Control(
            path, _label(key), kind, choices, aliases=aliases, placeholder=f"Default: {default}" if default else "",
            description=plain(option.description), minimum=-1 if default.startswith("-") else 0 if kind == "integer" else None,
        ))
    return MoreSettings(step, f"More {label} settings", tuple(controls)) if controls else None


def _placed(controls, title):
    """Each step's "More … settings" block right under that step's own settings (so it is easy to find);
    a step with no settings in the form keeps its block at the end of the section."""
    after, tail = {}, []
    for step, label in STEP_FORMS.get(title, ()):
        if not (more := _generated(step, label)):
            continue
        owned = [index for index, control in enumerate(controls)
                 if control.path == step or control.path.startswith(step + ".")]
        (after.setdefault(owned[-1], []) if owned else tail).append(more)
    return tuple(item for index, control in enumerate(controls) for item in (control, *after.get(index, ()))) + tuple(tail)


FORM = {title: _placed(controls, title) for title, controls in GROUPS.items()}
CONTROLS = tuple(control for items in FORM.values() for item in items
                 for control in (item.controls if isinstance(item, MoreSettings) else (item,)))

# Branching: a control is shown only when the controls it depends on are set.
# Each entry is a list of clauses that must all hold; a clause is a tuple of
# alternatives (path, accepted values), any of which may hold. ON means a
# checked box; None in the values accepts an unset control (its default).
ON = ("enabled",)


def _when(*clauses):
    return [clause if isinstance(clause[0], tuple) else (clause,) for clause in clauses]


def _on(path):
    return (path, ON)


SHOW_WHEN = {
    "gpu_ids": _when(("use_gpu", ("true",))),
    **{f"{DWI}.brain_masking.{key}": _when(_on(f"{DWI}.brain_masking.enabled"))
       for key in ("method", "mask_input", "apply_mask", "use_gpu")},
    **{f"{ANAT}.brain_masking.{key}": _when(_on(f"{ANAT}.brain_masking.enabled")) for key in ("method", "use_gpu")},
    f"{DWI}.denoising.method": _when(_on(f"{DWI}.denoising.enabled")),
    f"{DWI}.denoising.parameters.patch_radius": _when(
        _on(f"{DWI}.denoising.enabled"), (f"{DWI}.denoising.method", ("mppca", "nlmeans"))),
    f"{DWI}.denoising.parameters.pca_method": _when(
        _on(f"{DWI}.denoising.enabled"), (f"{DWI}.denoising.method", ("mppca",))),
    f"{DWI}.denoising.mask_dilation": _when(_on(f"{DWI}.denoising.enabled")),
    f"{DWI}.degibbs.method": _when(_on(f"{DWI}.degibbs.enabled")),
    **{f"{DWI}.tortoise_v4.{key}": _when(_on(f"{DWI}.tortoise_v4.enabled")) for key in (
        "epi", "denoising", "drift", "correction_mode", "gibbs", "slice_to_volume", "repol", "niter", "use_reverse_pe")},
    # TORTOISE replaces Eddy and the other motion-correction methods.
    f"{DWI}.motion_correction.method": _when((f"{DWI}.tortoise_v4.enabled", ((),))),
    **{f"{DWI}.eddy.{key}": _when((f"{DWI}.tortoise_v4.enabled", ((),)), (f"{DWI}.motion_correction.method", ("eddy",)))
       for key in ("mask_dilation", "optimize_memory", "options.repol", "options.cnr_maps",
                   "options.data_is_shelled", "options.mporder")},
    f"{DWI}.distcorr.fallback": _when((f"{DWI}.distcorr.method", ("topup", "topup+drbuddi"))),
    f"{DWI}.distcorr.config": _when((f"{DWI}.distcorr.method", ("topup", "topup+drbuddi", "synb0"))),
    f"{DWI}.distcorr.synb0.device": _when(((f"{DWI}.distcorr.method", ("synb0",)), _on(f"{DWI}.distcorr.fallback"))),
    f"{DWI}.bias_correction.method": _when(_on(f"{DWI}.bias_correction.enabled")),
    **{f"{DWI}.coregistration.{key}": _when(_on(f"{DWI}.coregistration.enabled"))
       for key in ("method", "reference_image", "moving_image", "fixed_image", "output_resolution")},
    **{f"dmri.modeling.dti.{key}": _when(_on("dmri.modeling.dti.enabled")) for key in ("method", "fit_method", "metrics")},
    "dmri.modeling.noddi.method": _when(_on("dmri.modeling.noddi.enabled")),
    "dmri.modeling.dki.fit_method": _when(_on("dmri.modeling.dki.enabled")),
    "dmri.modeling.sandi.method": _when(_on("dmri.modeling.sandi.enabled")),
    **{f"dmri.modeling.noddi.{key}": _when(_on("dmri.modeling.noddi.enabled"),
                                           ("dmri.modeling.noddi.method", ("dmipy", None)))
       for key in ("solver", "device")},
    **{f"dmri.modeling.csd.{key}": _when(_on("dmri.modeling.csd.enabled")) for key in ("method", "lmax")},
    **{f"{DWI}.outliers.{key}": _when(_on(f"{DWI}.outliers.enabled")) for key in ("method",)},
    **{f"{DWI}.outliers.{key}": _when(_on(f"{DWI}.outliers.enabled"), (f"{DWI}.outliers.method", ("infqc",)))
       for key in ("model_path", "remove", "batch_size")},
    f"{DWI}.outliers.threshold": _when(_on(f"{DWI}.outliers.enabled"),
                                       (f"{DWI}.outliers.method", ("infqc", "threshold", None))),
    f"{DWI}.outliers.volumes_file": _when(_on(f"{DWI}.outliers.enabled"),
                                          (f"{DWI}.outliers.method", ("manual", "eddy_qc"))),
    **{f"{TRACTOGRAPHY}.mrtrix.{key}": _when(_on(f"{TRACTOGRAPHY}.mrtrix.enabled")) for key in (
        "algorithm", "select", "cutoff", "minlength", "maxlength", "act.enabled", "filtering.method", "tdi.enabled")},
    f"{TRACTOGRAPHY}.mrtrix.act.five_tt": _when(_on(f"{TRACTOGRAPHY}.mrtrix.enabled"),
                                                 _on(f"{TRACTOGRAPHY}.mrtrix.act.enabled")),
    **{f"{TRACTOGRAPHY}.tract_specific.{key}": _when(_on(f"{TRACTOGRAPHY}.tract_specific.enabled"))
       for key in ("bundles", "metrics", "profiles.enabled", "track_density.enabled")},
    f"{TRACTOGRAPHY}.tract_specific.profiles.nodes": _when(_on(f"{TRACTOGRAPHY}.tract_specific.enabled"),
                                                            _on(f"{TRACTOGRAPHY}.tract_specific.profiles.enabled")),
    f"{ANAT}.denoising.method": _when(_on(f"{ANAT}.denoising.enabled")),
    f"{ANAT}.degibbs.method": _when(_on(f"{ANAT}.degibbs.enabled")),
    **{f"{ANAT}.coregistration.{key}": _when(_on(f"{ANAT}.coregistration.enabled"))
       for key in ("reference_image", "moving_image", "fixed_image")},
    f"{ANAT}.normalization.template": _when(_on(f"{ANAT}.normalization.enabled")),
    **{f"anat.segmentation.{key}": _when(_on("anat.segmentation.enabled")) for key in ("atlas_file", "atlas_labels")},
    **{f"anat.fastsurfer.{key}": _when(_on("anat.fastsurfer.enabled")) for key in ("mode", "runtime")},
    "anat.fastsurfer.image": _when(_on("anat.fastsurfer.enabled"),
                                   ("anat.fastsurfer.runtime", ("docker", "apptainer", "singularity"))),
    "anat.deepprep.runtime": _when(_on("anat.deepprep.enabled")),
    "anat.deepprep.image": _when(_on("anat.deepprep.enabled"),
                                 ("anat.deepprep.runtime", ("docker", "apptainer", "singularity"))),
    "anat.super_synth.compute_volumes": _when(_on("anat.super_synth.enabled")),
    f"{RELAX}.denoising.method": _when(_on(f"{RELAX}.denoising.enabled")),
    f"{RELAX}.degibbs.method": _when(_on(f"{RELAX}.degibbs.enabled")),
    f"{RELAX}.motion_correction.reference_volume": _when(_on(f"{RELAX}.motion_correction.enabled")),
    "relaxometry.modeling.despot1.use_hifi": _when(_on("relaxometry.modeling.despot1.enabled")),
    **{f"fmriprep.{key}": _when(_on("fmriprep.enabled")) for key in ("container_path", "docker_image", "fs_license_file")},
}
CONTROL_BY_PATH = {control.path: control for control in CONTROLS}
STEP_SWITCH = {
    f"{DWI}.motion_correction": _when((f"{DWI}.tortoise_v4.enabled", ((),))),
    f"{DWI}.eddy": _when((f"{DWI}.tortoise_v4.enabled", ((),)), (f"{DWI}.motion_correction.method", ("eddy",))),
    f"{DWI}.distcorr": _when((f"{DWI}.distcorr.method", ("topup", "synb0", "drbuddi", "topup+drbuddi", "registration", "t2wreg"))),
}


def _switch(path):
    """Clause that a block's enabled switch is on."""
    control = CONTROL_BY_PATH[path]
    if control.kind == "check":
        return (path, ON)
    default_on = any(item.path == path and "true" in item.default for item in reference())
    return (path, ("true", None) if default_on else ("true",))


for _items in FORM.values():
    for _more in (item for item in _items if isinstance(item, MoreSettings)):
        _gates = METHOD_GATES.get(_more.step, ())
        for _control in _more.controls:
            _rules = list(STEP_SWITCH.get(_more.step, ()))
            if not _rules and f"{_more.step}.enabled" in CONTROL_BY_PATH and _control.path != f"{_more.step}.enabled":
                _rules.append((_switch(f"{_more.step}.enabled"),))
            _key = _control.path[len(_more.step) + 1:]
            for _prefix, _field, _values in _gates:
                if _key.startswith(_prefix) and f"{_more.step}.{_field}" in CONTROL_BY_PATH:
                    _rules.append(((f"{_more.step}.{_field}", _values),))
            _parts = _key.split(".")
            for _depth in range(1, len(_parts)):  # nested blocks with their own switch
                _block = ".".join([_more.step, *_parts[:_depth]])
                if f"{_block}.enabled" in CONTROL_BY_PATH and f"{_block}.enabled" != _control.path:
                    _rules.append((_switch(f"{_block}.enabled"),))
            if _rules:
                SHOW_WHEN[_control.path] = _rules

# Settings appear only when a workflow that reads them is in the pipeline plan
# (all of them while no pipeline is chosen). The first matching prefix wins.
PIPELINE_OF = (
    ("qc.", ("anat", "dmri")), ("dmri.", ("dmri",)), ("anat.", ("anat", "dmri")),  # dMRI runs anatomical preprocessing
    ("relaxometry.", ("relaxometry",)), ("fmriprep.", ("fmri",)),
)


ROW_INDEX = {control.path: index for index, control in enumerate(CONTROLS)}


def visibility_rules():
    """Rules for the client-side visibility callback, by control index."""
    index = {control.path: number for number, control in enumerate(CONTROLS)}
    rules = []
    for control in CONTROLS:
        clauses = [[[index[path], list(values)] for path, values in clause] for clause in SHOW_WHEN.get(control.path, [])]
        pipelines = next((owners for prefix, owners in PIPELINE_OF if control.path.startswith(prefix)), None)
        rules.append({"when": clauses, "pipelines": list(pipelines) if pipelines else None,
                      "check": control.kind == "check"})
    return rules
STEP_SETTINGS = {
    **{f"{DWI}.{step}": f"Diffusion · {label}" for step, label in (
        ("reorient", "Reorientation"), ("resample", "Resampling"), ("grad_check", "Gradient check"),
        ("grad_nonlin", "Gradient nonlinearity"), ("denoising", "Denoising"), ("degibbs", "Gibbs unringing"),
        ("motion_correction", "Motion and eddy-current correction"), ("eddy", "Eddy"), ("distcorr", "Susceptibility correction"),
        ("tortoise_v4", "TORTOISE v4"), ("outliers", "Outliers and infQC"), ("bias_correction", "Bias correction"),
        ("coregistration", "Alignment to anatomy"), ("brain_masking", "Brain masking"),
    )},
    **{f"{ANAT}.{step}": f"Anatomical · {label}" for step, label in (
        ("reorient", "Reorientation"), ("resample", "Resampling"), ("denoising", "Denoising"),
        ("degibbs", "Gibbs unringing"), ("bias_correction", "Bias correction"), ("sharpen", "Sharpening"),
        ("brain_masking", "Brain masking"), ("coregistration", "Contrast alignment"),
        ("normalization", "Normalization"),
    )},
    "anat.input": "Anatomical · Input selection",
    **{f"dmri.modeling.{model}": f"Diffusion · {label}" for model, label in (
        ("dti", "DTI"), ("dki", "DKI"), ("fwe_dti", "Free-water DTI"), ("mapmri", "MAP-MRI"), ("csd", "CSD"),
        ("noddi", "NODDI"), ("sandi", "SANDI"), ("microglia", "Microglia model"), ("nexi", "NEXI"),
    )},
    **{f"{TRACTOGRAPHY}.{block}": f"Diffusion · {label}" for block, label in (
        ("mrtrix", "MRtrix tractography"), ("tractseg", "TractSeg"), ("pyafq", "pyAFQ"),
        ("tract_specific", "Bundle-specific analysis"),
    )},
    **{f"{RELAX}.{step}": f"Relaxometry · {label}" for step, label in (
        ("denoising", "Denoising"), ("motion_correction", "Motion correction"), ("b1", "B1 correction"),
    )},
    "dmri.modeling": "Diffusion · Model fitting",
    TRACTOGRAPHY: "Diffusion · Tractography and tractometry",
    "anat.segmentation": "Anatomical · Atlas segmentation",
    "relaxometry.modeling": "Relaxometry · Model fitting",
    "relaxometry.normalization": "Relaxometry · Normalization",
    "fmriprep": "Functional MRI · fMRIPrep",
}
STEP_EXAMPLES = {
    f"{DWI}.reorient": "orientation: RAS",
    f"{DWI}.resample": "resolution: [1.5, 1.5, 1.5]",
    f"{DWI}.denoising": "parameters:\n  patch_radius: 2\n  preserve_outside_mask: true",
    f"{DWI}.eddy": "mask_dilation: 3",
    f"{DWI}.outliers": "method: manual\nmanual_indices: [0, 5]",
    f"{DWI}.coregistration": "output_resolution: native",
    f"{DWI}.tortoise_v4": "epi: 'off'\noutput_res: [1.5, 1.5, 1.5]",
    f"{ANAT}.resample": "resolution: [1, 1, 1]",
    f"{ANAT}.brain_masking": "method: synthstrip\nuse_gpu: false",
    f"{RELAX}.motion_correction": "reference_volume: 0",
}
GUIDANCE = {
    "Study and resources": "Pipelines run in the order shown.",
    "Brain masking": "Diffusion can save a mask without applying it to the series. Relaxometry always masks its SPGR reference. "
                     "Workbench uses the configured methods and requires their corresponding tools to be installed.",
    "Diffusion": "Options appear as you turn steps on. TORTOISE replaces Eddy; Eddy uses the GPU when GPUs are on. "
                 "Every other setting is under All settings for a step.",
    "Diffusion QC": "Select infQC to score volumes with a SavedModel. Leave exclusion unchecked to review flags without dropping volumes.",
    "Relaxometry": "Choose DESPOT1 first for the downstream DESPOT fits. HIFI also needs an IR-SPGR series.",
    "Tractography and tractometry": "TractSeg produces bundle masks. Enable the model that produces each map you want to sample. Edit YAML directly for custom inclusion and exclusion ROIs.",
}
STARTER = "pipelines:\n- dmri\nn_cpus: 4\nskip_existing: true\n"


def move_pipeline(plan, pipeline, direction):
    order = list(plan or [])
    if pipeline in order:
        index = order.index(pipeline)
        destination = index + direction
        if 0 <= destination < len(order):
            order[index], order[destination] = order[destination], order[index]
    return order


def settings_diff(original, draft):
    """Compare settings without highlighting changes that only affect formatting."""
    before = yaml.safe_dump(parse_document(original), sort_keys=True).splitlines()
    after = yaml.safe_dump(parse_document(draft), sort_keys=True).splitlines()
    return list(unified_diff(before, after, fromfile="Starting settings", tofile="Draft settings", lineterm=""))


def parse_document(text):
    data = yaml.load(text or "{}", Loader=UniqueKeyYamlLoader)
    if not isinstance(data, dict):
        raise ValueError("The YAML must contain a mapping of pipeline settings.")
    return data


def _get(data, path):
    for key in path.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def _fallback_applies(data, control):
    if not control.fallback:
        return False
    if control.fallback_by_value or "." not in control.fallback:
        return _get(data, control.path) is None
    return not _get(data, control.path.rsplit(".", 1)[0])


def _legacy_tortoise(data):
    from ..workflows.pipelines.integrated_preprocessing_workflow import (
        _TORTOISE_V4_METHODS,
    )

    return (_get(data, f"{DWI}.tortoise_v4") is None
            and _get(data, f"{DWI}.motion_correction.method") in _TORTOISE_V4_METHODS)


def control_values(text):
    from ..cli import _resolve_pipeline_plan

    data = parse_document(text)
    config = PipelineConfig(config_data=data)
    values = []
    for control in CONTROLS:
        value = _get(data, control.path)
        if value is None:
            value = next((_get(data, alias) for alias in control.aliases if _get(data, alias) is not None), None)
        if _fallback_applies(data, control):
            value = _get(data, control.fallback)
        if control.path == f"{DWI}.motion_correction.method" and value is None and _get(data, f"{DWI}.eddy.enabled") is True:
            value = "eddy"  # legacy eddy.enabled; shown only, not written unless changed
        if control.path == f"{DWI}.motion_correction.method" and value == "eddy":
            from .dmri.motion import MODEL_BASED_METHODS

            eddy_method = str(_get(data, f"{DWI}.eddy.method") or "").lower()
            if eddy_method in MODEL_BASED_METHODS:
                value = "nifreeze" if eddy_method == "niifreeze" else eddy_method  # eddy.method: nifreeze etc.
        if control.path == f"{DWI}.tortoise_v4.enabled" and value is None:
            value = _get(data, f"{DWI}.tortoise_v4") is not None or _legacy_tortoise(data)
        if control.path in {"skip_existing", "n_cpus"}:
            value = config.get(control.path)
        if control.kind == "check":
            value = ["enabled"] if value is True else []
        elif control.kind == "boolean":
            value = {True: "true", False: "false"}.get(value) if isinstance(value, bool) else None
        elif control.kind == "plan":
            value = _resolve_pipeline_plan(config, None)
        elif control.kind == "select" and value is False and "off" in control.options:
            value = "off"  # YAML 1.1 reads an unquoted off as false
        elif control.kind == "select" and value not in control.options:
            value = None
        elif control.kind == "yaml":
            value = None if value is None else yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("...").strip()
        elif control.kind == "list":
            value = ", ".join(value) if isinstance(value, list) and all(isinstance(item, str) for item in value) else None
        elif control.kind in {"integer", "number"} and (not isinstance(value, (int, float)) or isinstance(value, bool)) or control.kind == "text" and value is not None and not isinstance(value, str):
            value = None
        values.append(value)
    return values


def _patch(data, path, value, *, clear=False):
    keys = path.split(".")
    node = data
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            if clear and key not in node:
                return
            if node.get(key) is not None:
                raise ValueError(f"Cannot edit {path}. {key} must be a YAML mapping.")
        node[key] = dict(node.get(key) or {})
        node = node[key]
    if clear:
        node.pop(keys[-1], None)
    else:
        node[keys[-1]] = value


def apply_controls(text, previous, current):
    data = parse_document(text)
    changed = False
    for control, before, after in zip(CONTROLS, previous, current, strict=True):
        if before == after:
            continue
        if control.kind == "select" and not after:
            continue
        changed = True
        path = control.path
        if _get(data, path) is None:  # update an alternative spelling already in the file
            path = next((alias for alias in control.aliases if _get(data, alias) is not None), path)
        if not control.fallback_by_value and _fallback_applies(data, control):
            legacy_parent, separator, _ = control.fallback.rpartition(".")
            if separator and _get(data, legacy_parent):
                path = control.fallback
        if control.kind == "plan":
            data.pop("pipeline", None)
            _patch(data, path, list(after or []))
        elif control.kind == "check":
            if path == f"{DWI}.tortoise_v4.enabled" and _legacy_tortoise(data):
                _patch(data, f"{DWI}.tortoise_v4", _get(data, f"{DWI}.motion_correction.tortoise_v4") or {})
            _patch(data, path, "enabled" in (after or []))
        elif control.kind == "boolean":
            _patch(data, path, after == "true", clear=after is None)
        elif control.kind == "list":
            _patch(data, path, [item.strip() for item in re.split(r"[,\n]", after or "") if item.strip()])
        elif control.kind == "yaml":
            if not (after or "").strip():
                _patch(data, path, None, clear=True)
            else:
                try:
                    _patch(data, path, yaml.safe_load(after))
                except yaml.YAMLError as exc:
                    raise ValueError(f"{control.label}: enter a YAML value, for example [1.5, 1.5, 1.5].") from exc
        else:
            if control.kind in {"integer", "number"} and after is not None:
                minimum = control.minimum if control.minimum is not None else (1 if control.kind == "integer" else None)
                if not isinstance(after, (int, float)) or not isfinite(after):
                    raise ValueError(f"Enter a finite number for {control.label}.")
                if control.kind == "integer" and after != int(after):
                    raise ValueError(f"{control.label} must be a whole number.")
                if minimum is not None and after < minimum:
                    raise ValueError(f"{control.label} must be at least {minimum}.")
                if control.maximum is not None and after > control.maximum:
                    raise ValueError(f"{control.label} must be at most {control.maximum}.")
            _patch(data, path, after, clear=after in ("", None))
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True) if changed else text


def step_settings(text, path):
    if path not in STEP_SETTINGS:
        raise ValueError("Choose a processing step.")
    data = parse_document(text)
    if path == f"{DWI}.tortoise_v4" and _legacy_tortoise(data):
        value = _get(data, f"{DWI}.motion_correction.tortoise_v4")
    else:
        value = _get(data, path)
    if value is not None and not isinstance(value, dict):
        raise ValueError(f"{path} must be a YAML mapping.")
    return value or {}


def apply_step_settings(text, path, fragment):
    def merge(before, updates):
        merged = dict(before)
        for key, value in updates.items():
            previous = merged.get(key)
            merged[key] = merge(previous, value) if isinstance(previous, dict) and isinstance(value, dict) else value
        return merged

    before = step_settings(text, path)
    updated = merge(before, parse_document(fragment))
    if before == updated:
        return text
    data = parse_document(text)
    if path == f"{DWI}.tortoise_v4" and _get(data, path) is None and not _legacy_tortoise(data):
        updated.setdefault("enabled", False)
    _patch(data, path, updated)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def validate_document(text):
    from ..cli import _resolve_pipeline_plan, validate_required_arguments
    from ..workflows.pipelines.anat_config import parse_anatomical_config
    from ..workflows.pipelines.relaxometry_config import parse_relaxometry_config

    data = ConfigLoader._expand_env_vars(parse_document(text))
    config = PipelineConfig.from_dict(data)
    plan = _resolve_pipeline_plan(config, None)
    validate_required_arguments(config)
    if "anat" in plan:
        anatomy = parse_anatomical_config(config)
        if anatomy.segmentation.enabled and not anatomy.segmentation.atlas_file:
            raise ConfigurationError("Choose an atlas label image for anatomical segmentation.")
    if "relaxometry" in plan:
        modeling = parse_relaxometry_config(config).modeling
        if not modeling.despot1.get("enabled") and any(
            item.get("enabled") for item in (modeling.despot2, modeling.despot2fm, modeling.mcdespot)
        ):
            raise ConfigurationError("Enable DESPOT1 or DESPOT1-HIFI for the downstream relaxometry fits.")
    if "fmri" in plan and not config.get("fmriprep.enabled", False):
        raise ConfigurationError("The fMRI workflow requires fmriprep.enabled: true.")
    if "dmri" in plan and config.get("dmri.preprocessing.outliers.enabled", False):
        method = config.get("dmri.preprocessing.outliers.method")
        if method in {"infqc", "deep_learning"} and not config.get("dmri.preprocessing.outliers.model_path"):
            raise ConfigurationError("Set the infQC SavedModel directory before using infQC.")
    if "dmri" in plan:
        tract_cfg = config.get(TRACTOGRAPHY) or {}
        specific = tract_cfg.get("tract_specific") or {}
        profiles = specific.get("profiles") or {}
        if profiles.get("enabled") and not specific.get("enabled"):
            raise ConfigurationError("Enable bundle-specific analysis to generate along-tract profiles.")
        if specific.get("enabled"):
            bundles = specific.get("bundles") or []
            if not isinstance(bundles, list) or not bundles:
                raise ConfigurationError("Enter at least one bundle for bundle-specific analysis.")
            if not all(isinstance(bundle, str) or isinstance(bundle, dict) and bundle.get("name") for bundle in bundles):
                raise ConfigurationError("Specify each bundle by name or as a named ROI definition.")
            if not specific.get("metrics") and profiles.get("enabled"):
                raise ConfigurationError("Enter at least one model map for along-tract profiles.")
            if profiles.get("enabled") and int(profiles.get("nodes", 100)) < 2:
                raise ConfigurationError("Along-tract profiles require at least two nodes per streamline.")
            if (tract_cfg.get("mrtrix") or {}).get("enabled") is False:
                raise ConfigurationError("Enable MRtrix whole-brain tractography for bundle-specific analysis.")
            if any(isinstance(bundle, str) or bundle.get("source", "roi").lower() == "tractseg" for bundle in bundles):
                if not (tract_cfg.get("tractseg") or {}).get("enabled"):
                    raise ConfigurationError("Enable TractSeg to use named TractSeg bundles.")
    return config, plan


def check_session_inputs(config, plan, subject, session):
    """Check native TOPUP input coverage without writing BIDS sidecars."""
    from ..io.dmri.bids import bids_find_dwi, bids_find_epi_fieldmaps
    from ..workflows.pipelines.dmri import (
        _find_dwi_fieldmap_groups,
        _partition_dwi_inputs,
        _select_dwi_inputs,
    )
    from ..workflows.pipelines.integrated_preprocessing_workflow import (
        _post_tortoise_distcorr_requested,
        _resolve_tortoise_v4_config,
    )

    if "dmri" not in plan:
        return ["The pipeline plan has no diffusion workflow."]
    directory = config.bids_dir / f"sub-{subject}"
    if session:
        directory /= f"ses-{session}"
    if not directory.is_dir():
        raise ValueError("The selected participant/session is absent from the BIDS directory in this YAML.")
    dmri = config.get("dmri") or {}
    dwis = _select_dwi_inputs(bids_find_dwi(directory / "dwi", derive_timing_sidecars=False), dmri)
    if not dwis:
        return ["No DWI files match the selected session and diffusion input filters."]
    messages = [f"{len(dwis)} DWI acquisition(s) match the diffusion input filters."]
    preproc = dmri.get("preprocessing") or {}
    distcorr = preproc.get("distcorr") or {}
    tortoise_enabled, tortoise = _resolve_tortoise_v4_config(preproc)
    if _post_tortoise_distcorr_requested(preproc) or (tortoise_enabled and str(tortoise.get("epi", "off")).lower() != "off"):
        return [*messages, "This configuration uses a TORTOISE distortion route. Native TOPUP coverage was not checked."]
    if distcorr.get("method") not in {"topup", "topup+drbuddi"}:
        return [*messages, "Native TOPUP is disabled in the current configuration."]
    fieldmaps = bids_find_epi_fieldmaps(directory / "fmap")
    for _, files in _partition_dwi_inputs(dwis, dmri):
        groups = _find_dwi_fieldmap_groups(files, dwis, fieldmaps, use_external_references=True)
        matched = {item.img for group in groups for item in group["targets"]}
        for dwi in files:
            if dwi.img in matched:
                note = "matching opposite phase-encoding reference"
            elif distcorr.get("fallback"):
                note = "no matching opposite phase-encoding reference. Synb0 fallback requires a usable anatomical image"
            else:
                note = "no matching opposite phase-encoding reference. Native TOPUP cannot run for this acquisition"
            messages.append(f"{dwi.img.name} · {note}.")
    return messages


def save_document(text, destination):
    if not destination or Path(destination).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Enter a new filename ending in .yaml or .yml.")
    path = Path(destination).expanduser()
    try:
        with TemporaryDirectory(prefix=".qneuro-yaml-", dir=path.parent) as directory:
            staged = Path(directory) / path.name
            staged.write_text(text, encoding="utf-8")
            path.hardlink_to(staged)
    except FileExistsError as exc:
        raise ValueError(f"{path} already exists. Choose a new filename.") from exc
    return path.resolve()


def _control_id(control):
    """Pattern-matching id: one wildcard dependency keeps the browser fast with hundreds of settings."""
    return {"type": "yaml-control", "index": control.path}


def _dom_id(component_id):
    """The DOM id Dash renders for a dictionary id (sorted, compact JSON), for label targets."""
    return json.dumps(component_id, sort_keys=True, separators=(",", ":"))


def _value_problem(control, value):
    """Why a configured value does not fit its setting, or None."""
    if control.kind == "select":
        if value is False and "off" in control.options:
            return None
        if not isinstance(value, str) or value.lower() not in {item.lower() for item in control.options}:
            return f"{value!r} is not one of {', '.join(control.options)}"
    elif control.kind in {"check", "boolean"} and not isinstance(value, bool):
        return f"{value!r} should be true or false"
    elif control.kind == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
        return f"{value!r} should be a whole number"
    elif control.kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))):
        try:  # PyYAML reads 3e-9 (no decimal point) as text; the pipeline converts such values
            float(value)
        except (TypeError, ValueError):
            return f"{value!r} should be a number"
    elif control.kind in {"integer", "number"} and isinstance(value, (int, float)):
        if control.minimum is not None and value < control.minimum:
            return f"{value} is below {control.minimum}"
        if control.maximum is not None and value > control.maximum:
            return f"{value} is above {control.maximum}"
    elif control.kind == "text" and not isinstance(value, str):
        return f"{value!r} should be text"
    elif control.kind == "list" and not (isinstance(value, list) and all(
            isinstance(item, str) or isinstance(item, dict) and item.get("name") for item in value)):
        return f"{value!r} should be a list of names"
    return None


def _combination_problems(data):
    """Settings that are individually valid but do not work together (from the option reference)."""
    problems = []
    eddy = _get(data, f"{DWI}.eddy.options") or {}
    if isinstance(eddy, dict) and eddy.get("mporder") and not (eddy.get("slspec") or eddy.get("json")):
        problems.append(f"{DWI}.eddy.options.mporder: FSL Eddy needs slspec or json: true (slice timing) for mporder")
    if _get(data, "dmri.modeling.csd.enabled") and _get(data, "dmri.modeling.csd.method") in {None, "msmt_csd"}:
        algorithm = _get(data, "dmri.modeling.csd.response_algorithm")
        if algorithm not in {None, "dhollander"}:
            problems.append(f"dmri.modeling.csd.response_algorithm: multi-tissue CSD needs dhollander, not {algorithm}")
    connectome = _get(data, f"{TRACTOGRAPHY}.tract_specific.connectome") or {}
    if isinstance(connectome, dict) and connectome.get("enabled") and not connectome.get("nodes"):
        problems.append(f"{TRACTOGRAPHY}.tract_specific.connectome.nodes is required for a connectome")
    for workflow in (DWI, ANAT):
        coreg = _get(data, f"{workflow}.coregistration") or {}
        merged = {**(coreg.get("options") or {}), **coreg} if isinstance(coreg, dict) else {}
        if merged.get("application_mode") == "header" and merged.get("output_resolution", "anatomical") == "anatomical":
            problems.append(f"{workflow}.coregistration: application_mode header needs output_resolution native or dwi")
    if _get(data, f"{DWI}.distcorr.fallback") and _get(data, f"{DWI}.distcorr.method") not in {"topup", "topup+drbuddi"}:
        problems.append(f"{DWI}.distcorr.fallback only applies when the method is topup or topup+drbuddi")
    return problems


def value_problems(data):
    """Configured values that do not fit their documented type or choices, and conflicting settings."""
    problems = []
    for control in CONTROLS:
        if control.kind == "plan":
            continue
        for path in (control.path, *control.aliases):
            value = _get(data, path)
            if value is not None and (problem := _value_problem(control, value)):
                problems.append(f"{path}: {problem}")
    return problems + _combination_problems(data)


def unknown_note(text):
    """Notes on keys the option reference does not list and on values to check, or an empty string."""
    try:
        data = parse_document(text)
        unknown, problems = unknown_keys(data), value_problems(data)
    except (ValueError, TypeError, AttributeError, yaml.YAMLError):
        return ""
    note = ""
    if problems:
        note += " Check these values: " + "; ".join(problems) + "."
    if unknown:
        note += (" Not in the option reference, so the pipeline may ignore them (check the spelling): "
                 + ", ".join(unknown) + ".")
    return note


def builder_layout():
    from dash import dcc, html

    def widget(field):
        component_id = _control_id(field)
        nested = " yaml-sub" if field.path in SHOW_WHEN else ""
        if field.kind == "check":
            return html.Div(dcc.Checklist([{"label": field.label, "value": "enabled"}], [], id=component_id,
                                          className="choices"),
                            className=f"yaml-field{nested} yr-{ROW_INDEX[field.path]}")
        if field.kind in {"plan", "select", "boolean"}:
            options = {
                "plan": PIPELINES, "select": list(field.options), "boolean": {"true": "Yes", "false": "No"},
            }[field.kind]
            placeholder = "Select pipelines" if field.kind == "plan" else (field.placeholder or "Use pipeline default")
            component = dcc.Dropdown(options, id=component_id, multi=field.kind == "plan", placeholder=placeholder)
        else:
            numeric = field.kind in {"integer", "number"}
            minimum = field.minimum if field.minimum is not None else (1 if field.kind == "integer" else None)
            hint = field.placeholder or ("YAML value, e.g. [1.5, 1.5, 1.5]" if field.kind == "yaml" else None)
            component = dcc.Input(id=component_id, debounce=True, type="number" if numeric else "text",
                                  min=minimum, max=field.maximum, placeholder=hint,
                                  step=1 if field.kind == "integer" else "any" if numeric else None)
        children = [html.Label(field.label, htmlFor=_dom_id(component_id), title=field.description or None), component]
        if field.kind == "plan":
            children.extend([
                html.Label("Reorder workflow", htmlFor="yaml-order-item"),
                dcc.Dropdown(id="yaml-order-item", placeholder="Select a workflow to move"),
                html.Button("Move up", id="yaml-move-up", disabled=True),
                html.Button("Move down", id="yaml-move-down", disabled=True),
            ])
        return html.Div(children, className=f"yaml-field{nested} yr-{ROW_INDEX[field.path]}")

    def item(entry, number):
        if not isinstance(entry, MoreSettings):
            return widget(entry)
        return html.Details([html.Summary(entry.label), *(widget(control) for control in entry.controls)],
                            id=f"yaml-more-{number}", className=f"yaml-more ym-{number}")

    more_number = iter(range(10_000))
    return [
        html.Section([
            html.H2("Build a pipeline YAML"),
            dcc.Input(id="yaml-source", placeholder="/path/to/existing.yaml", debounce=True),
            html.Button("Open YAML", id="yaml-open"),
            html.Button("Read settings from editor", id="yaml-read"),
            *[html.Details([html.Summary(title), html.P(GUIDANCE[title]) if title in GUIDANCE else None,
                           *(item(entry, next(more_number)) if isinstance(entry, MoreSettings) else item(entry, None)
                             for entry in entries)],
                           open=title in {"Study and resources", "Brain masking"},
                           id=f"yaml-group-{number}", className=f"yg-{number}")
              for number, (title, entries) in enumerate(FORM.items())],
            html.Button("Apply selections", id="yaml-apply", className="primary"),
        ], id="yaml-form", className="yaml-form"),
        html.Section([
            html.H2("YAML editor"),
            html.P("Edit any supported settings here. Applying form selections rewrites YAML formatting and comments; "
                   "the original file stays intact."),
            dcc.Textarea(id="yaml-editor", value=STARTER, spellCheck=False, className="yaml-source"),
            html.Details([
                html.Summary("All settings for a step"),
                html.P("Every step accepts more settings than the form shows, including options passed to "
                       "FSL, MRtrix, ANTs, DIPY, dmipy and TORTOISE. Choose a step to list all of them. "
                       "Load its current settings, or insert the full list as comments and uncomment what you "
                       "need. Apply step settings merges the changes into the main YAML."),
                html.Label("Processing step", htmlFor="yaml-step"),
                dcc.Dropdown(STEP_SETTINGS, id="yaml-step", placeholder="Select a processing step"),
                html.Div(id="yaml-step-reference", className="yaml-reference"),
                html.Button("Load step settings", id="yaml-step-load"),
                html.Button("Insert all settings as comments", id="yaml-step-template"),
                dcc.Textarea(id="yaml-step-editor", spellCheck=False, className="yaml-source", style={"height": "180px"}),
                html.Button("Apply step settings", id="yaml-step-apply"),
                html.Div(id="yaml-step-info", role="status", className="note"),
            ]),
            html.Details([
                html.Summary("Review changes"),
                html.Div(id="yaml-diff-status", className="note", role="status"),
                html.Pre(id="yaml-diff", className="yaml-diff", hidden=True),
            ]),
            html.Button("Validate", id="yaml-validate"),
            html.Button("Check selected session", id="yaml-check-session"),
            html.Div(id="yaml-session-info", role="status", className="note"),
            html.Button("Download YAML", id="yaml-download"),
            dcc.Download(id="yaml-file"),
            html.Label("Save a new file for a Workbench run", htmlFor="yaml-destination"),
            dcc.Input(id="yaml-destination", placeholder="/path/to/new-pipeline.yaml", debounce=True),
            html.Button("Save copy and use in Pipeline", id="yaml-save", className="primary"),
            dcc.Store(id="yaml-snapshot"),
            dcc.Store(id="yaml-original", data=STARTER),
            dcc.Store(id="yaml-saved-run"),
            html.Div(id="yaml-info", role="status", className="note"),
        ]),
    ]


def _changes(current, values):
    """Only the form values that differ: each update costs the browser time, so skip the unchanged ones."""
    from dash import no_update

    return [no_update if old == new and type(old) is type(new) else new
            for old, new in zip(current, values, strict=True)]


def builder_css():
    """Rules that hide a form row, section or "More" block when the form carries its hide class."""
    rules = [f".hyr-{index} .yr-{index}" for index in range(len(CONTROLS))]
    rules += [f".hyg-{index} .yg-{index}" for index in range(len(FORM))]
    rules += [f".hym-{index} .ym-{index}" for index in range(sum(
        isinstance(entry, MoreSettings) for entries in FORM.values() for entry in entries))]
    return ",".join(rules) + "{display:none}\n"


def register_builder(app, parse_selection):
    from dash import ALL, Input, Output, State, ctx, dcc, html, no_update
    from nibabel.filebasedimages import ImageFileError

    values_in = {"type": "yaml-control", "index": ALL}
    actions = ["yaml-open", "yaml-read", "yaml-apply", "yaml-validate", "yaml-download", "yaml-save"]
    actions += ["yaml-move-up", "yaml-move-down", "yaml-step-apply"]
    plan_index = next(index for index, item in enumerate(CONTROLS) if item.kind == "plan")
    group_members, more_members, start = [], [], 0
    for entries in FORM.values():
        members = []
        for entry in entries:
            size = len(entry.controls) if isinstance(entry, MoreSettings) else 1
            if isinstance(entry, MoreSettings):
                more_members.append(list(range(start, start + size)))
            members.extend(range(start, start + size))
            start += size
        group_members.append(members)

    # Show only the settings that apply to the current choices (runs in the browser).
    app.clientside_callback(
        """function(values) {
            const rules = RULES, groups = GROUPS;
            const plan = values[PLAN] || [];
            const shown = [];
            const matches = (index, accepted) => {
                const value = values[index];
                if (rules[index].check) {
                    const checked = Array.isArray(value) && value.includes("enabled");
                    return accepted.some(item => Array.isArray(item) ? (item.length === 0 ? !checked : checked) : checked === (item === "enabled"));
                }
                return accepted.some(item => item === null ? (value === null || value === undefined || value === "") : item === value);
            };
            rules.forEach((rule, index) => {
                let visible = !rule.pipelines || !plan.length || rule.pipelines.some(item => plan.includes(item));
                for (const clause of rule.when) {
                    visible = visible && clause.some(([dep, accepted]) => shown[dep] && matches(dep, accepted));
                }
                shown.push(visible);
            });
            // One class list on the form hides rows (see builder_css): a single update keeps the browser fast.
            const hidden = ["yaml-form"];
            shown.forEach((visible, index) => visible || hidden.push(`hyr-${index}`));
            groups.forEach((members, index) => members.some(item => shown[item]) || hidden.push(`hyg-${index}`));
            MORE.forEach((members, index) => members.some(item => shown[item]) || hidden.push(`hym-${index}`));
            return hidden.join(" ");
        }""".replace("RULES", json.dumps(visibility_rules())).replace("GROUPS", json.dumps(group_members))
           .replace("MORE", json.dumps(more_members)).replace("PLAN", str(plan_index)),
        Output("yaml-form", "className"),
        Input(values_in, "value"),
    )

    @app.callback(Output("yaml-session-info", "children"), Input("yaml-check-session", "n_clicks"),
                  State("selection", "value"), State("yaml-editor", "value"), State("yaml-snapshot", "data"),
                  State(values_in, "value"), prevent_initial_call=True)
    def check_session(_, selection, document, snapshot, current):
        try:
            subject, session = parse_selection(selection)
            draft = apply_controls(document, snapshot or current, current)
            config, plan = validate_document(draft)
            messages = check_session_inputs(config, plan, subject, session)
        except (OSError, ValueError, TypeError, AttributeError, ImageFileError, yaml.YAMLError, ConfigurationError) as exc:
            return str(exc)
        return html.Ul([html.Li(message) for message in messages])

    @app.callback(Output("yaml-order-item", "options"), Output("yaml-move-up", "disabled"),
                  Output("yaml-move-down", "disabled"), Input(_control_id(CONTROLS[plan_index]), "value"),
                  Input("yaml-order-item", "value"))
    def order_controls(plan, item):
        plan = plan or []
        index = plan.index(item) if item in plan else -1
        return [{"value": key, "label": PIPELINES[key]} for key in plan], index <= 0, not 0 <= index < len(plan) - 1

    @app.callback(Output("yaml-diff-status", "children"), Output("yaml-diff", "children"),
                  Output("yaml-diff", "hidden"), Input("yaml-original", "data"),
                  Input("yaml-editor", "value"), Input("yaml-snapshot", "data"),
                  Input(values_in, "value"))
    def review(original, document, snapshot, current):
        try:
            draft = apply_controls(document, snapshot or current, current)
            lines = settings_diff(original, draft)
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            return f"Correct the YAML to review changes. {exc}", [], True
        if not lines:
            return "No settings have changed.", [], True
        message = "Includes unapplied form selections." if draft != document else "Comparing with the starting YAML."
        markup = [html.Span(line + "\n", className=(
            "diff-add" if line.startswith("+") else "diff-remove" if line.startswith("-") else ""
        )) for line in lines]
        return message, markup, False

    @app.callback(Output("yaml-step-reference", "children"), Input("yaml-step", "value"))
    def show_reference(path):
        rows = step_options(path) if path else []
        if not rows:
            return [] if not path else html.P("No documented settings for this step.", className="note")
        return [
            html.P(f"{len(rows)} documented settings · full list in the Pipeline Option Reference.", className="note"),
            html.Table([
                html.Thead(html.Tr([html.Th(name) for name in ("Setting", "Type", "Default", "Description")])),
                html.Tbody([html.Tr([html.Td(html.Code(key.replace("*", "<name>"))), html.Td(option.type),
                                     html.Td(plain(option.default)), html.Td(plain(option.description))])
                            for key, option in rows]),
            ]),
        ]

    @app.callback(Output("yaml-step-editor", "value"), Output("yaml-step-editor", "placeholder"),
                  Output("yaml-step-info", "children"),
                  Input("yaml-step-load", "n_clicks"), Input("yaml-step", "value"),
                  Input("yaml-step-template", "n_clicks"), State("yaml-step-editor", "value"),
                  State("yaml-editor", "value"), State("yaml-snapshot", "data"),
                  State(values_in, "value"), prevent_initial_call=True)
    def load_step(_, path, _template, fragment, document, snapshot, current):
        example = STEP_EXAMPLES.get(path, "Enter a YAML mapping for this step.")
        if ctx.triggered_id == "yaml-step":
            return "", example, ""
        if ctx.triggered_id == "yaml-step-template":
            if not path:
                return no_update, example, "Choose a processing step first."
            template = step_template(path)
            text = f"{fragment.rstrip()}\n\n{template}" if (fragment or "").strip() else template
            return text, example, "Uncomment the settings you need, then choose Apply step settings."
        try:
            draft = apply_controls(document, snapshot or current, current)
            settings = step_settings(draft, path)
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            return no_update, example, str(exc)
        return yaml.safe_dump(settings, sort_keys=False, allow_unicode=True) if settings else "", example, ""

    @app.callback(
        Output("yaml-editor", "value"), Output("yaml-snapshot", "data"), Output("yaml-info", "children"),
        Output("yaml-file", "data"), Output("yaml-saved-run", "data"),
        Output(values_in, "value"),
        Output("yaml-original", "data"),
        *(Input(action, "n_clicks") for action in actions),
        State("yaml-source", "value"), State("yaml-destination", "value"), State("yaml-editor", "value"),
        State("yaml-snapshot", "data"), State(values_in, "value"),
        State("yaml-order-item", "value"), State("yaml-step", "value"), State("yaml-step-editor", "value"),
    )
    def edit(*args):
        source, destination, document, snapshot, current, order_item, step, fragment = args[len(actions):]
        action = ctx.triggered_id
        unchanged = [no_update] * len(CONTROLS)  # a wildcard output needs one entry per setting
        try:
            if action in {"yaml-move-up", "yaml-move-down"}:
                direction = -1 if action == "yaml-move-up" else 1
                moved = list(unchanged)
                moved[plan_index] = move_pipeline(current[plan_index], order_item, direction)
                return no_update, no_update, "Workflow order updated in the form.", no_update, no_update, moved, no_update
            if action in {None, "yaml-open", "yaml-read"}:
                if action == "yaml-open":
                    if not source:
                        raise ValueError("Enter the path to an existing YAML file.")
                    document = Path(source).expanduser().read_text(encoding="utf-8")
                try:
                    values = control_values(document)
                except (ValueError, TypeError, yaml.YAMLError, ConfigurationError) as exc:
                    return document, no_update, f"Edit the YAML before loading form settings. {exc}", no_update, no_update, unchanged, no_update
                original = document if action == "yaml-open" else no_update
                message = "Form selections loaded from YAML." + unknown_note(document)
                return document, values, message, no_update, no_update, _changes(current, values), original
            document = apply_controls(document, snapshot or current, current)
            if action == "yaml-step-apply":
                document = apply_step_settings(document, step, fragment)
                values = control_values(document)
                return (document, values, f"Applied {STEP_SETTINGS[step]} settings.", no_update, no_update,
                        _changes(current, values), no_update)
            if action == "yaml-apply":
                return document, current, "Selections applied to the editor.", no_update, no_update, unchanged, no_update
            config, plan = validate_document(document)
            message = ("Configuration checks passed. Pipeline order: " + " → ".join(PIPELINES[item] for item in plan)
                       + unknown_note(document))
            if action == "yaml-download":
                return document, current, message, dcc.send_string(document, "qneuro-pipeline.yaml"), no_update, unchanged, no_update
            if action == "yaml-save":
                saved = save_document(document, destination)
                paths = {key: str(config.get(key) or "") for key in ("bids_dir", "output_dir", "work_dir", "models_dir")}
                return document, current, f"Saved {saved}.", no_update, {"path": str(saved), **paths}, unchanged, no_update
            return document, current, message, no_update, no_update, unchanged, no_update
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError, ConfigurationError) as exc:
            notes = unknown_note(document) if action == "yaml-validate" else ""
            return no_update, no_update, str(exc) + notes, no_update, no_update, unchanged, no_update
