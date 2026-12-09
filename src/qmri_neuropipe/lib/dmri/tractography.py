"""
Tractography and Bundle Segmentation Module.

This module provides processing steps for tractography (TractSeg, PyAFQ).
"""

from pathlib import Path
from typing import Any, Union
import csv
import json
import re
import shutil

import numpy as np
import nibabel as nib

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.utils import staged_output
from ...interfaces import mrtrix, tractseg
from ...io.bids import build_bids_name
from .tract_endpoints import orient_profile_bundle


def _path(value):
    """Return a filesystem path from pipeline image objects or path values."""
    if value is None:
        return None
    return Path(getattr(value, "img", value))


def _first(values):
    """Return the first item from an optional sequence."""
    return values[0] if values else None


def _spatial_grids_match(first: Path, second: Path) -> bool:
    first_img, second_img = nib.load(str(first)), nib.load(str(second))
    return first_img.shape[:3] == second_img.shape[:3] and np.allclose(
        first_img.affine, second_img.affine, atol=1e-3
    )


def _sanitize_five_tt_fractions(path: Path) -> int:
    """Clamp only numerical interpolation round-off near the physical PVE range."""
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj)
    tolerance = 1e-5
    roundoff = ((data < 0.0) & (data >= -tolerance)) | (
        (data > 1.0) & (data <= 1.0 + tolerance)
    )
    corrected = np.count_nonzero(roundoff)
    if not corrected:
        return 0

    clipped = np.array(data, dtype=np.float32, copy=True)
    clipped[roundoff] = np.clip(clipped[roundoff], 0.0, 1.0)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    nib.Nifti1Image(clipped, image.affine, header).to_filename(str(path))
    return int(corrected)


def _tck_streamline_count(path: Path) -> int:
    """Read the declared streamline count from an MRtrix TCK header."""
    with Path(path).open("rb") as stream:
        header = stream.read(65536).split(b"END\n", 1)[0].decode("utf-8", errors="replace")
    for line in header.splitlines():
        if line.lower().startswith("count:"):
            return int(line.split(":", 1)[1].strip())
    raise ValidationError(f"Could not determine streamline count from TCK header: {path}")


def _normalize_tdi(in_file: Path, out_file: Path, denominator: float) -> Path:
    """Divide a TDI by total streamline contribution while preserving its grid."""
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValidationError("TDI normalization requires a positive streamline contribution")
    image = nib.load(str(in_file))
    data = np.asanyarray(image.dataobj).astype(np.float32) / np.float32(denominator)
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    nib.Nifti1Image(data, image.affine, header).to_filename(str(out_file))
    return out_file


def _bids_label(value: Any) -> str:
    """Return a conservative alphanumeric BIDS entity label."""
    return re.sub(r"[^A-Za-z0-9]+", "", str(value)) or "unknown"


def _tract_entities(context: dict, *, desc: str) -> dict:
    image = context.get("current_image")
    entities = dict(getattr(image, "entities", {}) or {})
    entities = {
        key: value for key, value in entities.items()
        if key in {"sub", "ses", "task", "acq", "dir", "run"} and value is not None
    }
    entities["space"] = "dwi"
    entities["desc"] = _bids_label(desc)
    return entities


def _bids_path(output_dir: Path, context: dict, *, desc: str, suffix: str, extension: str) -> Path:
    return output_dir / build_bids_name(
        _tract_entities(context, desc=desc), suffix=suffix, extension=extension
    )


def _write_json_sidecar(path: Path, metadata: dict) -> Path:
    sidecar = path.with_suffix(".json")
    with sidecar.open("w") as stream:
        json.dump(metadata, stream, indent=2, default=str)
    return sidecar


class MRtrixAnatomicalConstraintsStep(BaseProcessingStep):
    """Prepare and validate ACT tissue and GMWMI seed images."""

    def __init__(self, config, logger, provenance, nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.nthreads = getattr(config, "n_cpus", nthreads)
        self.kwargs = kwargs

    def _has_header_anatomical_alignment(self, context: dict) -> bool:
        """Recognize live or cached header-only DWI-to-anatomical alignment."""
        spatial_transform = context.get("spatial_transform") or {}
        if spatial_transform.get("application_mode") == "header":
            return True

        coreg = self.config.get("dmri.preprocessing.coregistration", {}) or {}
        options = coreg.get("options", {}) or {}
        application_mode = options.get(
            "application_mode", coreg.get("application_mode", "resample")
        )
        return bool(coreg.get("enabled", False)) and str(application_mode).lower() == "header"

    def run(self, context: dict, output_dir: Path, mask=None, force=False, **kwargs):
        act_cfg = dict(self.kwargs)
        out_dir = output_dir / "MRtrix" / "ACT"
        out_dir.mkdir(parents=True, exist_ok=True)
        existing = act_cfg.pop("five_tt", None) or context.get("5tt")
        five_tt = _path(existing)
        if five_tt and not five_tt.exists():
            raise ValidationError(f"Configured ACT 5TT image does not exist: {five_tt}")
        if five_tt:
            bids_five_tt = _bids_path(
                out_dir, context, desc="act5tt", suffix="probseg", extension=".nii.gz"
            )
            if five_tt.resolve() != bids_five_tt.resolve() and (force or not bids_five_tt.exists()):
                shutil.copyfile(five_tt, bids_five_tt)
            five_tt = bids_five_tt
        else:
            anatomical_source = str(
                act_cfg.pop("anatomical_source", act_cfg.pop("t1w_source", "t1w"))
            ).lower()
            supersynth_cfg = dict(act_cfg.pop("supersynth", {}) or {})
            supersynth_anatomical = None
            supersynth_from_dwi = False
            if anatomical_source in {"supersynth", "syntht1w", "synthetic_t1w"}:
                from ..anat.super_synth import ensure_supersynth_t1w

                supersynth_input = str(supersynth_cfg.get("input", "auto")).lower()
                supersynth_from_dwi = supersynth_input in {
                    "dwi", "b0", "diffusion", "mean_b0"
                }
                supersynth_anatomical = ensure_supersynth_t1w(
                    context,
                    out_dir,
                    self.config,
                    self.logger,
                    input_preference=supersynth_input,
                    mode=supersynth_cfg.get("mode"),
                    device=supersynth_cfg.get("device"),
                    sharpen_synths=supersynth_cfg.get("sharpen_synths"),
                    b0_threshold=supersynth_cfg.get("b0_threshold", 50.0),
                    reuse_context_outputs=False,
                    force=force,
                    subdir="supersynth_5tt",
                )
            anatomical = (
                act_cfg.pop("anatomical", None)
                or supersynth_anatomical
                or context.get("preprocessed_anat_coreg")
                or context.get("preprocessed_t1w")
                or _first(context.get("t1w_files"))
            )
            if anatomical_source in {"supersynth", "syntht1w", "synthetic_t1w"} and not supersynth_anatomical:
                raise ValidationError(
                    "ACT requested a SuperSynth T1w, but no usable SuperSynth input was available"
                )
            if not anatomical:
                raise ValidationError(
                    "ACT requires an existing five_tt image or an anatomical T1w image"
                )
            five_tt = _bids_path(out_dir, context, desc="act5tt", suffix="probseg", extension=".nii.gz")
            reference = _path(context.get("current_image"))
            if force or not five_tt.exists():
                five_tt_options = dict(act_cfg.pop("options", {}) or {})
                if anatomical_source in {"supersynth", "syntht1w", "synthetic_t1w"}:
                    five_tt_options.setdefault("premasked", True)
                anatomical_five_tt = _bids_path(
                    out_dir, context, desc="act5ttAnat", suffix="probseg", extension=".nii.gz"
                )
                mrtrix.five_tt_gen(
                    act_cfg.pop("algorithm", "fsl"), _path(anatomical), anatomical_five_tt,
                    options=five_tt_options, nthreads=self.nthreads, force=force,
                )
                if reference and reference.exists() and not _spatial_grids_match(
                    anatomical_five_tt, reference
                ):
                    if not (
                        supersynth_from_dwi
                        or self._has_header_anatomical_alignment(context)
                    ):
                        raise ValidationError(
                            "The anatomical T1w and diffusion image use different grids, but "
                            "no header-based anatomical-to-diffusion alignment is available "
                            "for ACT"
                        )
                    self.logger.info("Resampling anatomical 5TT image onto the diffusion grid")
                    mrtrix.mrtransform(
                        anatomical_five_tt,
                        five_tt,
                        template=reference,
                        interp="linear",
                        datatype="float32",
                        nthreads=self.nthreads,
                        force=True,
                    )
                elif anatomical_five_tt.resolve() != five_tt.resolve():
                    shutil.copyfile(anatomical_five_tt, five_tt)
        corrected_fractions = _sanitize_five_tt_fractions(five_tt)
        if corrected_fractions:
            self.logger.info(
                "Clamped %d interpolated 5TT partial-volume value(s) to [0, 1]",
                corrected_fractions,
            )
        if act_cfg.pop("validate", True):
            mrtrix.five_tt_check(five_tt, nthreads=self.nthreads)
        reference = _path(context.get("current_image"))
        if reference and reference.exists():
            if not _spatial_grids_match(five_tt, reference):
                raise ValidationError(
                    "ACT 5TT image is not on the diffusion grid; supply a DWI-space "
                    "five_tt image or a DWI-coregistered anatomical image"
                )
        gmwmi = _bids_path(out_dir, context, desc="gmwmi", suffix="mask", extension=".nii.gz")
        mrtrix.five_tt_to_gmwmi(five_tt, gmwmi, force=force)
        tract = context.setdefault("tractography", {})
        tract["act_5tt"] = five_tt
        tract["gmwmi_seed"] = gmwmi
        return context


class MRtrixTractographyStep(BaseProcessingStep):
    """Generate an MRtrix whole-brain tractogram and optionally apply SIFT."""

    def __init__(self, config, logger, provenance, nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.nthreads = getattr(config, "n_cpus", nthreads)
        self.kwargs = kwargs

    @staticmethod
    def _tracking_image(context, algorithm):
        if algorithm.lower().startswith("tensor"):
            dti = context.get("modeling_results", {}).get("DTI", {})
            return dti.get("tensor_mrtrix") or dti.get("tensorMRTRIX") or dti.get("tensor")
        csd = context.get("modeling_results", {}).get("CSD", {})
        return csd.get("wmFOD") or csd.get("FOD") or csd.get("fod")

    def run(self, context: dict, output_dir: Path, mask=None, force=False, **kwargs):
        cfg = dict(self.kwargs)
        tdi_cfg = cfg.pop("tdi", {}) or {}
        out_dir = output_dir / "MRtrix" / "tractography"
        out_dir.mkdir(parents=True, exist_ok=True)
        algorithm = cfg.pop("algorithm", "iFOD2")
        tracking_image = cfg.pop("input", None) or self._tracking_image(context, algorithm)
        if not tracking_image:
            requirement = "MRtrix tensor" if algorithm.lower().startswith("tensor") else "CSD FOD"
            raise ValidationError(f"MRtrix tractography requires a {requirement} image")
        act_cfg = cfg.pop("act", {})
        act_enabled = bool(act_cfg.get("enabled", False)) if isinstance(act_cfg, dict) else bool(act_cfg)
        tract_ctx = context.setdefault("tractography", {})
        act = tract_ctx.get("act_5tt") if act_enabled else None
        if act_enabled and not act:
            raise ValidationError("ACT was enabled but no validated 5TT image is available")
        seed_gmwmi = tract_ctx.get("gmwmi_seed") if act_enabled and act_cfg.get("seed_gmwmi", True) else None
        options = dict(cfg.pop("options", {}))
        for key in ("cutoff", "minlength", "maxlength", "step", "angle", "seeds"):
            if key in cfg:
                options[key] = cfg.pop(key)
        if act_enabled:
            if act_cfg.get("backtrack", True):
                options["backtrack"] = True
            if act_cfg.get("crop_at_gmwmi", True):
                options["crop_at_gmwmi"] = True
        tracks = _bids_path(
            out_dir, context, desc=f"wholebrain{algorithm}", suffix="tractography", extension=".tck"
        )
        select = int(cfg.pop("select", cfg.pop("n_streamlines", 10_000_000)))
        mrtrix.tckgen(
            _path(tracking_image), tracks, algorithm=algorithm,
            select=select,
            act=_path(act), seed_gmwmi=_path(seed_gmwmi),
            seed_image=_path(cfg.pop("seed_image", None)), mask=_path(mask),
            include=map(Path, cfg.pop("include", [])), exclude=map(Path, cfg.pop("exclude", [])),
            options=options, nthreads=self.nthreads, force=force,
        )
        tract_ctx.update({"whole_brain": tracks, "algorithm": algorithm, "input": _path(tracking_image)})
        _write_json_sidecar(tracks, {
            "Sources": [str(_path(tracking_image))],
            "TrackingSoftware": "MRtrix3",
            "TrackingAlgorithm": algorithm,
            "NumberOfStreamlinesRequested": select,
            "AnatomicallyConstrainedTractography": act_enabled,
            "FiveTissueTypeImage": str(act) if act else None,
            "CoordinateSystem": "dwi",
        })
        filtering = cfg.pop("filtering", {}) or {}
        method = str(filtering.get("method", "none")).lower()
        if method == "sift2":
            weights = _bids_path(out_dir, context, desc="sift2", suffix="weights", extension=".tsv")
            mrtrix.tcksift2(tracks, _path(tracking_image), weights, act=_path(act),
                           options=filtering.get("options"), nthreads=self.nthreads, force=force)
            tract_ctx["sift2_weights"] = weights
        elif method == "sift":
            filtered = _bids_path(
                out_dir, context, desc=f"wholebrain{algorithm}SIFT", suffix="tractography", extension=".tck"
            )
            mrtrix.tcksift(tracks, _path(tracking_image), filtered, act=_path(act),
                          term_number=filtering.get("term_number"), options=filtering.get("options"),
                          nthreads=self.nthreads, force=force)
            tract_ctx["unfiltered"] = tracks
            tract_ctx["whole_brain"] = filtered
            _write_json_sidecar(filtered, {
                "Sources": [str(tracks)], "TrackingSoftware": "MRtrix3",
                "TrackingAlgorithm": algorithm, "FilteringMethod": "SIFT",
                "CoordinateSystem": "dwi",
            })
        elif method not in {"none", "false", ""}:
            raise ValidationError("tractography filtering method must be none, sift, or sift2")

        if isinstance(tdi_cfg, bool):
            tdi_cfg = {"enabled": tdi_cfg}
        if tdi_cfg.get("enabled", False):
            map_tracks = Path(tract_ctx["whole_brain"])
            use_weights = bool(tdi_cfg.get("use_sift2_weights", True))
            map_weights = tract_ctx.get("sift2_weights") if use_weights else None
            tdi = _bids_path(
                out_dir, context, desc="wholebrain", suffix="TDI", extension=".nii.gz"
            )
            map_options = dict(tdi_cfg.get("options", {}) or {})
            map_options.setdefault("contrast", "tdi")
            mrtrix.tckmap(
                map_tracks,
                tdi,
                template=_path(context.get("current_image")),
                weights=_path(map_weights),
                options=map_options,
                nthreads=self.nthreads,
                force=force,
            )
            tract_ctx["tdi"] = tdi
            _write_json_sidecar(tdi, {
                "Sources": [str(map_tracks)],
                "MapType": "TrackDensityImage",
                "Normalization": "none",
                "SIFT2Weights": str(map_weights) if map_weights else None,
            })

            if tdi_cfg.get("normalize", False):
                if map_weights:
                    denominator = float(np.sum(np.loadtxt(str(map_weights), ndmin=1)))
                    normalization = "sum_of_sift2_weights"
                else:
                    denominator = float(_tck_streamline_count(map_tracks))
                    normalization = "streamline_count"
                normalized_tdi = _bids_path(
                    out_dir, context, desc="wholebrainNormalized", suffix="TDI", extension=".nii.gz"
                )
                if force or not normalized_tdi.exists():
                    _normalize_tdi(tdi, normalized_tdi, denominator)
                tract_ctx["tdi_normalized"] = normalized_tdi
                _write_json_sidecar(normalized_tdi, {
                    "Sources": [str(tdi)],
                    "MapType": "NormalizedTrackDensityImage",
                    "Normalization": normalization,
                    "NormalizationDenominator": denominator,
                })
        return context


class TractSpecificAnalysisStep(BaseProcessingStep):
    """Extract configured bundles and perform streamline-based tractometry."""

    def __init__(self, config, logger, provenance, nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.nthreads = getattr(config, "n_cpus", nthreads)
        self.kwargs = kwargs

    @staticmethod
    def _metric_maps(context, requested):
        results = context.get("modeling_results", {})
        resolved = {}
        for item in requested or []:
            if isinstance(item, dict):
                name, value = next(iter(item.items()))
                resolved[name] = _path(value)
                continue
            token = str(item)
            if "." in token:
                model, metric = token.split(".", 1)
                value = results.get(model, {}).get(metric)
            else:
                value = next((maps[token] for maps in results.values() if token in maps), None)
            if value:
                resolved[token] = _path(value)
        return resolved

    @staticmethod
    def _tractseg_mask(context, name):
        source = context.get("segmentations", {}).get("TractSeg")
        if not source:
            return None
        source = Path(source)
        candidates = [source / f"{name}.nii.gz", source / f"{name}.nii"]
        return next((p for p in candidates if p.exists()), None)

    def run(self, context: dict, output_dir: Path, mask=None, force=False, **kwargs):
        cfg = dict(self.kwargs)
        tract_ctx = context.setdefault("tractography", {})
        whole_brain = _path(tract_ctx.get("whole_brain"))
        if not whole_brain:
            raise ValidationError("Tract-specific analysis requires a whole-brain tractogram")
        out_dir = output_dir / "MRtrix" / "tract_specific"
        bundle_dir, sample_dir = out_dir / "bundles", out_dir / "samples"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        sample_dir.mkdir(parents=True, exist_ok=True)
        bundles = {}
        endpoint_specs = {}
        for definition in cfg.pop("bundles", []):
            if isinstance(definition, str):
                definition = {"name": definition, "source": "tractseg"}
            name = definition["name"]
            if "profile_endpoints" in definition:
                endpoint_specs[name] = definition["profile_endpoints"]
            include = [Path(p) for p in definition.get("include", [])]
            if definition.get("source", "roi").lower() == "tractseg":
                tractseg_mask = self._tractseg_mask(context, name)
                if not tractseg_mask:
                    raise ValidationError(f"TractSeg mask not found for requested bundle: {name}")
                include.append(tractseg_mask)
            bundle = _bids_path(
                bundle_dir, context, desc=name, suffix="tractography", extension=".tck"
            )
            mrtrix.tckedit(whole_brain, bundle, include=include,
                           exclude=map(Path, definition.get("exclude", [])),
                           ends_only=definition.get("ends_only", False),
                           options=definition.get("options"), nthreads=self.nthreads, force=force)
            bundles[name] = bundle
            _write_json_sidecar(bundle, {
                "Sources": [str(whole_brain)], "TrackingSoftware": "MRtrix3",
                "BundleName": name, "ExtractionSource": definition.get("source", "roi"),
                "CoordinateSystem": "dwi",
            })
        tract_ctx["bundles"] = bundles
        metrics = self._metric_maps(context, cfg.pop("metrics", []))
        rows = []
        samples = {}
        statistic = cfg.pop("streamline_statistic", "mean")
        profiles = cfg.pop("profiles", {}) or {}
        profile_rows = {False: [], True: []}
        orientation = {}
        for bundle_name, bundle in bundles.items():
            samples[bundle_name] = {}
            profile_bundle = bundle
            oriented = bundle_name in endpoint_specs and profiles.get("enabled", False)
            if profiles.get("enabled", False):
                profile_source = bundle
                if oriented:
                    profile_source = _bids_path(
                        sample_dir, context, desc=f"{bundle_name}endpoints",
                        suffix="tractography", extension=".tck",
                    )
                    orientation[bundle_name] = orient_profile_bundle(
                        bundle, profile_source, endpoint_specs[bundle_name], _path(context.get("current_image")),
                    )
                descriptor = "alignedResampled" if oriented else "resampled"
                profile_bundle = _bids_path(
                    bundle_dir, context, desc=f"{bundle_name}{descriptor}",
                    suffix="tractography", extension=".tck",
                )
                mrtrix.tckresample(
                    profile_source, profile_bundle, num_points=int(profiles.get("nodes", 100)),
                    nthreads=self.nthreads, force=force or oriented,
                )
            if cfg.get("track_density", {}).get("enabled", False):
                tdi = _bids_path(out_dir, context, desc=bundle_name, suffix="tdi", extension=".nii.gz")
                mrtrix.tckmap(bundle, tdi, template=_path(context.get("current_image")),
                             options=cfg["track_density"].get("options"),
                             nthreads=self.nthreads, force=force)
                tract_ctx.setdefault("track_density_maps", {})[bundle_name] = tdi
            for metric_name, metric_path in metrics.items():
                sample_file = _bids_path(
                    sample_dir, context, desc=f"{bundle_name}{metric_name}",
                    suffix="samples", extension=".tsv",
                )
                mrtrix.tcksample(bundle, metric_path, sample_file, statistic_tck=statistic,
                                 nthreads=self.nthreads, force=force)
                samples[bundle_name][metric_name] = sample_file
                values = np.loadtxt(sample_file, ndmin=1)
                finite = values[np.isfinite(values)]
                if finite.size:
                    rows.append({"tract": bundle_name, "metric": metric_name,
                                 "n_streamlines": int(finite.size), "mean": float(np.mean(finite)),
                                 "median": float(np.median(finite)), "std": float(np.std(finite))})
                if profiles.get("enabled", False):
                    descriptor = "alignedProfile" if oriented else "profile"
                    profile_file = _bids_path(
                        sample_dir, context, desc=f"{bundle_name}{metric_name}{descriptor}",
                        suffix="samples", extension=".tsv",
                    )
                    mrtrix.tcksample(profile_bundle, metric_path, profile_file,
                                     nthreads=self.nthreads, force=force or oriented)
                    profile_values = np.loadtxt(profile_file, ndmin=2)
                    for node, node_values in enumerate(profile_values.T):
                        node_values = node_values[np.isfinite(node_values)]
                        if node_values.size:
                            profile_rows[bool(oriented)].append({
                                "tract": bundle_name, "metric": metric_name, "node": node,
                                "mean": float(np.mean(node_values)),
                                "median": float(np.median(node_values)),
                                "std": float(np.std(node_values)),
                            })
        tract_ctx["samples"] = samples
        if rows:
            stats_file = _bids_path(out_dir, context, desc="tractometry", suffix="stats", extension=".tsv")
            with stats_file.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)
            tract_ctx["statistics"] = stats_file
        for aligned, records in profile_rows.items():
            if not records:
                continue
            descriptor = "alongtractAligned" if aligned else "alongtract"
            profiles_file = _bids_path(
                out_dir, context, desc=descriptor, suffix="profiles", extension=".tsv"
            )
            with staged_output(profiles_file) as staged:
                with staged.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(records[0]), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(records)
            if aligned:
                _write_json_sidecar(profiles_file, {
                    "NodeCount": int(profiles.get("nodes", 100)), "EndpointOrientation": orientation,
                })
            tract_ctx["aligned_profiles" if aligned else "profiles"] = profiles_file
        connectome = cfg.pop("connectome", {}) or {}
        if connectome.get("enabled", False):
            nodes = _path(connectome.get("nodes"))
            if not nodes:
                raise ValidationError("Connectome generation requires a parcellation in connectome.nodes")
            matrix = _bids_path(out_dir, context, desc="connectome", suffix="connectivity", extension=".tsv")
            mrtrix.tck2connectome(
                whole_brain, nodes, matrix,
                weights=_path(tract_ctx.get("sift2_weights")) if connectome.get("use_sift2", True) else None,
                statistic=connectome.get("statistic", "sum"),
                symmetric=connectome.get("symmetric", True),
                zero_diagonal=connectome.get("zero_diagonal", True),
                options=connectome.get("options"), nthreads=self.nthreads, force=force,
            )
            tract_ctx.setdefault("connectomes", {})["default"] = matrix
        return context

class TractSegStep(BaseProcessingStep):
    """
    Step to run TractSeg bundle segmentation.
    
    Can run on:
    1. Peaks (generated via CSD -> sh2peaks)
    2. Input DWI (TractSeg handles preprocessing)
    
    If 'peaks' are not found in context, we generate them using MRtrix.
    """
    def __init__(self, config, logger, provenance, method='tractseg', nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.method = method # 'tractseg'
        self.nthreads = nthreads
        if hasattr(self.config, 'n_cpus'):
             self.nthreads = self.config.n_cpus
        elif isinstance(self.config, dict):
             self.nthreads = self.config.get('n_cpus', nthreads)
        self.kwargs = kwargs

    def run(self, context: dict | object, output_dir: Path, mask=None, **kwargs) -> dict | object:
        dwi = context if not isinstance(context, dict) else context.get('current_image')
        tractseg_out = output_dir / "TractSeg"
        tractseg_out.mkdir(parents=True, exist_ok=True)
        
        # Check logic for skip existing
        skip = hasattr(self.config, 'skip_existing') and self.config.skip_existing
        bundle_out_dir = tractseg_out / "bundle_masks"
        
        if skip and bundle_out_dir.exists() and any(bundle_out_dir.glob("*.nii.gz")):
             self.logger.info(f"Skipping TractSeg for {dwi.img.name} (Found existing bundles)")
             # Populate context
             # TractSeg outputs many files (one per bundle).
             # We store the directory path in context, or a list?
             # Probably directory path is cleaner for downstream Analysis step.
             
             context.setdefault('segmentations', {})['TractSeg'] = bundle_out_dir
             return context

        self.logger.info(f"Running TractSeg on {dwi.img.name}")
        
        # 1. Input Preparation: Peaks vs DWI
        # TractSeg works best with Peaks.
        # Check context for CSD peaks?
        input_file = None
        input_type = "peaks" 
        
        # Check if we have CSD output in context (e.g. from CSDFittingStep)
        # We need the SH coefficients (FOD) to convert to peaks.
        # usually stored in context['modeling_results']['CSD']['wmFOD'] or 'FOD'
        
        csd_results = context.get('modeling_results', {}).get('CSD', {})
        fod_path = csd_results.get('wmFOD') or csd_results.get('FOD')
        
        peaks_path = tractseg_out / "peaks.nii.gz"
        
        if fod_path and Path(fod_path).exists():
             self.logger.info(f"Using existing CSD FOD for peak generation: {fod_path}")
             # Generate peaks
             if not peaks_path.exists() or not skip:
                 mrtrix.sh2peaks(fod_path, peaks_path, nthreads=self.nthreads, force=True)
             input_file = peaks_path
        else:
             # Fallback: Let TractSeg handle DWI? Or generate CSD here?
             # TractSeg from DWI requires simplified preprocessing (DWI -> CSD -> Peaks).
             # It might be safer to let TractSeg do it if we trust its pipeline, 
             # OR we enforce our pipeline's CSD.
             # If we haven't run CSD step, we probably should pass DWI to TractSeg and let it run 'auto'.
             
             self.logger.info("No CSD FOD found in context. Passing DWI to TractSeg (will perform internal CSD Preprocessing).")
             input_file = dwi.img
             input_type = "dmri"
        
        # Prepare Mask
        if mask and hasattr(mask, 'img'):
             mask_path = mask.img
        else:
             mask_path = mask
             
        # Run TractSeg
        # Output type: bundle_masks (default). We might also want TOM/endings later?
        # For now, just bundles.
        
        # Extract extra args
        ts_kwargs = self.kwargs.copy()
        output_type = ts_kwargs.pop('output_type', 'tract_segmentation')
        
        # MNI Registration / Preprocess logic
        preprocess = ts_kwargs.pop('preprocess', True) # Default to True for "improved segmentation"
        bundle_names = ts_kwargs.pop('bundles', None) or ts_kwargs.pop('bundle_names', None)
        
        # --- Manual Registration Logic ---
        input_file_for_ts = input_file
        
        fwd_xfm = context.get('MNI_fwd_xfm')
        inv_xfm = context.get('MNI_inv_xfm')
        mni_ref = context.get('MNI_ref') or ts_kwargs.pop('mni_template', None)
        
        if preprocess and fwd_xfm and inv_xfm and mni_ref:
            self.logger.info("Performing manual MNI warping for TractSeg using pipeline transforms...")
            mni_peaks = tractseg_out / "peaks_mni.nii.gz"
            if not mni_peaks.exists() or not skip:
                self._apply_ants_warp(input_file, mni_peaks, fwd_xfm, mni_ref, interp='linear')
            
            input_file_for_ts = mni_peaks
            mni_out = tractseg_out / "mni"
            mni_out.mkdir(exist_ok=True)
            
            tractseg.run_tractseg(
                input_file=input_file_for_ts,
                output_dir=mni_out,
                input_type=input_type,
                output_type=output_type,
                brain_mask=None,
                nr_cpus=self.nthreads,
                preprocess=False,
                bundle_names=bundle_names,
                extra_args=ts_kwargs
            )
            
            mni_bundle_dir = mni_out / "bundle_masks"
            if mni_bundle_dir.exists():
                self.logger.info(f"Inverse warping bundles back to native space...")
                bundle_out_dir.mkdir(parents=True, exist_ok=True)
                for mni_bundle in mni_bundle_dir.glob("*.nii.gz"):
                    native_bundle = bundle_out_dir / mni_bundle.name
                    if not native_bundle.exists() or not skip:
                        self._apply_ants_warp(mni_bundle, native_bundle, inv_xfm, input_file, interp='nearestNeighbor')
                context.setdefault('segmentations', {})['TractSeg'] = bundle_out_dir
        else:
            if preprocess:
                self.logger.info("MNI transforms not found in context. Using TractSeg internal --preprocess.")
            tractseg.run_tractseg(
                input_file=input_file,
                output_dir=tractseg_out,
                input_type=input_type,
                output_type=output_type,
                brain_mask=mask_path,
                raw_diffusion=dwi.img if input_type == 'dmri' else None,
                bvals=dwi.bval,
                bvecs=dwi.bvec,
                nr_cpus=self.nthreads,
                preprocess=preprocess,
                bundle_names=bundle_names,
                extra_args=ts_kwargs
            )
            if (tractseg_out / output_type).exists():
                 context.setdefault('segmentations', {})['TractSeg'] = tractseg_out / output_type
            elif (tractseg_out / "bundle_masks").exists():
                 # Fallback for standard
                 context.setdefault('segmentations', {})['TractSeg'] = tractseg_out / "bundle_masks"
             
        # Optional: Tractometry
        # If requested via config?
        # For now, we just do segmentation.
        
        return context

    def _apply_ants_warp(self, in_path: Union[Path, str], out_path: Union[Path, str], transform_list: Union[list, str, Path], reference: Union[Path, str], interp: str = 'linear'):
        """Helper to apply ANTs warping."""
        try:
            import ants
            mov = ants.image_read(str(in_path))
            fix = ants.image_read(str(reference))
            
            # Determine image type
            # TractSeg peaks are 4D (9 volumes)
            # ANTs apply_transforms handles 4D if imagetype=3
            is_4d = mov.dimension == 4
            imagetype = 3 if is_4d else 0
            
            # Ensure transform_list is a list of strings
            if not isinstance(transform_list, (list, tuple)):
                transform_list = [transform_list]
            
            tx_list = [str(tx) for tx in transform_list]
            
            warped = ants.apply_transforms(
                fixed=fix,
                moving=mov,
                transformlist=tx_list,
                interpolator=interp,
                imagetype=imagetype
            )
            ants.image_write(warped, str(out_path))
        except ImportError:
            self.logger.error("ANTsPy not installed. Manual warping failed.")
            raise ProcessingError("Manual warping requires ANTsPy.")
        except Exception as e:
            self.logger.error(f"ANTs warping failed: {e}")
            raise ProcessingError(f"Warping failed: {e}")

class PyAFQStep(BaseProcessingStep):
    """
    Step to run PyAFQ / BabyAFQ fiber quantification.
    """
    def __init__(self, config, logger, provenance, method='pyafq', nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.method = method 
        self.nthreads = nthreads
        if hasattr(self.config, 'n_cpus'):
             self.nthreads = self.config.n_cpus
        elif isinstance(self.config, dict):
             self.nthreads = self.config.get('n_cpus', nthreads)
        self.kwargs = kwargs

    def run(self, context: dict | object, output_dir: Path, mask=None, **kwargs) -> dict | object:
        from ...interfaces import pyafq
        
        dwi = context if not isinstance(context, dict) else context.get('current_image')
        afq_out = output_dir / "PyAFQ"
        afq_out.mkdir(parents=True, exist_ok=True)
        
        # Output directory for AFQ (PyAFQ usually creates subfolders)
        # We can pass afq_out as the base.
        
        # Check logic for skip existing
        skip = hasattr(self.config, 'skip_existing') and self.config.skip_existing
        # AFQ usually creates 'bundles' folder
        bundles_dir = afq_out / "sub-01" / "ses-01" / "dwi" / "bundles" # Standard AFQ structure is strict?
        # Actually PyAFQ's structure depends on customization but usually follows BIDS derivatives.
        
        # Let's rely on interface wrapper returning output path or checking existence
        # For simple check:
        if skip and any(afq_out.glob("**/*.trk")): # Check for any track file
             self.logger.info(f"Skipping PyAFQ for {dwi.img.name} (Found existing outputs)")
             # Populate context
             context.setdefault('segmentations', {})['PyAFQ'] = afq_out
             return context

        self.logger.info(f"Running PyAFQ on {dwi.img.name}")
        
        # Prepare Mask
        if mask and hasattr(mask, 'img'):
             mask_path = mask.img
        else:
             mask_path = mask
             
        # Extract Config
        afq_kwargs = self.kwargs.copy()
        profile = afq_kwargs.pop('profile', 'default')
        
        # Clean kwargs of known non-AFQ args?
        
        try:
            out_p = pyafq.run_afq(
                dwi_file=dwi.img,
                bval_file=dwi.bval,
                bvec_file=dwi.bvec,
                output_dir=afq_out,
                brain_mask=mask_path,
                profile=profile,
                n_cpus=self.nthreads,
                **afq_kwargs
            )
            
            context.setdefault('segmentations', {})['PyAFQ'] = out_p
            
        except ImportError:
            self.logger.error("PyAFQ not installed. Skipping.")
        except Exception as e:
            self.logger.error(f"PyAFQ failed: {e}")
            if self.config.stop_on_error: raise e
            
        return context
