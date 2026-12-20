from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...core import BaseWorkflow, PipelineConfig, PipelineContext
from ...core.caching import reuse_if_exists, reuse_path_if_exists
from ...core.step_control import get_rerun_from_step, step_force_active, step_matches
from ...core.types import ImageFile
from ...core.utils import get_nifti_stem, publish_file
from ...interfaces.fsl import merge as fslmerge
from ...interfaces.relaxometry import (
    fit_despot1,
    fit_despot1_hifi,
    fit_despot2,
    fit_despot2_fm,
    fit_mcdespot,
)
from ...io.bids import (
    build_bids_name,
    ensure_model_map_description,
    entity_selection_label,
    get_entities_from_path,
    matches_entity_selection,
    normalize_entity_selection,
)
from ...lib.common.analysis import AtlasRegistrationStep, StatsExtractionStep
from ...lib.common.denoise import DenoisingStep
from ...lib.common.gibbs import GibbsUnringingStep
from ...lib.common.json_metadata import copy_json_with_metadata
from ...lib.common.mask import BrainMaskingStep
from ...lib.common.reorient import ReorientStep
from ...lib.common.tracking import TrackingStep
from ...lib.dmri.normalization import NormalizationStep
from ...lib.relax import motion_index as relax_motion_index
from ...lib.relax.b1 import B1MappingStep

# Import Steps
from ...lib.relax.motion import RelaxometryMotionCorrectionStep
from ...utils.relax_params import _extract_bids_param, generate_acq_params
from .relaxometry_config import (
    RelaxometryConfig as RelaxometryConfig,
)
from .relaxometry_config import (
    RelaxometryModelingConfig as RelaxometryModelingConfig,
)
from .relaxometry_config import (
    RelaxometryPreprocConfig as RelaxometryPreprocConfig,
)
from .relaxometry_config import (
    RelaxometryQCConfig as RelaxometryQCConfig,
)
from .relaxometry_config import (
    parse_relaxometry_config,
)


@dataclass(frozen=True)
class DespotSpec:
    """Construction policy for a downstream DESPOT-family fit."""

    name: str
    cfg_attr: str
    fit_fn: Callable[..., dict[str, Path]]
    default_algo: str
    extra_excludes: frozenset[str] = frozenset()
    include_spgr: bool = False
    supports_cuda: bool = False


DESPOT_SPECS = (
    DespotSpec(
        "DESPOT2",
        "despot2",
        fit_despot2,
        "lsq",
        extra_excludes=frozenset({"mcdespot"}),
    ),
    DespotSpec(
        "DESPOT2FM",
        "despot2fm",
        fit_despot2_fm,
        "src",
    ),
    DespotSpec(
        "mcDESPOT",
        "mcdespot",
        fit_mcdespot,
        "src",
        extra_excludes=frozenset({"cuda"}),
        include_spgr=True,
        supports_cuda=True,
    ),
)


class RelaxometryWorkflow(BaseWorkflow):
    """
    Pipeline for processing Relaxometry (DESPOT1/DESPOT2) data.
    """

    def __init__(self, config: PipelineConfig, logger: logging.Logger, provenance: dict,
                 relax_config: RelaxometryConfig | None = None):
        self.relax_config = relax_config or RelaxometryConfig()
        super().__init__(config, logger, provenance)
        self.modality = "Relaxometry"
        self._rerun_from_step: str | None = None
        self._force_from_step_active = False

    def _initialize_steps(self):
        preproc_cfg = self.relax_config.preprocessing
        norm_cfg = self.relax_config.normalization or {}
        analysis_cfg = self.relax_config.analysis or {}

        # 0. Reorientation
        if preproc_cfg.reorient.get("enabled", False):
            self.add_step(ReorientStep(self.config, self.logger, self.provenance))

        # 1. Denoising
        den_cfg = preproc_cfg.denoising
        if den_cfg.get("enabled", False):
            den_params = dict(den_cfg.get("parameters", {}) or {})

            def denoise_option(name, default):
                return den_params.get(name, den_cfg.get(name, default))

            self.add_step(
                DenoisingStep(
                    self.config,
                    self.logger,
                    self.provenance,
                    method=den_cfg.get("method", "mrtrix"),
                    patch_radius=denoise_option("patch_radius", 2),
                    block_radius=denoise_option("block_radius", 5),
                    mask_dilation=denoise_option("mask_dilation", 2),
                    pca_method=denoise_option("pca_method", "eig"),
                    preserve_outside_mask=denoise_option(
                        "preserve_outside_mask", False
                    ),
                    model=denoise_option("model", "ridge"),
                )
            )

        # 2. Gibbs Ringing
        gibbs_cfg = preproc_cfg.degibbs
        if gibbs_cfg.get("enabled", False):
            self.add_step(
                GibbsUnringingStep(self.config, self.logger, self.provenance, method=gibbs_cfg.get("method", "mrtrix"))
            )

        # 3. Motion Correction
        moco_cfg = preproc_cfg.motion_correction
        if moco_cfg.get("enabled", False):
            # reference_volume is consumed by the workflow when it materializes
            # the shared 3D SPGR reference; it is not a backend registration arg.
            moco_opts = {
                k: v
                for k, v in moco_cfg.items()
                if k not in ["enabled", "method", "reference_volume"]
            }
            self.add_step(
                RelaxometryMotionCorrectionStep(
                    self.config, self.logger, self.provenance, method=moco_cfg.get("method", "ants"), options=moco_opts
                )
            )

        # 4. B1 Mapping
        b1_cfg = preproc_cfg.b1
        self.add_step(
            B1MappingStep(
                self.config,
                self.logger,
                self.provenance,
                method=b1_cfg.get("method", "afi"),
                smoothing_fwhm=b1_cfg.get("smoothing_fwhm", 0.0),
                registration=b1_cfg.get("registration", {}),
            )
        )

        # 5. Standard-Space Normalization
        if norm_cfg.get("enabled", False):
            self.add_step(
                NormalizationStep(
                    self.config,
                    self.logger,
                    self.provenance,
                    template=norm_cfg.get("template"),
                    driving_metric=norm_cfg.get("driving_metric", "spgr_ref"),
                    space_name=norm_cfg["space_name"],
                    space_entity=norm_cfg["space_entity"],
                    tool=norm_cfg.get("tool", "ants"),
                    save_transforms=norm_cfg["save_transforms"],
                    transform_type=norm_cfg.get("transform_type", "SyN"),
                    include_all_metrics=norm_cfg.get("include_all_metrics", True),
                    synthmorph_args=norm_cfg.get("synthmorph_args", ""),
                    synthmorph_moving_flag=norm_cfg.get("synthmorph_moving_flag", "--mov"),
                    synthmorph_target_flag=norm_cfg.get("synthmorph_target_flag", "--targ"),
                    synthmorph_output_flag=norm_cfg.get("synthmorph_output_flag", "--o"),
                    synthmorph_model=norm_cfg.get("synthmorph_model"),
                    synthmorph_transform_ext=norm_cfg.get("synthmorph_transform_ext"),
                    synthmorph_register_args=norm_cfg.get("synthmorph_register_args", ""),
                    synthmorph_apply_args=norm_cfg.get("synthmorph_apply_args", ""),
                    robust_iterative=norm_cfg.get("robust_iterative", {}),
                    skull_strip=norm_cfg.get("skull_strip"),
                    skull_strip_method=norm_cfg.get("skull_strip_method"),
                    skull_strip_moving=norm_cfg.get("skull_strip_moving", True),
                    skull_strip_fixed=norm_cfg.get("skull_strip_fixed", True),
                    skull_strip_use_gpu=norm_cfg.get("skull_strip_use_gpu", False),
                )
            )

        # 6. Post-Processing: Atlas Registration & Stats
        if analysis_cfg.get("enabled", False):
            self.add_step(AtlasRegistrationStep(self.config, self.logger, self.provenance))
            self.add_step(StatsExtractionStep(self.config, self.logger, self.provenance))

    @staticmethod
    def _normalize_analysis_token(value: Any) -> str:
        return "".join(ch for ch in str(value or "").lower() if ch.isalnum())

    @classmethod
    def _relax_model_specs(cls) -> dict[str, dict[str, Any]]:
        return {
            "DESPOT1": {
                "aliases": {"despot1"},
                "metrics": {"t1": "T1", "m0": "M0"},
            },
            "DESPOT1HIFI": {
                "aliases": {"despot1hifi", "despot1_hifi", "hifi"},
                "metrics": {"t1": "T1", "m0": "M0", "b1": "B1"},
            },
            "DESPOT2": {
                "aliases": {"despot2"},
                "metrics": {"t2": "T2", "m0": "M0", "f0": "F0"},
            },
            "DESPOT2FM": {
                "aliases": {"despot2fm", "despot2_fm"},
                "metrics": {"t2": "T2", "m0": "M0", "f0": "F0"},
            },
            "mcDESPOT": {
                "aliases": {"mcdespot"},
                "metrics": {
                    "vfm": "VFm",
                    "mwf": "VFm",
                    "t1m": "T1m",
                    "t2m": "T2m",
                    "t1f": "T1f",
                    "t2f": "T2f",
                    "vfcsf": "VFcsf",
                    "t1csf": "T1csf",
                    "t2csf": "T2csf",
                    "tau": "Tau",
                    "f0": "F0",
                },
            },
        }

    @classmethod
    def _resolve_relax_model_name(cls, value: Any) -> str | None:
        token = cls._normalize_analysis_token(value)
        if not token:
            return None
        for model_name, spec in cls._relax_model_specs().items():
            aliases = {cls._normalize_analysis_token(model_name), *(cls._normalize_analysis_token(v) for v in spec["aliases"])}
            if token in aliases:
                return model_name
        return None

    @classmethod
    def _resolve_relax_metric_name(cls, value: Any) -> str | None:
        token = cls._normalize_analysis_token(value)
        if not token:
            return None

        alias_map = {
            "t1": "T1",
            "m0": "M0",
            "b1": "B1",
            "t2": "T2",
            "f0": "F0",
            "mwf": "VFm",
            "vfm": "VFm",
            "myelinwaterfraction": "VFm",
            "t1m": "T1m",
            "t1fast": "T1m",
            "t1f": "T1f",
            "t1slow": "T1f",
            "t2m": "T2m",
            "t2fast": "T2m",
            "t2f": "T2f",
            "t2slow": "T2f",
            "vfcsf": "VFcsf",
            "t1csf": "T1csf",
            "t2csf": "T2csf",
            "tau": "Tau",
            "r1": "R1",
            "r2": "R2",
        }
        if token in alias_map:
            return alias_map[token]

        for spec in cls._relax_model_specs().values():
            for metric_name in spec["metrics"].values():
                if token == cls._normalize_analysis_token(metric_name):
                    return metric_name
        return None

    def _record_model_results(
        self,
        *,
        model_name: str,
        raw_results: dict[str, Path],
        fitted_maps: dict[str, ImageFile],
        modeling_results: dict[str, dict[str, Path]],
    ) -> None:
        spec = self._relax_model_specs()[model_name]
        model_bucket = modeling_results.setdefault(model_name, {})

        for raw_metric, metric_path in (raw_results or {}).items():
            metric_file = Path(metric_path)
            if not metric_file.exists():
                self.logger.warning("Expected %s output missing for %s: %s", raw_metric, model_name, metric_file)
                continue

            metric_name = spec["metrics"].get(raw_metric, raw_metric.upper())
            model_bucket[metric_name] = metric_file

            try:
                entities = get_entities_from_path(metric_file)
            except Exception:
                entities = {}

            image_file = ImageFile(img=metric_file, entities=entities)
            fitted_maps[f"{self._normalize_analysis_token(model_name)}_{self._normalize_analysis_token(metric_name)}"] = image_file
            fitted_maps.setdefault(raw_metric.lower(), image_file)

    def _backfill_model_results(
        self,
        fit_out_dir: Path,
        fitted_maps: dict[str, ImageFile],
        modeling_results: dict[str, dict[str, Path]],
    ) -> None:
        """
        Populate relaxometry modeling results from files already present on disk.
        This keeps normalization/analysis working when fits were produced in a
        previous run or when an external fitter emits a slightly different set
        of outputs than the wrapper enumerates explicitly.
        """
        if not fit_out_dir.exists():
            return

        for metric_file in sorted(fit_out_dir.glob("*.nii.gz")):
            try:
                entities = get_entities_from_path(metric_file)
            except Exception:
                entities = {}

            if entities.get("desc") == "unsmoothed" or "_desc-unsmoothed_" in metric_file.name:
                continue
            raw_model = entities.get("model")
            raw_metric = entities.get("suffix")
            if not raw_model or not raw_metric:
                stem = metric_file.name.replace(".nii.gz", "")
                tokens = stem.split("_")
                for token in tokens:
                    if token.startswith("model-") and not raw_model:
                        raw_model = token.split("-", 1)[1]
                if not raw_metric and tokens:
                    raw_metric = tokens[-1]

            canonical_model = self._resolve_relax_model_name(raw_model) if raw_model else None
            if not canonical_model:
                continue

            canonical_metric = self._resolve_relax_metric_name(raw_metric) if raw_metric else None
            if not canonical_metric:
                canonical_metric = str(raw_metric or "").strip()
            if not canonical_metric:
                continue

            modeling_results.setdefault(canonical_model, {})[canonical_metric] = metric_file

            image_file = ImageFile(img=metric_file, entities=entities)
            fitted_maps.setdefault(
                f"{self._normalize_analysis_token(canonical_model)}_{self._normalize_analysis_token(canonical_metric)}",
                image_file,
            )
            fitted_maps.setdefault(str(raw_metric or canonical_metric).lower(), image_file)

    def _candidate_model_dirs(self, primary_fit_out_dir: Path, context: dict) -> list[Path]:
        """
        Return model-output directories to inspect for already completed DESPOT fits.

        The active fit directory may be under the work tree or under the final
        derivatives tree depending on how the workflow was launched. Resume
        checks need to look at both so a populated final output directory does
        not trigger another expensive model fit just because work files are
        absent or stale.
        """
        candidates: list[Path] = [Path(primary_fit_out_dir)]

        subj = context.get("subject")
        sess = context.get("session")
        output_root = self.config.get("output_dir")
        if output_root and subj:
            final_models = Path(output_root) / f"sub-{subj}"
            if sess:
                final_models = final_models / f"ses-{sess}"
            final_models = final_models / "anat"
            if self._selection_subdir():
                final_models = final_models / self._selection_subdir()
            final_models = final_models / "models"
            candidates.append(final_models)

        work_root = self.config.get("work_dir")
        if work_root and subj:
            work_models = Path(work_root) / f"sub-{subj}"
            if sess:
                work_models = work_models / f"ses-{sess}"
            work_models = work_models / "anat"
            if self._selection_subdir():
                work_models = work_models / self._selection_subdir()
            work_models = work_models / "models"
            candidates.append(work_models)

        deduped: list[Path] = []
        seen: set[Path] = set()
        for path in candidates:
            resolved = path.resolve() if path.exists() else path.absolute()
            if resolved in seen:
                continue
            seen.add(resolved)
            deduped.append(path)
        return deduped

    def _select_analysis_parameters(
        self,
        modeling_results: dict[str, dict[str, Path]],
        analysis_cfg: dict[str, Any],
    ) -> dict[str, dict[str, Path]]:
        raw_selection = analysis_cfg.get("parameters")
        if raw_selection in (None, "", [], {}):
            raw_selection = analysis_cfg.get("metrics")

        if raw_selection in (None, "", [], {}):
            return modeling_results

        selected_by_model: dict[str, set[str]] = {}
        global_metrics: set[str] = set()

        def _add_metric(model_name: str | None, metric_name: str | None) -> None:
            if not metric_name:
                return
            if model_name:
                selected_by_model.setdefault(model_name, set()).add(metric_name)
            else:
                global_metrics.add(metric_name)

        if isinstance(raw_selection, dict):
            items = raw_selection.items()
        else:
            if isinstance(raw_selection, str):
                raw_selection = [part.strip() for part in raw_selection.split(",") if part.strip()]
            items = [(None, item) for item in raw_selection]

        for model_name, selection in items:
            if model_name is not None:
                canonical_model = self._resolve_relax_model_name(model_name)
                if not canonical_model:
                    self.logger.warning("Unknown relaxometry analysis model selector: %s", model_name)
                    continue
                metric_values = selection if isinstance(selection, (list, tuple, set)) else [selection]
                for metric_value in metric_values:
                    canonical_metric = self._resolve_relax_metric_name(metric_value)
                    if not canonical_metric:
                        self.logger.warning("Unknown relaxometry analysis metric selector: %s", metric_value)
                        continue
                    _add_metric(canonical_model, canonical_metric)
                continue

            value = selection
            if not isinstance(value, str):
                canonical_metric = self._resolve_relax_metric_name(value)
                if not canonical_metric:
                    self.logger.warning("Unknown relaxometry analysis metric selector: %s", value)
                    continue
                _add_metric(None, canonical_metric)
                continue

            selector = value.strip()
            if not selector:
                continue

            for delimiter in (":", ".", "/"):
                if delimiter in selector:
                    left, right = selector.split(delimiter, 1)
                    canonical_model = self._resolve_relax_model_name(left)
                    canonical_metric = self._resolve_relax_metric_name(right)
                    if not canonical_model or not canonical_metric:
                        self.logger.warning("Unknown relaxometry analysis selector: %s", selector)
                        break
                    _add_metric(canonical_model, canonical_metric)
                    break
            else:
                canonical_metric = self._resolve_relax_metric_name(selector)
                if not canonical_metric:
                    self.logger.warning("Unknown relaxometry analysis metric selector: %s", selector)
                    continue
                _add_metric(None, canonical_metric)

        filtered: dict[str, dict[str, Path]] = {}
        for model_name, metrics in modeling_results.items():
            allowed = set(selected_by_model.get(model_name, set()))
            for metric_name, metric_path in metrics.items():
                if allowed and metric_name in allowed or metric_name in global_metrics:
                    filtered.setdefault(model_name, {})[metric_name] = metric_path

        if not filtered:
            self.logger.warning("No relaxometry fitted maps matched analysis selectors. Atlas registration/statistics will be skipped.")
            return {}

        return filtered

    def _default_analysis_registration_metric(self, modeling_results: dict[str, dict[str, Path]]) -> str | None:
        preferred_metrics = ["T1", "VFm", "T2", "M0", "T1f", "T1m"]
        for preferred in preferred_metrics:
            for metrics in modeling_results.values():
                if preferred in metrics:
                    return preferred
        for metrics in modeling_results.values():
            for metric_name in metrics:
                return metric_name
        return None

    def _build_analysis_context(
        self,
        context: dict,
        ref_img: ImageFile,
        modeling_results: dict[str, dict[str, Path]],
    ) -> PipelineContext:
        analysis_cfg = dict(self.relax_config.analysis or {})
        selected_results = self._select_analysis_parameters(modeling_results, analysis_cfg)

        # Default to the SPGR reference as the atlas registration fixed image when not
        # explicitly configured. T1w SPGR contrast matches MNI T1w templates; quantitative
        # relaxometry maps (MWF, T1, etc.) differ strongly in contrast and produce poor
        # atlas-to-native registration, causing empty ROI statistics even when shapes match.
        if not (analysis_cfg.get("registration_metric") or analysis_cfg.get("registration_target")):
            analysis_cfg["registration_target"] = "reference"

        # Override all atlas templates with the normalization MNI T1w template when not
        # explicitly set. FSL atlas templates (JHU-ICBM-FA, FSL_HCP1065_FA) are FA maps —
        # registering them to a T1w SPGR reference fails due to contrast mismatch, even
        # though the atlas labels themselves are valid in MNI space. Using the same MNI T1w
        # template as normalization gives correct registration and correct label placement.
        if not (analysis_cfg.get("registration_template") or analysis_cfg.get("atlas_template")):
            norm_template = (self.relax_config.normalization or {}).get("template")
            if norm_template:
                analysis_cfg["registration_template"] = norm_template

        analysis_context = PipelineContext(context)
        analysis_context["analysis_modality"] = "relaxometry"
        analysis_context["analysis_cfg"] = analysis_cfg
        analysis_context["current_image"] = ref_img
        analysis_context["modeling_results"] = selected_results
        analysis_context.setdefault("segmentations", {})
        return analysis_context

    def _build_spgr_reference(
        self,
        spgr_images: list[ImageFile],
        anat_out_dir: Path,
        context: dict,
    ) -> ImageFile:
        """
        Build and persist a 3D SPGR reference into the final anat output tree so
        normalization/analysis can reliably use `spgr_ref`.
        """
        if not spgr_images:
            raise ValueError("Cannot build SPGR reference without SPGR images.")

        anat_out_dir.mkdir(parents=True, exist_ok=True)
        subj = context.get("subject")
        sess = context.get("session")
        ref_cfg = dict(
            getattr(self.relax_config.preprocessing, "spgr_reference", {}) or {}
        )
        motion_ref_volume = (
            getattr(self.relax_config.preprocessing, "motion_correction", {}) or {}
        ).get("reference_volume")
        if motion_ref_volume is not None:
            # A motion-scoped selection is also used downstream so every stage
            # operates in exactly the same SPGR reference space.
            ref_cfg.update({"mode": "index", "index": motion_ref_volume})

        mode = str(ref_cfg.get("mode", "max_flip") or "max_flip").strip().lower()
        volume_index = ref_cfg.get("index", ref_cfg.get("volume_index"))

        def _logical_volumes(images: list[ImageFile]) -> list[tuple[ImageFile, int]]:
            volumes: list[tuple[ImageFile, int]] = []
            for img in images:
                shape = nib.load(str(img.img)).shape
                count = int(shape[3]) if len(shape) >= 4 and shape[3] > 1 else 1
                for idx in range(count):
                    volumes.append((img, idx))
            return volumes

        def _flip_angle_for_volume(img: ImageFile, idx: int) -> float:
            fa = _extract_bids_param(img, "FlipAngle", 0.0)
            if isinstance(fa, list):
                if 0 <= idx < len(fa):
                    return float(fa[idx])
                return float(max(fa)) if fa else 0.0
            try:
                return float(fa)
            except Exception:
                return 0.0

        def _load_volume(img: ImageFile, idx: int) -> tuple[nib.spatialimages.SpatialImage, np.ndarray]:
            nii = nib.load(str(img.img))
            data = nii.dataobj[..., idx] if len(nii.shape) >= 4 else nii.dataobj
            return nii, np.asanyarray(data, dtype=np.float32)

        logical_vols = _logical_volumes(spgr_images)
        if not logical_vols:
            raise ValueError("Unable to derive logical SPGR volumes for reference generation.")

        metadata_source: ImageFile
        selected_idx: int = logical_vols[0][1]
        generation_details: dict[str, Any] = {"mode": mode}

        if mode in {"mean", "average", "avg"}:
            metadata_source = logical_vols[0][0]
            generation_details["num_volumes"] = len(logical_vols)
        elif mode in {"last", "final"}:
            metadata_source, selected_idx = logical_vols[-1]
            generation_details["selected_volume_index"] = len(logical_vols) - 1
        elif mode in {"index", "volume", "volume_index"}:
            if volume_index is None:
                raise ValueError("SPGR reference mode 'index' requires relaxometry.preprocessing.spgr_reference.index.")
            global_idx = int(volume_index)
            if global_idx < 0 or global_idx >= len(logical_vols):
                raise ValueError(
                    f"SPGR reference index {global_idx} out of range for {len(logical_vols)} logical SPGR volume(s)."
                )
            metadata_source, selected_idx = logical_vols[global_idx]
            generation_details["selected_volume_index"] = global_idx
        elif mode in {"max_flip", "maxfa", "highest_flip"}:
            ranked = sorted(
                (
                    (
                        global_idx,
                        img_obj,
                        vol_idx,
                        _flip_angle_for_volume(img_obj, vol_idx),
                    )
                    for global_idx, (img_obj, vol_idx) in enumerate(logical_vols)
                ),
                key=lambda item: item[3],
            )
            global_idx, metadata_source, selected_idx, selected_fa = ranked[-1]
            generation_details["selected_volume_index"] = global_idx
            generation_details["selected_flip_angle"] = selected_fa
        else:
            raise ValueError(
                "Unknown SPGR reference mode. Supported modes: mean, last, index, max_flip."
            )

        out_entities = dict(metadata_source.entities)
        if subj and not out_entities.get("sub"):
            out_entities["sub"] = subj
        if sess and not out_entities.get("ses"):
            out_entities["ses"] = sess
        out_entities["desc"] = "spgrref"
        suffix = out_entities.get("suffix") or "VFA"

        out_path = anat_out_dir / build_bids_name(out_entities, suffix=suffix)
        out_json = out_path.with_suffix("").with_suffix(".json")

        cached_generation = None
        if out_json.exists():
            try:
                cached_generation = json.loads(out_json.read_text()).get(
                    "SPGRReferenceGeneration"
                )
            except Exception as exc:
                self.logger.debug(f"Could not read cached SPGR reference metadata {out_json}: {exc}")
        generation_matches = cached_generation == generation_details
        reuse_requested = (
            self.config.get("skip_existing", False)
            and not self.is_forced()
            and generation_matches
        )
        cached_reference = reuse_if_exists(
            out_entities,
            anat_out_dir,
            suffix=suffix,
            force=not reuse_requested,
            readable=True,
            json_path=(
                out_json
                if out_json.exists()
                else getattr(metadata_source, "json", None)
            ),
        )
        if cached_reference is not None:
            self.logger.info(
                "Skipping SPGR reference generation (exists): %s",
                out_path.name,
            )
            return cached_reference
        if self.config.get("skip_existing", False) and out_path.exists():
            self.logger.warning(
                "Existing SPGR reference is unreadable or was generated with "
                "different settings; regenerating %s",
                out_path,
            )

        first_img, first_vol = _load_volume(*logical_vols[0])
        out_data: np.ndarray

        if mode in {"mean", "average", "avg"}:
            acc = np.zeros(first_vol.shape, dtype=np.float32)
            for img_obj, vol_idx in logical_vols:
                _, volume = _load_volume(img_obj, vol_idx)
                acc += volume
            out_data = acc / float(len(logical_vols))
        else:
            nii, out_data = _load_volume(metadata_source, selected_idx)

        geometry_source = first_img if mode in {"mean", "average", "avg"} else nii
        out_img = nib.Nifti1Image(
            out_data,
            geometry_source.affine,
            geometry_source.header.copy(),
        )
        nib.save(out_img, str(out_path))

        json_result = copy_json_with_metadata(getattr(metadata_source, "json", None), out_json)
        if out_json.exists():
            try:
                payload = json.loads(out_json.read_text())
            except Exception:
                payload = {}
            payload["SPGRReferenceGeneration"] = generation_details
            with out_json.open("w") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
        final_json = json_result if json_result and Path(json_result).exists() else (out_json if out_json.exists() else None)
        return ImageFile(img=out_path, entities=out_entities, json=final_json)

    def _parse_inputs(self, context: dict):
        relax_files: list[ImageFile] = context.get("relax_files", [])

        spgr_files = []
        ssfp_files = []
        irspgr_files = []
        b1_files = []  # Map or AFI source

        for f in relax_files:
            # Check entities
            acq = f.entities.get("acq", "").lower()
            desc = f.entities.get("desc", "").lower()
            suffix = f.entities.get("suffix", "").lower()

            # SPGR detection
            if "spgr" in acq or "spgr" in desc:
                if "ir" in acq or "ir" in desc:
                    irspgr_files.append(f)
                else:
                    spgr_files.append(f)
            # SSFP detection
            elif "ssfp" in acq or "ssfp" in desc:
                ssfp_files.append(f)
            # B1 Map/AFI detection
            elif "afi" in acq or "afi" in desc or "b1" in suffix:
                b1_files.append(f)

        spgr_files.sort(key=lambda x: str(x.img))
        ssfp_files.sort(key=lambda x: str(x.img))

        selection = self._input_selection()
        if selection:
            spgr_files, ssfp_files, irspgr_files, b1_files = self._apply_input_selection(
                selection, spgr_files, ssfp_files, irspgr_files, b1_files
            )
        self._warn_pooled_runs(
            {"SPGR": spgr_files, "SSFP": ssfp_files, "IR-SPGR": irspgr_files}
        )
        return spgr_files, ssfp_files, irspgr_files, b1_files

    def _input_selection(self) -> dict[str, set[str]]:
        """Normalized ``relaxometry.inputs.select`` (``{}`` when not set)."""
        return normalize_entity_selection(
            self.config.get("relaxometry.inputs.select"), "relaxometry.inputs.select"
        )

    def _selection_subdir(self) -> str | None:
        """Output subfolder for a selection, e.g. ``group-run-02``.

        Selected runs write to their own folder (as dMRI does for run groups) so
        a run-01 and a run-02 fit never overwrite or reuse each other's maps.
        """
        selection = self._input_selection()
        return f"group-{entity_selection_label(selection)}" if selection else None

    def _apply_input_selection(
        self,
        selection: dict[str, set[str]],
        spgr_files: list[ImageFile],
        ssfp_files: list[ImageFile],
        irspgr_files: list[ImageFile],
        b1_files: list[ImageFile],
    ):
        """Keep only inputs that match ``relaxometry.inputs.select``.

        SPGR, SSFP and IR-SPGR must match every selected entity. A B1/AFI file
        is filtered only on entities that some B1 file carries, so a single
        B1 map without ``run-`` still serves the selected run.
        """
        def keep(files):
            return [f for f in files if matches_entity_selection(f.entities, selection)]

        selected = {
            "SPGR": keep(spgr_files),
            "SSFP": keep(ssfp_files),
            "IR-SPGR": keep(irspgr_files),
        }
        b1_selection = {
            entity: allowed
            for entity, allowed in selection.items()
            if any(f.entities.get(entity) for f in b1_files)
        }
        selected_b1 = [
            f for f in b1_files if matches_entity_selection(f.entities, b1_selection)
        ]

        shown = {entity: sorted(values) for entity, values in selection.items()}
        if not selected["SPGR"]:
            raise ValueError(
                f"No SPGR inputs matched relaxometry.inputs.select={shown}. "
                f"SPGR candidates: {[Path(f.img).name for f in spgr_files]}"
            )
        for label, before in (("SSFP", ssfp_files), ("IR-SPGR", irspgr_files)):
            if before and not selected[label]:
                self.logger.warning(
                    "No %s inputs matched relaxometry.inputs.select=%s; continuing without %s.",
                    label, shown, label,
                )
        if b1_files and not selected_b1:
            self.logger.warning(
                "No B1 inputs matched relaxometry.inputs.select=%s; continuing without B1.",
                shown,
            )
        for label, files in (*selected.items(), ("B1", selected_b1)):
            if files:
                self.logger.info(
                    "Selected %s input(s) for %s: %s",
                    label, shown, ", ".join(Path(f.img).name for f in files),
                )
        return selected["SPGR"], selected["SSFP"], selected["IR-SPGR"], selected_b1

    def _warn_pooled_runs(self, series: dict[str, list[ImageFile]]) -> None:
        """Warn when one sequence has several runs that will be fitted together."""
        for label, files in series.items():
            runs = sorted({str(f.entities.get("run")) for f in files if f.entities.get("run")})
            if len(runs) > 1:
                self.logger.warning(
                    "%s inputs include runs %s; they will be fitted together as one "
                    "series. To use one run, pass --relax-select run=<label> or set "
                    "relaxometry.inputs.select.",
                    label, ", ".join(runs),
                )

    @staticmethod
    def _normalize_exclude_indices(raw_value: Any, label: str) -> list[int]:
        if raw_value in (None, "", []):
            return []
        if isinstance(raw_value, str):
            values = [part.strip() for part in raw_value.split(",") if part.strip()]
        elif isinstance(raw_value, (list, tuple, set)):
            values = list(raw_value)
        else:
            raise ValueError(f"{label} exclude indices must be a list or comma-separated string.")

        normalized: list[int] = []
        for value in values:
            try:
                idx = int(value)
            except Exception as exc:
                raise ValueError(f"{label} exclude indices must be integers. Invalid value: {value!r}") from exc
            if idx < 0:
                raise ValueError(f"{label} exclude indices must be non-negative. Invalid value: {idx}")
            normalized.append(idx)
        return sorted(set(normalized))

    @staticmethod
    def _load_json_payload(src_json: Any) -> dict[str, Any]:
        if not src_json:
            return {}
        if isinstance(src_json, dict):
            return dict(src_json)
        src_path = Path(src_json)
        if not src_path.exists():
            return {}
        try:
            return json.loads(src_path.read_text())
        except Exception:
            return {}

    @staticmethod
    def _volume_json_payload(payload: dict[str, Any], volume_index: int, volume_count: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in payload.items():
            if isinstance(value, list) and len(value) == volume_count:
                out[key] = value[volume_index]
            else:
                out[key] = value
        return out

    @staticmethod
    def _aggregate_payload_dicts(payloads: list[dict[str, Any]]) -> dict[str, Any]:
        payloads = [payload for payload in payloads if payload]
        if not payloads:
            return {}

        merged = dict(payloads[0])
        series_keys = {
            "FlipAngle",
            "RepetitionTime",
            "EchoTime",
            "PhaseCycling",
            "InversionTime",
            "EchoTrainLength",
        }

        for key in set().union(*(payload.keys() for payload in payloads)):
            values: list[Any] = []
            saw_list = False
            for payload in payloads:
                if key not in payload:
                    continue
                value = payload[key]
                if isinstance(value, list):
                    saw_list = True
                    values.extend(value)
                else:
                    values.append(value)

            if not values:
                continue

            if key in series_keys or saw_list:
                if values and all(value == values[0] for value in values) and key not in {"FlipAngle", "PhaseCycling", "InversionTime"}:
                    merged[key] = values[0]
                else:
                    merged[key] = values
            elif len(values) == 1 or all(value == values[0] for value in values):
                merged[key] = values[0]

        return merged

    def _expand_modality_exclusions(
        self,
        images: list[ImageFile],
        *,
        modality_label: str,
        exclude_indices: list[int],
        derived_dir: Path,
    ) -> list[ImageFile]:
        if not images or not exclude_indices:
            return images

        logical_ranges: list[tuple[ImageFile, int, int]] = []
        running = 0
        for img in images:
            shape = nib.load(str(img.img)).shape
            count = int(shape[3]) if len(shape) >= 4 and shape[3] > 1 else 1
            logical_ranges.append((img, running, count))
            running += count

        total_count = running
        invalid = [idx for idx in exclude_indices if idx >= total_count]
        if invalid:
            raise ValueError(
                f"{modality_label} exclude indices out of range: {invalid}. "
                f"Found {total_count} logical {modality_label} acquisition(s)."
            )

        exclude_set = set(exclude_indices)
        derived_dir.mkdir(parents=True, exist_ok=True)
        excluded_paths: list[str] = []
        kept_volumes: list[tuple[ImageFile, int, int, int]] = []

        for img, start_idx, count in logical_ranges:
            local_keep = [local_idx for local_idx in range(count) if (start_idx + local_idx) not in exclude_set]
            local_drop = [start_idx + local_idx for local_idx in range(count) if (start_idx + local_idx) in exclude_set]
            if local_drop:
                excluded_paths.append(f"{img.img.name}: {local_drop}")
            if not local_keep:
                continue
            for local_idx in local_keep:
                global_idx = start_idx + local_idx
                kept_volumes.append((img, local_idx, global_idx, count))

        if not kept_volumes:
            raise ValueError(f"All {modality_label} acquisitions were excluded; no volumes remain.")

        out_entities = dict(images[0].entities)
        out_entities.pop("chunk", None)
        suffix = out_entities.get("suffix", "VFA")
        out_path = derived_dir / build_bids_name(out_entities, suffix=suffix)
        out_json = out_path.with_suffix("").with_suffix(".json")

        source_paths = [img.img for img, _, _, _ in kept_volumes]
        rebuild = True
        if out_path.exists():
            newest_source = max(path.stat().st_mtime for path in source_paths if path.exists())
            rebuild = newest_source > out_path.stat().st_mtime or not out_json.exists()

        if rebuild:
            source_niis: dict[Path, nib.Nifti1Image] = {}
            merged_volumes: list[np.ndarray] = []
            payloads: list[dict[str, Any]] = []

            for img, local_idx, global_idx, count in kept_volumes:
                nii = source_niis.setdefault(img.img, nib.load(str(img.img)))
                if len(nii.shape) >= 4 and nii.shape[3] > 1:
                    vol_data = np.asanyarray(nii.dataobj[..., local_idx])
                else:
                    vol_data = np.asanyarray(nii.dataobj)
                merged_volumes.append(vol_data)

                base_payload = self._load_json_payload(getattr(img, "json", None))
                vol_payload = self._volume_json_payload(base_payload, local_idx, count)
                vol_payload["SourceImage"] = str(img.img)
                vol_payload["SelectedVolumeIndex"] = int(local_idx)
                vol_payload["SelectedGlobalIndex"] = int(global_idx)
                payloads.append(vol_payload)

            first_nii = source_niis[kept_volumes[0][0].img]
            if len(merged_volumes) == 1:
                merged_data = merged_volumes[0][..., np.newaxis]
            else:
                merged_data = np.stack(merged_volumes, axis=-1)

            nib.save(nib.Nifti1Image(merged_data, first_nii.affine, first_nii.header.copy()), str(out_path))

            merged_payload = self._aggregate_payload_dicts(payloads)
            merged_payload["Sources"] = [str(path) for path in source_paths]
            merged_payload["VolumeSelection"] = {
                "modality": modality_label,
                "excluded_indices": list(exclude_indices),
                "selected_global_indices": [int(global_idx) for _, _, global_idx, _ in kept_volumes],
                "source_count": len({str(path) for path in source_paths}),
            }
            with out_json.open("w") as f:
                json.dump(merged_payload, f, indent=2)
                f.write("\n")

        self.logger.info(
            "%s exclusions applied: removed indices=%s, remaining=%d/%d",
            modality_label,
            exclude_indices,
            total_count - len(exclude_set),
            total_count,
        )
        self.logger.info(
            "Created filtered %s 4D series after exclusions: %s",
            modality_label,
            out_path.name,
        )
        for item in excluded_paths:
            self.logger.debug("Excluded %s acquisition(s): %s", modality_label, item)
        return [ImageFile(img=out_path, entities=out_entities, json=out_json if out_json.exists() else None)]

    def _setup_directories(
        self, output_dir: Path, context: dict, final_output_dir: Path | None = None
    ) -> dict[str, Path]:
        """
        Setup final output and intermediate directories.

        Final derivative products are written under ``final_output_dir`` when it is
        provided. Staging/intermediate files remain under the workflow work root
        or the subject/session ``output_dir``.
        """
        publish_root = final_output_dir or output_dir
        group = self._selection_subdir()

        anat_out_dir = publish_root / "anat"
        fmap_out_dir = publish_root / "fmap"
        if group:
            anat_out_dir = anat_out_dir / group
            fmap_out_dir = fmap_out_dir / group
        anat_out_dir.mkdir(parents=True, exist_ok=True)
        fmap_out_dir.mkdir(parents=True, exist_ok=True)

        work_dir = self.config.work_dir
        if work_dir:
            subj = context.get("subject")
            sess = context.get("session")
            wd_subj = work_dir / f"sub-{subj}"
            if sess:
                wd_subj = wd_subj / f"ses-{sess}"
            intermediate_dir = wd_subj / "anat" / (group or "") / "intermediate"
        elif output_dir != publish_root:
            intermediate_dir = output_dir / "anat" / (group or "") / "intermediate"
        else:
            intermediate_dir = anat_out_dir / "intermediate"
        intermediate_dir.mkdir(parents=True, exist_ok=True)

        return dict(
            anat_out_dir=anat_out_dir,
            fmap_out_dir=fmap_out_dir,
            intermediate_dir=intermediate_dir,
        )

    def _aggregate_series_json_payload(self, images: list[ImageFile]) -> dict[str, Any]:
        payloads = [self._load_json_payload(getattr(img, "json", None)) for img in images]
        merged = self._aggregate_payload_dicts(payloads)
        if not merged:
            return {}
        merged["Sources"] = [str(img.img) for img in images]
        return merged

    def _cleanup_paths(self, paths: list[Path]) -> None:
        for path in paths:
            try:
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                elif path.exists():
                    path.unlink()
            except Exception as e:
                self.logger.debug("Failed to remove temporary path %s: %s", path, e)

    def _cleanup_chunk_artifacts(self, root: Path) -> None:
        if not root.exists():
            return
        targets = sorted(root.rglob("*chunk-*"), key=lambda path: len(path.parts), reverse=True)
        self._cleanup_paths(targets)

    def is_forced(self) -> bool:
        """Return whether relaxometry execution is currently forced."""
        return bool(
            self.config.get("force", False)
            or self.config.get("force_run", False)
            or self.config.get("force_rerun", False)
            or self._force_from_step_active
        )

    def advance_force_state(self, step: Any) -> None:
        """Advance the rerun latch for one explicitly reached workflow step."""
        was_active = self._force_from_step_active
        self._force_from_step_active = step_force_active(
            self._force_from_step_active,
            step,
            self._rerun_from_step,
        )
        if self._force_from_step_active and not was_active:
            step_name = step if isinstance(step, str) else step.__class__.__name__
            self.logger.info(
                f"Forcing relaxometry from {step_name} because rerun_from_step has been reached."
            )

    def _rerun_targets_final_preproc(self) -> bool:
        if not self._rerun_from_step:
            return False
        final_preproc_steps = [
            "ReorientStep",
            "DenoisingStep",
            "GibbsUnringingStep",
            "RelaxometryMotionCorrectionStep",
            "SPGRMotionCorrectionStep",
            "motion_correction",
        ]
        return any(step_matches(step, self._rerun_from_step) for step in final_preproc_steps)

    def _find_existing_preprocessed_series(
        self,
        cache_dir: Path,
        *,
        modality_label: str,
        context: dict,
    ) -> list[ImageFile]:
        """
        Locate cached preprocessed relaxometry series that can feed modeling.

        These are the expensive products after reorient/denoise/gibbs/motion.
        Canonical outputs use ``acq-SPGR_desc-preproc`` or
        ``acq-SSFP_desc-preproc``. Legacy modality-qualified ``desc`` values
        remain discoverable so existing derivatives can still be reused.
        """
        if (
            not self.config.get("skip_existing", False)
            or self.is_forced()
            or self._rerun_targets_final_preproc()
        ):
            return []
        if not cache_dir.exists():
            return []

        subj = context.get("subject")
        sess = context.get("session")
        base_prefix = f"sub-{subj}" if subj else ""
        if sess:
            base_prefix += f"_ses-{sess}"

        label = modality_label.upper()
        patterns = [
            (
                f"{base_prefix}_*desc-preproc*_*.nii.gz"
                if base_prefix
                else "*desc-preproc*_*.nii.gz"
            ),
            (
                f"{base_prefix}_desc-preproc*_*.nii.gz"
                if base_prefix
                else "desc-preproc*_*.nii.gz"
            ),
            (
                f"{base_prefix}_*desc-{label}preproc*_*.nii.gz"
                if base_prefix
                else f"*desc-{label}preproc*_*.nii.gz"
            ),
            (
                f"{base_prefix}_desc-{label}preproc*_*.nii.gz"
                if base_prefix
                else f"desc-{label}preproc*_*.nii.gz"
            ),
            (
                f"{base_prefix}_*desc-{label}preproc*.nii.gz"
                if base_prefix
                else f"*desc-{label}preproc*.nii.gz"
            ),
        ]

        candidates: list[Path] = []
        seen: set[Path] = set()
        for pattern in patterns:
            for path in sorted(cache_dir.glob(pattern)):
                if "chunk-" in path.name or path in seen:
                    continue
                seen.add(path)
                candidates.append(path)

        existing: list[ImageFile] = []
        for path in candidates:
            try:
                entities = get_entities_from_path(path)
            except Exception as exc:
                self.logger.warning(
                    "Ignoring existing %s preprocessed series that could not be read: %s (%s)",
                    label,
                    path,
                    exc,
                )
                continue
            desc = str(entities.get("desc", "") or "").lower()
            if desc.startswith("preproc"):
                acquisition = str(entities.get("acq", "") or "")
                acquisition_key = (
                    acquisition.replace("-", "").replace("_", "").lower()
                )
                if acquisition_key != label.lower():
                    continue
            json_path = path.with_suffix("").with_suffix(".json")
            cached_series = reuse_path_if_exists(
                path,
                entities,
                readable=True,
                json_path=json_path if json_path.exists() else None,
            )
            if cached_series is None:
                self.logger.warning(
                    "Ignoring existing %s preprocessed series that could not be read: %s",
                    label,
                    path,
                )
                continue
            existing.append(cached_series)

        if existing:
            self.logger.info(
                "Skipping %s preprocessing (found existing cached preprocessed series: %s).",
                label,
                ", ".join(path.img.name for path in existing),
            )
        return existing

    def _cleanup_exclusion_outputs(self, anat_out_dir: Path) -> None:
        """
        Remove chunked relaxometry outputs and ANTs side-products from the final
        anat derivatives directory.
        """
        if not anat_out_dir.exists():
            return

        patterns = [
            "*desc-preproc_chunk-*_VFA*",
            "*desc-SPGRpreproc_chunk-*",
            "*desc-SSFPpreproc_chunk-*",
            "*chunk-*_ants_*",
        ]
        targets: list[Path] = []
        seen: set[Path] = set()
        for pattern in patterns:
            for path in anat_out_dir.glob(pattern):
                if path not in seen:
                    seen.add(path)
                    targets.append(path)

        if targets:
            self._cleanup_paths(sorted(targets, key=lambda path: len(path.parts), reverse=True))

    @staticmethod
    def _chunk_sidecar_artifacts(img_path: Path) -> list[Path]:
        prefix = img_path.parent / f"{get_nifti_stem(img_path)}_ants_"
        return sorted(prefix.parent.glob(f"{prefix.name}*"), key=lambda path: len(path.parts), reverse=True)

    def _collapse_chunked_series(
        self,
        images: list[ImageFile],
        *,
        output_dir: Path,
        modality_label: str,
        force_merge: bool = False,
    ) -> list[ImageFile]:
        if not images:
            return images

        has_chunked_inputs = any(img.entities.get("chunk") for img in images)
        if not force_merge and not has_chunked_inputs:
            return images

        source_images = sorted(images, key=lambda img: str(img.entities.get("chunk", img.img.name)))
        out_entities = dict(source_images[0].entities)
        out_entities.pop("chunk", None)
        suffix = out_entities.get("suffix") or "VFA"
        out_path = output_dir / build_bids_name(out_entities, suffix=suffix)
        out_json = out_path.with_suffix("").with_suffix(".json")

        rebuild = True
        if out_path.exists():
            newest_source = max(img.img.stat().st_mtime for img in source_images if img.img.exists())
            rebuild = newest_source > out_path.stat().st_mtime or not out_json.exists()

        if rebuild:
            if len(source_images) == 1:
                shutil.copy2(source_images[0].img, out_path)
            else:
                fslmerge(source_images, out_path, dimension="t")

            payload = self._aggregate_series_json_payload(source_images)
            payload["SeriesConsolidation"] = {
                "modality": modality_label,
                "source_count": len(source_images),
                "from_chunked_inputs": has_chunked_inputs,
            }
            out_json.parent.mkdir(parents=True, exist_ok=True)
            with out_json.open("w") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")

        result_json = out_json if out_json.exists() else None
        consolidated = ImageFile(img=out_path, entities=out_entities, json=result_json)

        if not self.config.get("save_intermediates", False):
            cleanup_targets: list[Path] = []
            for img in source_images:
                if img.img != out_path:
                    cleanup_targets.append(img.img)
                    cleanup_targets.extend(self._chunk_sidecar_artifacts(img.img))
                img_json = getattr(img, "json", None)
                if img_json and hasattr(img_json, "exists") and Path(img_json) != out_json:
                    cleanup_targets.append(Path(img_json))
            self._cleanup_paths(cleanup_targets)

        self.logger.info(
            "Collapsed %d %s chunk(s) into canonical preprocessed series: %s",
            len(source_images),
            modality_label,
            out_path.name,
        )
        return [consolidated]

    def _preprocess_images(self, img_list: list[ImageFile], modality_name: str, output_dir: Path) -> list[ImageFile]:
        """
        Apply preprocessing steps (reorient, denoise, degibbs) to a list of images.
        """
        processed_images = []
        for img in img_list:
            curr = img
            for step in self.steps:
                if isinstance(step, (DenoisingStep, GibbsUnringingStep, ReorientStep)):
                    self.advance_force_state(step)
                    force_step = self.is_forced()
                    curr = step(curr, output_dir=output_dir, force=force_step)
            processed_images.append(curr)
        return processed_images

    def _joint_spgr_ssfp_enabled(self) -> bool:
        """Return whether SPGR and SSFP should share denoising/Gibbs processing."""
        setting = self.relax_config.preprocessing.joint_spgr_ssfp
        if isinstance(setting, bool):
            return setting
        return bool((setting or {}).get("enabled", False))

    def _joint_preprocessing_signature(self) -> dict[str, object]:
        """Describe the enabled joint operations for cache validation."""
        signature: dict[str, object] = {}
        for step in self.steps:
            if isinstance(step, DenoisingStep):
                signature["denoising"] = step.method
                if step.method == "mppca":
                    signature["denoising_options"] = {
                        "patch_radius": step.patch_radius,
                        "pca_method": step.pca_method,
                        "mask_dilation": step.mask_dilation,
                        "preserve_outside_mask": step.preserve_outside_mask,
                    }
            elif isinstance(step, GibbsUnringingStep):
                signature["degibbs"] = step.method
        return signature

    @staticmethod
    def _joint_series_was_used(
        images: list[ImageFile], signature: dict[str, str] | None = None
    ) -> bool:
        """Identify compatible cached products from the joint SPGR/SSFP path."""
        if not images:
            return False
        for image in images:
            payload = RelaxometryWorkflow._load_json_payload(
                getattr(image, "json", None)
            )
            joint_metadata = payload.get("JointSPGRSSFPPreprocessing", {})
            if not joint_metadata.get("enabled"):
                return False
            if signature is not None and joint_metadata.get("configuration") != signature:
                return False
        return True

    @staticmethod
    def _four_dimensional_series(image: ImageFile, label: str):
        nii = nib.load(str(image.img))
        if len(nii.shape) != 4 or int(nii.shape[3]) < 1:
            raise ValueError(
                f"Joint SPGR/SSFP preprocessing requires one 4D {label} file; "
                f"got shape {nii.shape} for {image.img}."
            )
        return nii

    def _split_joint_spgr_ssfp(
        self,
        processed: ImageFile,
        spgr_source: ImageFile,
        ssfp_source: ImageFile,
        *,
        spgr_count: int,
        ssfp_count: int,
        output_dir: Path,
        operations: list[str],
        signature: dict[str, str],
    ) -> tuple[list[ImageFile], list[ImageFile]]:
        """Split a jointly processed stack at the original modality boundary."""
        processed_nii = nib.load(str(processed.img))
        expected = spgr_count + ssfp_count
        if len(processed_nii.shape) != 4 or int(processed_nii.shape[3]) != expected:
            raise ValueError(
                "Joint SPGR/SSFP preprocessing changed the number of volumes: "
                f"expected {expected}, got {processed_nii.shape}."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        operation_desc = "joint" + "".join(
            operation[:1].upper() + operation[1:] for operation in operations
        )
        outputs: list[ImageFile] = []
        boundaries = (
            ("SPGR", spgr_source, 0, spgr_count),
            ("SSFP", ssfp_source, spgr_count, expected),
        )
        for label, source, start, stop in boundaries:
            entities = dict(source.entities)
            old_desc = str(entities.get("desc", "") or "")
            entities["desc"] = f"{old_desc}{operation_desc}"
            suffix = entities.get("suffix") or "VFA"
            out_path = output_dir / build_bids_name(entities, suffix=suffix)
            out_json = out_path.with_suffix("").with_suffix(".json")

            data = np.asanyarray(processed_nii.dataobj[..., start:stop])
            header = processed_nii.header.copy()
            header.set_data_shape(data.shape)
            nib.save(
                nib.Nifti1Image(data, processed_nii.affine, header),
                str(out_path),
            )

            payload = self._load_json_payload(getattr(source, "json", None))
            payload["JointSPGRSSFPPreprocessing"] = {
                "enabled": True,
                "modality": label,
                "operations": operations,
                "configuration": signature,
                "combined_source": str(processed.img),
                "combined_volume_count": expected,
                "volume_range": [start, stop],
            }
            with out_json.open("w") as f:
                json.dump(payload, f, indent=2)
                f.write("\n")
            outputs.append(ImageFile(img=out_path, entities=entities, json=out_json))

        return [outputs[0]], [outputs[1]]

    def _preprocess_joint_spgr_ssfp(
        self,
        spgr_files: list[ImageFile],
        ssfp_files: list[ImageFile],
        output_dir: Path,
    ) -> tuple[list[ImageFile], list[ImageFile]]:
        """Jointly denoise/unring one native 4D SPGR stack and one SSFP stack."""
        if len(spgr_files) != 1 or len(ssfp_files) != 1:
            raise ValueError(
                "Joint SPGR/SSFP preprocessing requires exactly one 4D SPGR "
                f"file and one 4D SSFP file; got {len(spgr_files)} SPGR and "
                f"{len(ssfp_files)} SSFP files."
            )

        # Header-only reorientation remains modality-specific and precedes the
        # joint operations so both inputs reach concatenation in one grid.
        reoriented: list[ImageFile] = []
        for source in (spgr_files[0], ssfp_files[0]):
            current = source
            for step in self.steps:
                if isinstance(step, ReorientStep):
                    self.advance_force_state(step)
                    current = step(
                        current,
                        output_dir=output_dir,
                        force=self.is_forced(),
                    )
            reoriented.append(current)
        spgr_source, ssfp_source = reoriented

        spgr_nii = self._four_dimensional_series(spgr_source, "SPGR")
        ssfp_nii = self._four_dimensional_series(ssfp_source, "SSFP")
        if spgr_nii.shape[:3] != ssfp_nii.shape[:3] or not np.allclose(
            spgr_nii.affine, ssfp_nii.affine, rtol=1e-5, atol=1e-5
        ):
            raise ValueError(
                "Joint SPGR/SSFP preprocessing requires matching native spatial "
                "shape and affine; interpolation before denoising is not allowed."
            )

        spgr_count = int(spgr_nii.shape[3])
        ssfp_count = int(ssfp_nii.shape[3])
        joint_dir = output_dir / "joint_spgr_ssfp"
        joint_dir.mkdir(parents=True, exist_ok=True)
        entities = dict(spgr_source.entities)
        entities.pop("acq", None)
        entities.pop("chunk", None)
        entities["desc"] = "SPGRSSFPjoint"
        entities["suffix"] = entities.get("suffix") or "VFA"
        joint_path = joint_dir / build_bids_name(entities)
        joint_json = joint_path.with_suffix("").with_suffix(".json")

        source_paths = (Path(spgr_source.img), Path(ssfp_source.img))
        rebuild = (
            not joint_path.exists()
            or not joint_json.exists()
            or max(path.stat().st_mtime for path in source_paths)
            > joint_path.stat().st_mtime
        )
        if rebuild:
            joint_data = np.concatenate(
                (
                    np.asanyarray(spgr_nii.dataobj),
                    np.asanyarray(ssfp_nii.dataobj),
                ),
                axis=3,
            )
            header = spgr_nii.header.copy()
            header.set_data_shape(joint_data.shape)
            nib.save(nib.Nifti1Image(joint_data, spgr_nii.affine, header), joint_path)
            with joint_json.open("w") as f:
                json.dump(
                    {
                        "Sources": [str(path) for path in source_paths],
                        "SPGRVolumeCount": spgr_count,
                        "SSFPVolumeCount": ssfp_count,
                    },
                    f,
                    indent=2,
                )
                f.write("\n")

        current = ImageFile(img=joint_path, entities=entities, json=joint_json)
        operations: list[str] = []
        signature = self._joint_preprocessing_signature()
        for step in self.steps:
            if isinstance(step, (DenoisingStep, GibbsUnringingStep)):
                self.advance_force_state(step)
                current = step(
                    current,
                    output_dir=joint_dir,
                    force=self.is_forced(),
                )
                operations.append(
                    "denoised" if isinstance(step, DenoisingStep) else "Gibbs"
                )

        if not operations:
            raise ValueError(
                "Joint SPGR/SSFP preprocessing is enabled, but neither denoising "
                "nor Gibbs correction is enabled."
            )

        self.logger.info(
            "Jointly preprocessed %d SPGR and %d SSFP volumes with: %s",
            spgr_count,
            ssfp_count,
            ", ".join(operations),
        )
        return self._split_joint_spgr_ssfp(
            current,
            spgr_source,
            ssfp_source,
            spgr_count=spgr_count,
            ssfp_count=ssfp_count,
            output_dir=joint_dir / "split",
            operations=operations,
            signature=signature,
        )

    def _publish_preprocessed_series(
        self,
        images: list[ImageFile],
        *,
        anat_out_dir: Path,
        modality_label: str,
    ) -> list[ImageFile]:
        """Copy final relaxometry preprocessing products into derivatives/anat."""
        if not images:
            return []

        anat_out_dir.mkdir(parents=True, exist_ok=True)
        published: list[ImageFile] = []
        for image in images:
            entities = RelaxometryMotionCorrectionStep._preprocessed_entities(
                image, modality_label
            )
            suffix = entities.get("suffix") or image.entities.get("suffix") or "VFA"
            entities["suffix"] = suffix
            destination = anat_out_dir / build_bids_name(entities, suffix=suffix)
            source = Path(image.img)

            if not source.exists():
                raise FileNotFoundError(
                    f"Final {modality_label} preprocessed image is missing: {source}"
                )

            publish_file(source, destination)

            source_json = getattr(image, "json", None)
            destination_json = destination.with_suffix("").with_suffix(".json")
            published_json = None
            if source_json and Path(source_json).exists():
                source_json = Path(source_json)
                publish_file(source_json, destination_json)
                published_json = destination_json
            elif destination_json.exists():
                published_json = destination_json

            published.append(
                ImageFile(
                    img=destination,
                    entities=entities,
                    json=published_json,
                )
            )

        self.logger.info(
            "Saved %d final preprocessed %s series to %s",
            len(published),
            modality_label,
            anat_out_dir,
        )
        return published

    def _publish_motion_index(
        self,
        moco_step: RelaxometryMotionCorrectionStep | None,
        *,
        anat_out_dir: Path,
        intermediate_dir: Path,
        reference: ImageFile,
        context: dict,
    ) -> Path | None:
        """Combine per-series motion tables into one subject-level derivative.

        Writes ``sub-<label>[_ses-<label>]_desc-relaxmotion_timeseries.tsv`` and
        its JSON sidecar (column descriptions and mean/max absolute and
        relative RMS) to ``anat/``. Optional: runs only when
        ``preprocessing.motion_correction.motion_index.enabled`` is true.
        """
        if moco_step is None or not moco_step.motion_index_enabled:
            return None

        entities = {
            "sub": context.get("subject"),
            "ses": context.get("session"),
            "desc": "relaxmotion",
        }
        table = anat_out_dir / build_bids_name(
            entities, suffix="timeseries", extension=".tsv"
        )
        sidecar = table.with_suffix(".json")

        # Tables from this call first, then any from a cached earlier run (the
        # workflow may skip SPGR/SSFP registration entirely when cached).
        sources = list(
            dict.fromkeys(
                [
                    *(Path(p) for p in moco_step.motion_tables),
                    *sorted(intermediate_dir.glob("*motion_timeseries.tsv")),
                ]
            )
        )
        if not sources:
            if table.exists():
                return table
            self.logger.warning(
                "Motion index requested, but cached motion correction predates it. "
                "Re-run from motion_correction to compute it."
            )
            return None

        rows: list[dict] = []
        for source in sources:
            if Path(source).exists():
                rows.extend(relax_motion_index.read_motion_table(Path(source)))
        if not rows:
            return None

        summary = relax_motion_index.summarize(rows)
        relax_motion_index.write_motion_table(rows, table)
        relax_motion_index.write_motion_sidecar(
            sidecar,
            summary=summary,
            method=moco_step.method,
            radius_mm=moco_step.motion_index_radius,
            reference=Path(reference.img).name,
        )
        overall = summary["Overall"]
        context["relaxometry_motion"] = summary
        context.setdefault("qc_metrics", {}).update(
            {
                "Relax_Motion_Abs_mm": overall["MeanAbsoluteRMS_mm"],
                "Relax_Motion_Rel_mm": overall["MeanRelativeRMS_mm"],
            }
        )
        self.logger.info(
            "Relaxometry motion index: mean abs %.3f mm, mean rel %s mm -> %s",
            overall["MeanAbsoluteRMS_mm"] or 0.0,
            f"{overall['MeanRelativeRMS_mm']:.3f}"
            if overall["MeanRelativeRMS_mm"] is not None
            else "n/a",
            table.name,
        )
        return table

    def _run_motion_correction(
        self,
        spgr_pre: list[ImageFile],
        ssfp_pre: list[ImageFile],
        ir_pre: list[ImageFile],
        intermediate_dir: Path,
        ref_img: ImageFile,
    ):
        """
        Run motion correction step on SPGR, SSFP, and IR images.
        """
        moco_step = next(
            (
                s
                for s in self.steps
                if isinstance(s, RelaxometryMotionCorrectionStep)
            ),
            None,
        )

        spgr_moco = spgr_pre
        ssfp_moco = ssfp_pre
        ir_moco = None

        if moco_step:
            self.advance_force_state(moco_step)
            force_moco = self.is_forced()
            spgr_moco = moco_step(
                spgr_pre,
                output_dir=intermediate_dir,
                reference_image=ref_img,
                modality="SPGR",
                force=force_moco,
            )
            if ssfp_pre:
                cross_reference = ref_img
                if (
                    moco_step.method == "ants"
                    and moco_step._ssfp_two_stage_enabled("SSFP")
                    and moco_step._aligned_templates_enabled()
                ):
                    template_cfg = moco_step._aligned_templates_config()
                    spgr_template = intermediate_dir / "spgr_aligned_template.nii.gz"
                    moco_step._build_aligned_template(
                        spgr_moco,
                        spgr_template,
                        mode=template_cfg.get("mode", "median"),
                        normalize=bool(template_cfg.get("normalize", True)),
                        index=int(template_cfg.get("index", 0)),
                    )
                    cross_reference = ImageFile(
                        img=spgr_template,
                        entities={**ref_img.entities, "desc": "SPGRalignedTemplate"},
                    )
                    self.logger.info(
                        "Built within-aligned SPGR template for SSFP registration: %s",
                        spgr_template.name,
                    )
                ssfp_moco = moco_step(
                    ssfp_pre,
                    output_dir=intermediate_dir,
                    reference_image=ref_img,
                    modality="SSFP",
                    force=force_moco,
                    cross_reference_image=cross_reference,
                )
            if ir_pre:
                ir_moco = moco_step(
                    ir_pre,
                    output_dir=intermediate_dir,
                    reference_image=ref_img,
                    modality="IR-SPGR",
                    force=force_moco,
                )
        return spgr_moco, ssfp_moco, ir_moco

    def _update_study_tracker(self, context: dict, output_dir: Path) -> None:
        """Update the study-wide tracker with relaxometry results."""
        if not self.config.get('tracker.enabled', False):
            return
        try:
            context['study_name'] = self.config.get('study_name')
            tracking = TrackingStep(self.config, self.logger)
            tracking.run(context, output_dir)
        except Exception as e:
            self.logger.warning(f"Relaxometry tracker update failed: {e}")

    def _run_brain_masking(
        self,
        ref_img: ImageFile,
        anat_out_dir: Path,
        intermediate_dir: Path,
        context: dict,
        preproc_cfg: RelaxometryPreprocConfig,
        relax_cfg: RelaxometryConfig,
    ):
        """
        Run brain masking on the reference image, managing output paths and context.
        """
        mask_cfg = preproc_cfg.brain_masking or relax_cfg.masking

        mask_method = mask_cfg.get("method", "fsl")
        mask_step = next((s for s in self.steps if isinstance(s, BrainMaskingStep)), None)

        if not mask_step:
            mask_step = BrainMaskingStep(self.config, self.logger, self.provenance, method=mask_method)

        subj = context.get("subject")
        sess = context.get("session")
        base_prefix = f"sub-{subj}"
        if sess:
            base_prefix += f"_ses-{sess}"

        target_mask_name = anat_out_dir / f"{base_prefix}_desc-brain-mask.nii.gz"

        self.advance_force_state(mask_step)
        force_masking = self.is_forced()
        mask_entities = {
            "sub": subj,
            "ses": sess,
            "desc": "brain",
            "suffix": "mask",
        }
        cached_mask = reuse_path_if_exists(
            target_mask_name,
            mask_entities,
            force=force_masking,
        )
        if cached_mask is not None:
            self.logger.info(f"Skipping Brain Masking (Exists): {target_mask_name}")
            mask_file = cached_mask.img
            # Fix any pre-existing 4D mask so downstream tools see a 3D binary volume.
            _m = nib.load(str(mask_file))
            if _m.ndim > 3:
                self.logger.warning(
                    f"Brain mask {mask_file.name} is {_m.ndim}D {_m.shape} — squeezing to 3D (volume 0)."
                )
                nib.save(_m.slicer[..., 0], str(mask_file))
            context["brain_mask"] = mask_file
        else:
            self.logger.info(f"Running Brain Masking on Reference: {ref_img.img.name}")
            _, mask_obj = mask_step(ref_img, output_dir=intermediate_dir, return_mask=True, force=force_masking)
            if mask_obj.img != target_mask_name:
                shutil.move(mask_obj.img, target_mask_name)
                mask_file = target_mask_name
            else:
                mask_file = mask_obj.img
            context["brain_mask"] = mask_file
            self.logger.info(f"Generated Brain Mask: {mask_file}")

    def _generate_params(
        self,
        spgr_moco: list[ImageFile],
        ssfp_moco: list[ImageFile],
        ir_final: list[ImageFile],
        anat_out_dir: Path,
        base_prefix: str,
    ) -> Path:
        """
        Generate acquisition parameters JSON file and return the path.
        """
        params_name = f"{base_prefix}_desc-AcqParams.json"
        params_json = anat_out_dir / params_name
        if self.config.get("skip_existing", False):
            self.advance_force_state("acqparams")
            if not self.is_forced() and params_json.is_file():
                timestamp = params_json.stat().st_mtime_ns
                inputs = (*spgr_moco, *ssfp_moco, *ir_final)
                if all(
                    path.stat().st_mtime_ns <= timestamp
                    for image in inputs
                    for path in (image.img, image.json)
                    if isinstance(path, Path) and path.is_file()
                ):
                    try:
                        existing = json.loads(params_json.read_text())
                    except (OSError, ValueError):
                        existing = None
                    if isinstance(existing, dict) and all(
                        key in existing
                        for key, images in (("SPGR", spgr_moco), ("SSFP", ssfp_moco), ("IRSPGR", ir_final))
                        if images
                    ):
                        self.logger.info("Reusing relaxometry acquisition parameters: %s", params_json.name)
                        return params_json
        generate_acq_params(spgr_moco, ssfp_moco, ir_final, output_path=params_json)
        return params_json

    def _run_b1_mapping(
        self,
        b1_files: list[ImageFile],
        b1_step: B1MappingStep | None,
        ref_img: ImageFile,
        fmap_out_dir: Path,
        fmap_inter_dir: Path,
    ) -> ImageFile | None:
        """
        Run B1 mapping if B1 files and step exist, with resume check.
        """
        b1_map = None
        self.advance_force_state(b1_step or "b1mapping")
        force_b1 = self.is_forced()
        existing_b1 = sorted(fmap_out_dir.glob("*TB1map.nii.gz"))
        cached_b1 = None
        if existing_b1:
            cached_b1 = reuse_path_if_exists(
                existing_b1[0],
                get_entities_from_path(existing_b1[0]),
                force=force_b1,
            )
        if cached_b1 is not None and self.config.get("skip_existing", False):
            self.logger.info(f"Skipping B1 Mapping (found existing final B1 map): {cached_b1.img.name}")
            b1_map = cached_b1
        elif b1_files and b1_step:
            curr_b1 = b1_files[0]
            b1_ref = None
            fmap_inter_dir.mkdir(parents=True, exist_ok=True)

            if cached_b1 is not None:
                self.logger.info(f"Found existing B1 Map: {cached_b1.img.name}")
                b1_map = cached_b1
            else:
                b1_map_inter = b1_step(
                    curr_b1, reference_image=ref_img, output_dir=fmap_inter_dir, b1_ref_image=b1_ref, force=force_b1
                )
                final_path = fmap_out_dir / b1_map_inter.img.name
                shutil.move(b1_map_inter.img, final_path)
                b1_map = ImageFile(img=final_path, entities=b1_map_inter.entities)
        return b1_map

    def _resolve_despot_dependencies(
        self,
        model_name: str,
        modeling_cfg: RelaxometryModelingConfig,
        despot1_results: dict[str, Path],
        ssfp_stack: Path | None,
        b1_path: Path | None,
    ) -> tuple[Path, Path]:
        """Resolve the shared SSFP, T1, and B1 requirements for a fit."""
        if ssfp_stack is None:
            raise ValueError(
                f"{model_name} requested, but no SSFP image was found."
            )

        t1_path = (
            despot1_results.get("t1")
            if modeling_cfg.despot1.get("enabled", False)
            else None
        )
        if not t1_path:
            raise ValueError(
                f"{model_name} requires a DESPOT1 T1 map, but none was produced."
            )

        despot_b1_path = (
            despot1_results.get("b1")
            if modeling_cfg.despot1.get("enabled", False)
            else None
        )
        if not despot_b1_path:
            despot_b1_path = b1_path
        if not despot_b1_path:
            raise ValueError(
                f"{model_name} requires a B1 map, but none was available "
                "from AFI/external B1 or DESPOT1-HIFI."
            )

        return t1_path, despot_b1_path

    def _build_model_fit_capabilities(
        self,
        modeling_cfg: RelaxometryModelingConfig,
        *,
        has_spgr: bool,
        has_ssfp: bool,
        has_irspgr: bool,
        has_b1: bool,
    ) -> dict[str, dict[str, Any]]:
        """Describe which DESPOT-family fits the available acquisitions support."""
        despot1_enabled = bool(modeling_cfg.despot1.get("enabled", False))
        use_hifi = bool(modeling_cfg.despot1.get("use_hifi", False))
        legacy_mcdespot = bool(modeling_cfg.despot2.get("mcdespot", False))
        requested = {
            "DESPOT1": despot1_enabled and not use_hifi,
            "DESPOT1HIFI": despot1_enabled and use_hifi,
            "DESPOT2": bool(modeling_cfg.despot2.get("enabled", False)),
            "DESPOT2FM": bool(modeling_cfg.despot2fm.get("enabled", False)),
            "mcDESPOT": bool(modeling_cfg.mcdespot.get("enabled", False))
            or legacy_mcdespot,
        }
        requirements = {
            "DESPOT1": {"SPGR": has_spgr, "B1": has_b1},
            "DESPOT1HIFI": {"SPGR": has_spgr, "IR-SPGR": has_irspgr},
            "DESPOT2": {
                "SPGR": has_spgr,
                "SSFP": has_ssfp,
                "B1 or IR-SPGR": has_b1 or has_irspgr,
            },
            "DESPOT2FM": {
                "SPGR": has_spgr,
                "SSFP": has_ssfp,
                "B1 or IR-SPGR": has_b1 or has_irspgr,
            },
            "mcDESPOT": {
                "SPGR": has_spgr,
                "SSFP": has_ssfp,
                "B1 or IR-SPGR": has_b1 or has_irspgr,
            },
        }
        capabilities: dict[str, dict[str, Any]] = {}
        for model_name, model_requirements in requirements.items():
            missing = [
                name for name, available in model_requirements.items() if not available
            ]
            capabilities[model_name] = {
                "requested": requested[model_name],
                "can_fit": not missing,
                "missing_inputs": missing,
            }
        return capabilities

    def _skip_unavailable_model(
        self,
        model_name: str,
        missing_requirements: list[str],
        fit_checks: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Record and report an enabled model that cannot be fit safely."""
        if fit_checks is not None:
            check = fit_checks.setdefault(model_name, {})
            check["can_fit"] = False
            check["missing_inputs"] = missing_requirements
            check["status"] = "skipped"
        self.logger.warning(
            "Skipping %s fitting; missing required input(s): %s.",
            model_name,
            ", ".join(missing_requirements),
        )

    @staticmethod
    def _model_cli_options(config: dict, exclude: set[str]) -> dict:
        return {
            key: value
            for key, value in (config or {}).items()
            if key not in exclude
        }

    def _expand_model_path(
        self,
        value: Any,
        *,
        subject: str,
        session: str | None,
    ) -> Path:
        """Expand subject/session and standard root placeholders in a model path."""
        template_values = {
            "subject": subject,
            "session": session or "",
            "sub": f"sub-{subject}",
            "ses": f"ses-{session}" if session else "",
            "subject_session": (
                f"sub-{subject}_ses-{session}" if session else f"sub-{subject}"
            ),
            "bids_dir": str(self.config.get("bids_dir") or ""),
            "output_dir": str(self.config.get("output_dir") or ""),
            "work_dir": str(self.config.get("work_dir") or ""),
        }
        try:
            return Path(str(value).format_map(template_values))
        except KeyError as exc:
            supported = ", ".join(f"{{{key}}}" for key in template_values)
            raise ValueError(
                f"Unknown placeholder {exc} in mcDESPOT F0 path. "
                f"Supported placeholders: {supported}."
            ) from exc

    def _resolve_mcdespot_f0(
        self,
        model_cfg: dict,
        modeling_results: dict[str, dict[str, Path]],
        *,
        subject: str,
        session: str | None,
        reference_file: Path,
    ) -> Path | None:
        """Resolve and validate an explicit or DESPOT2FM-derived F0 map."""
        configured = model_cfg.get("f0", model_cfg.get("f0_file"))
        fix_f0 = bool(model_cfg.get("fix-f0", model_cfg.get("fix_f0", False)))

        source = "configured"
        f0_path: Path | None = None
        if configured not in (None, ""):
            f0_path = self._expand_model_path(
                configured,
                subject=subject,
                session=session,
            )
        elif fix_f0:
            candidate = (modeling_results.get("DESPOT2FM", {}) or {}).get("F0")
            if candidate:
                f0_path = Path(candidate)
                source = "DESPOT2FM"

        if f0_path is None:
            if fix_f0:
                raise ValueError(
                    "mcDESPOT fix-f0 is enabled, but no F0 map was configured "
                    "and no existing or newly computed DESPOT2FM F0 map was found."
                )
            return None
        if not f0_path.is_file():
            raise ValueError(f"mcDESPOT F0 map does not exist: {f0_path}")

        try:
            f0_img = nib.load(str(f0_path))
            reference_img = nib.load(str(reference_file))
        except Exception as exc:
            raise ValueError(f"Unable to read mcDESPOT F0/reference image: {exc}") from exc
        if f0_img.shape[:3] != reference_img.shape[:3] or not np.allclose(
            f0_img.affine,
            reference_img.affine,
            rtol=1e-5,
            atol=1e-4,
        ):
            raise ValueError(
                "mcDESPOT F0 map must match the SSFP spatial grid: "
                f"F0 shape={f0_img.shape[:3]}, SSFP shape={reference_img.shape[:3]}."
            )

        self.logger.info("Using %s F0 map for mcDESPOT: %s", source, f0_path)
        return f0_path

    def _model_nthreads(self, config: dict) -> int:
        return int((config or {}).get("nthreads", self.config.get("n_cpus", 1)))

    def _required_model_metrics(self, model_name: str, model_cfg: dict) -> list[str]:
        metrics = dict.fromkeys(
            self._relax_model_specs()
            .get(model_name, {})
            .get("metrics", {})
            .values()
        )
        if model_name == "DESPOT2":
            metrics.pop("F0", None)  # F0 is an input to this model.
        if model_name == "mcDESPOT":
            if str(model_cfg.get("model", "2pool")).lower() != "3pool":
                for metric in ("VFcsf", "T1csf", "T2csf"):
                    metrics.pop(metric)
            if model_cfg.get("fix-f0", model_cfg.get("fix_f0", False)) and not model_cfg.get("f0-sd"):
                metrics.pop("F0")
            if model_cfg.get("no-exchange", False):
                metrics.pop("Tau")
        if str(model_cfg.get("scale-to-mean", False)).lower() == "true":
            metrics.pop("M0", None)
        if model_cfg.get("save-rates", False):
            if model_name in {"DESPOT1", "DESPOT1HIFI"}:
                metrics["R1"] = None
            if model_name in {"DESPOT2", "DESPOT2FM"}:
                metrics["R2"] = None
        return list(metrics)

    def _raw_results_from_existing(
        self,
        model_name: str,
        modeling_results: dict[str, dict[str, Path]],
    ) -> dict[str, Path]:
        spec = self._relax_model_specs().get(model_name, {})
        reverse_metrics = {
            canonical: raw
            for raw, canonical in spec.get("metrics", {}).items()
        }
        return {
            reverse_metrics.get(
                metric_name,
                self._normalize_analysis_token(metric_name),
            ): metric_path
            for metric_name, metric_path in modeling_results.get(
                model_name,
                {},
            ).items()
        }

    @staticmethod
    def _model_has_metrics(
        model_name: str,
        required_metrics: list[str],
        modeling_results: dict[str, dict[str, Path]],
        dependencies: tuple[Path | None, ...] = (),
    ) -> bool:
        existing = modeling_results.get(model_name, {})
        sources = [Path(path) for path in dependencies if path is not None]
        if not all(path.is_file() for path in sources):
            return False
        latest_input = max((path.stat().st_mtime_ns for path in sources), default=0)
        for metric in required_metrics:
            path = existing.get(metric)
            if not path or not Path(path).is_file() or Path(path).stat().st_mtime_ns < latest_input:
                return False
            try:
                nib.load(path)
            except (OSError, nib.filebasedimages.ImageFileError):
                return False
        return True

    def _fit_despot1_model(
        self,
        modeling_cfg,
        spgr_stack: Path,
        irspgr_stack: Path | None,
        b1_path: Path | None,
        params_json: Path,
        fit_out_dir: Path,
        mask_file: Path | None,
        base_prefix: str,
        skip_existing: bool,
        fitted_maps: dict[str, ImageFile],
        modeling_results: dict[str, dict[str, Path]],
        fit_checks: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Path]:
        despot1_cfg = dict(modeling_cfg.despot1 or {})
        if not despot1_cfg.get("enabled", False):
            return {}

        use_hifi = despot1_cfg.get("use_hifi", False)
        smoothing_fwhm = float(despot1_cfg.get("b1_smoothing_fwhm", 0.0))
        if not np.isfinite(smoothing_fwhm) or smoothing_fwhm < 0:
            raise ValueError("b1_smoothing_fwhm must be finite and nonnegative (mm)")
        if smoothing_fwhm and not use_hifi:
            raise ValueError("b1_smoothing_fwhm requires despot1.use_hifi: true")
        model_name = "DESPOT1HIFI" if use_hifi else "DESPOT1"
        required_metrics = self._required_model_metrics(model_name, despot1_cfg)
        if skip_existing and self._model_has_metrics(
            model_name,
            required_metrics,
            modeling_results,
            dependencies=(params_json, None if use_hifi else b1_path, mask_file),
        ):
            self.logger.info(
                "Skipping %s fitting (found complete existing output set: %s).",
                model_name,
                ", ".join(required_metrics),
            )
            return self._raw_results_from_existing(
                model_name,
                modeling_results,
            )

        if use_hifi and irspgr_stack is None:
            self._skip_unavailable_model(
                "DESPOT1HIFI", ["IR-SPGR"], fit_checks
            )
            return {}
        if not use_hifi and b1_path is None:
            self._skip_unavailable_model("DESPOT1", ["B1"], fit_checks)
            return {}

        self.logger.info("Starting %s fitting.", model_name)
        algo = despot1_cfg.get("algo", "lsq")
        nthreads = self._model_nthreads(despot1_cfg)
        verbose = bool(despot1_cfg.get("verbose", False))
        extra_options = self._model_cli_options(
            despot1_cfg,
            {
                "enabled",
                "use_hifi",
                "b1_smoothing_fwhm",
                "algo",
                "nthreads",
                "verbose",
            },
        )
        if use_hifi:
            results = fit_despot1_hifi(
                spgr_file=spgr_stack,
                irspgr_file=irspgr_stack,
                params_file=params_json,
                out_dir=fit_out_dir,
                mask_file=mask_file,
                out_base=f"{base_prefix}_model-DESPOT1HIFI",
                b1_smoothing_fwhm=smoothing_fwhm,
                work_dir=(
                    Path(self.config.get("work_dir")).joinpath(
                        *base_prefix.split("_"), "anat", "hifi_unsmoothed"
                    )
                    if self.config.get("work_dir") else None
                ),
                algo=algo,
                nthreads=nthreads,
                verbose=verbose,
                extra_options=extra_options,
            )
        else:
            results = fit_despot1(
                spgr_file=spgr_stack,
                params_file=params_json,
                out_dir=fit_out_dir,
                b1_file=b1_path,
                mask_file=mask_file,
                out_base=f"{base_prefix}_model-DESPOT1",
                algo=algo,
                nthreads=nthreads,
                verbose=verbose,
                extra_options=extra_options,
            )
        self._record_model_results(
            model_name=model_name,
            raw_results=results,
            fitted_maps=fitted_maps,
            modeling_results=modeling_results,
        )
        if fit_checks is not None:
            fit_checks[model_name].update(
                {"can_fit": True, "missing_inputs": [], "status": "fit"}
            )
        return results

    def _fit_downstream_despot_models(
        self,
        modeling_cfg,
        spgr_stack: Path,
        ssfp_stack: Path | None,
        b1_path: Path | None,
        despot1_results: dict[str, Path],
        params_json: Path,
        fit_out_dir: Path,
        mask_file: Path | None,
        base_prefix: str,
        skip_existing: bool,
        fitted_maps: dict[str, ImageFile],
        modeling_results: dict[str, dict[str, Path]],
        context: dict | None = None,
        fit_checks: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        for spec in DESPOT_SPECS:
            model_cfg = dict(getattr(modeling_cfg, spec.cfg_attr, {}) or {})
            if spec.name == "mcDESPOT":
                legacy_enabled = bool(
                    getattr(modeling_cfg, "despot2", {}).get("mcdespot", False)
                )
                if legacy_enabled:
                    self.logger.warning(
                        "relaxometry.modeling.despot2.mcdespot is deprecated. "
                        "Use relaxometry.modeling.mcdespot.enabled instead."
                    )
                    model_cfg.setdefault("enabled", True)

            if not model_cfg.get("enabled", False):
                continue

            missing_requirements: list[str] = []
            if ssfp_stack is None:
                missing_requirements.append("SSFP")
            if not despot1_results.get("t1"):
                missing_requirements.append("DESPOT1 T1 map")
            if not (despot1_results.get("b1") or b1_path):
                missing_requirements.append("B1 map or DESPOT1-HIFI B1 map")
            if missing_requirements:
                self._skip_unavailable_model(
                    spec.name, missing_requirements, fit_checks
                )
                continue

            t1_path, despot_b1_path = self._resolve_despot_dependencies(
                spec.name,
                modeling_cfg,
                despot1_results,
                ssfp_stack,
                b1_path,
            )
            required_metrics = self._required_model_metrics(spec.name, model_cfg)
            if skip_existing and self._model_has_metrics(
                spec.name,
                required_metrics,
                modeling_results,
                dependencies=(params_json, t1_path, despot_b1_path, mask_file),
            ):
                self.logger.info(
                    "Skipping %s fitting (found complete existing output set: %s).",
                    spec.name,
                    ", ".join(required_metrics),
                )
                continue

            self.logger.info("Starting %s fitting.", spec.name)
            excluded_options = {
                "enabled",
                "algo",
                "nthreads",
                "verbose",
                *spec.extra_excludes,
            }
            if spec.name == "mcDESPOT":
                excluded_options.update({"f0", "f0_file", "fix_f0"})
            extra_options = self._model_cli_options(
                model_cfg,
                excluded_options,
            )
            if (
                spec.name == "mcDESPOT"
                and "fix_f0" in model_cfg
                and "fix-f0" not in extra_options
            ):
                extra_options["fix-f0"] = bool(model_cfg["fix_f0"])
            fit_kwargs = {
                "ssfp_file": ssfp_stack,
                "t1_file": t1_path,
                "b1_file": despot_b1_path,
                "params_file": params_json,
                "out_dir": fit_out_dir,
                "mask_file": mask_file,
                "out_base": f"{base_prefix}_model-{spec.name}",
                "algo": model_cfg.get("algo", spec.default_algo),
                "nthreads": self._model_nthreads(model_cfg),
                "verbose": bool(model_cfg.get("verbose", False)),
                "extra_options": extra_options,
            }
            if spec.include_spgr:
                fit_kwargs["spgr_file"] = spgr_stack
            if spec.supports_cuda:
                fit_kwargs["cuda"] = bool(model_cfg.get("cuda", False))
            if spec.name == "mcDESPOT":
                run_context = context or {}
                subject = str(
                    run_context.get("subject")
                    or base_prefix.removeprefix("sub-").split("_ses-", 1)[0]
                )
                session = run_context.get("session")
                if session is None and "_ses-" in base_prefix:
                    session = base_prefix.split("_ses-", 1)[1]
                resolved_f0 = self._resolve_mcdespot_f0(
                    model_cfg,
                    modeling_results,
                    subject=subject,
                    session=session,
                    reference_file=ssfp_stack,
                )
                if resolved_f0 is not None:
                    fit_kwargs["f0_file"] = resolved_f0

            raw_results = spec.fit_fn(**fit_kwargs)
            self._record_model_results(
                model_name=spec.name,
                raw_results=raw_results,
                fitted_maps=fitted_maps,
                modeling_results=modeling_results,
            )
            if fit_checks is not None:
                fit_checks[spec.name].update(
                    {"can_fit": True, "missing_inputs": [], "status": "fit"}
                )

    def _run_model_fitting(
        self,
        context: dict,
        spgr_moco: list[ImageFile],
        ssfp_moco: list[ImageFile],
        ir_final: list[ImageFile],
        params_json: Path,
        fit_out_dir: Path,
        mask_file: Path | None,
        b1_map: ImageFile | None,
        base_prefix: str,
    ) -> tuple[dict[str, ImageFile], dict[str, dict[str, Path]]]:
        """
        Run model fitting for DESPOT1, DESPOT1 HIFI, DESPOT2, DESPOT2FM, mcDESPOT if enabled.

        Returns flat fitted map handles plus structured modeling results.
        """
        fitted_maps: dict[str, ImageFile] = {}
        modeling_results: dict[str, dict[str, Path]] = {}
        modeling_cfg = self.relax_config.modeling
        despot1_results: dict[str, Path] = {}
        force_modeling = bool(
            self.config.get("force", False)
            or self.config.get("force_run", False)
            or self.config.get("force_rerun", False)
        )
        if not force_modeling:
            self.advance_force_state("modeling")
            force_modeling = self.is_forced()
        skip_existing = bool(self.config.get("skip_existing", False)) and not force_modeling
        if modeling_cfg.despot1.get("enabled") and modeling_cfg.despot1.get("use_hifi"):
            expected_fwhm = float(modeling_cfg.despot1.get("b1_smoothing_fwhm", 0.0))
            settings_file = fit_out_dir / f"{base_prefix}_model-DESPOT1HIFI_B1.json"
            try:
                previous_fwhm = json.loads(settings_file.read_text()).get("B1SmoothingFWHM", 0.0)
            except (OSError, ValueError):
                previous_fwhm = 0.0
            if previous_fwhm != expected_fwhm:
                # T1/B1 changes invalidate every dependent DESPOT fit too.
                skip_existing = False

        # Ensure output directory exists
        fit_out_dir.mkdir(parents=True, exist_ok=True)
        for existing_model_dir in self._candidate_model_dirs(fit_out_dir, context):
            self._backfill_model_results(existing_model_dir, fitted_maps, modeling_results)

        input_dir = fit_out_dir / "inputs"
        created_temp_inputs = False
        cleanup_temp_inputs = not self.config.get("save_intermediates", False)

        def _stack_inputs(images: list[ImageFile], stem: str) -> Path | None:
            nonlocal created_temp_inputs
            if not images:
                return None
            if len(images) == 1:
                return images[0].img
            if not created_temp_inputs:
                input_dir.mkdir(parents=True, exist_ok=True)
                created_temp_inputs = True
            merged_path = input_dir / f"{base_prefix}_{stem}.nii.gz"
            return fslmerge(images, merged_path, dimension="t")

        try:
            spgr_stack = _stack_inputs(spgr_moco, "desc-spgrStack_VFA")
            ssfp_stack = _stack_inputs(ssfp_moco, "desc-ssfpStack_VFA")
            irspgr_stack = _stack_inputs(ir_final, "desc-irspgrStack_VFA")
            b1_path = b1_map.img if isinstance(b1_map, ImageFile) else b1_map

            if spgr_stack is None:
                raise ValueError("DESPOT fitting requires at least one SPGR image.")

            fit_checks = self._build_model_fit_capabilities(
                modeling_cfg,
                has_spgr=spgr_stack is not None,
                has_ssfp=ssfp_stack is not None,
                has_irspgr=irspgr_stack is not None,
                has_b1=b1_path is not None,
            )
            context["model_fit_capabilities"] = fit_checks

            despot1_results = self._fit_despot1_model(
                modeling_cfg,
                spgr_stack,
                irspgr_stack,
                b1_path,
                params_json,
                fit_out_dir,
                mask_file,
                base_prefix,
                skip_existing,
                fitted_maps,
                modeling_results,
                fit_checks,
            )
            self._fit_downstream_despot_models(
                modeling_cfg,
                spgr_stack,
                ssfp_stack,
                b1_path,
                despot1_results,
                params_json,
                fit_out_dir,
                mask_file,
                base_prefix,
                skip_existing,
                fitted_maps,
                modeling_results,
                context,
                fit_checks,
            )
        finally:
            if created_temp_inputs and cleanup_temp_inputs and input_dir.exists():
                shutil.rmtree(input_dir, ignore_errors=True)

        for existing_model_dir in self._candidate_model_dirs(fit_out_dir, context):
            self._backfill_model_results(existing_model_dir, fitted_maps, modeling_results)
        for metrics in modeling_results.values():
            for map_path in metrics.values():
                ensure_model_map_description(Path(map_path))
        context["fitted_maps"] = fitted_maps
        context["modeling_results"] = modeling_results
        context["models_skipped"] = {
            name: check["missing_inputs"]
            for name, check in context.get("model_fit_capabilities", {}).items()
            if check.get("requested") and check.get("status") == "skipped"
        }
        return fitted_maps, modeling_results

    def _run_postprocessing_and_stats(
        self,
        context: dict,
        fit_out_dir: Path,
        analysis_out_dir: Path,
        ref_img: ImageFile,
        modeling_results: dict[str, dict[str, Path]],
        base_prefix: str,
    ) -> dict[str, Path]:
        """
        Run atlas registration and ROI statistics extraction for selected relaxometry maps.

        Atlas and statistics directories are written under ``analysis_out_dir`` (the
        modality root, e.g. ``anat/``) so that the layout mirrors the diffusion pipeline:
            anat/
              models/        <- fitted maps
              normalization/ <- warped maps
              atlases/       <- registered atlas labels   (analysis_out_dir / "atlases")
              statistics/    <- per-ROI CSV files         (analysis_out_dir / "statistics")

        Atlas registration always uses native-space metric maps as the source of
        quantitative values — normalized (standard-space) maps are produced separately
        for group analysis only.  Atlases are registered from template space to native
        subject space using the SPGR reference as the fixed image; when a brain mask is
        available, a skull-stripped version of the SPGR reference is used to improve
        alignment with brain-only MNI templates.  Falls back to the unmasked SPGR
        reference if masking fails or no mask exists.
        """
        stats_results: dict[str, Path] = {}
        analysis_cfg = self.relax_config.analysis or {}

        if analysis_cfg.get("enabled", False):
            atlas_reg_step = next((s for s in self.steps if isinstance(s, AtlasRegistrationStep)), None)
            stats_extract_step = next((s for s in self.steps if isinstance(s, StatsExtractionStep)), None)

            # Use a skull-stripped SPGR reference as the fixed image for atlas registration
            # when a brain mask is available. Removing the skull improves alignment with
            # brain-only MNI templates and avoids scalp tissue pulling the registration off.
            # Falls back to the unmasked SPGR reference if masking fails or no mask exists.
            analysis_ref = ref_img
            brain_mask_path = context.get("brain_mask")
            if brain_mask_path and Path(brain_mask_path).exists():
                masked_ref_path = analysis_out_dir / f"{base_prefix}_desc-spgrrefMasked_VFA.nii.gz"
                if not masked_ref_path.exists():
                    try:
                        ref_nii = nib.load(str(ref_img.img))
                        mask_nii = nib.load(str(brain_mask_path))
                        masked_data = (ref_nii.get_fdata() * mask_nii.get_fdata()).astype(np.float32)
                        nib.save(nib.Nifti1Image(masked_data, ref_nii.affine, ref_nii.header), str(masked_ref_path))
                        self.logger.info(f"Created skull-stripped SPGR reference for atlas registration: {masked_ref_path.name}")
                    except Exception as _e:
                        self.logger.warning(f"Could not create skull-stripped SPGR reference for atlas registration: {_e}")
                        masked_ref_path = None
                if masked_ref_path and masked_ref_path.exists():
                    analysis_ref = ImageFile(img=masked_ref_path, entities=ref_img.entities)

            analysis_context = self._build_analysis_context(context, analysis_ref, modeling_results)

            if not analysis_context.get("modeling_results"):
                self.logger.warning("Relaxometry analysis is enabled, but no fitted maps were selected for atlas/statistics analysis.")
            elif atlas_reg_step and stats_extract_step:
                self.logger.info("Running relaxometry atlas registration and ROI statistics extraction.")
                # Use analysis_out_dir (anat root) so atlases/ and statistics/ land
                # alongside models/ and normalization/, matching the diffusion layout.
                self.advance_force_state(atlas_reg_step)
                atlas_reg_step.run(
                    analysis_context,
                    analysis_out_dir,
                    force=self.is_forced(),
                )
                self.advance_force_state(stats_extract_step)
                stats_extract_step.run(
                    analysis_context,
                    analysis_out_dir,
                    force=self.is_forced(),
                )
                stats_results.update(analysis_context.get("roi_stats_files", {}))
                context["segmentations"] = analysis_context.get("segmentations", {})
                context["roi_stats_files"] = analysis_context.get("roi_stats_files", {})
                context["roi_stats"] = stats_results
                if analysis_context.get("roi_stats_combined_csv"):
                    context["roi_stats_combined_csv"] = analysis_context["roi_stats_combined_csv"]
                if analysis_context.get("roi_stats_combined_tsv"):
                    context["roi_stats_combined_tsv"] = analysis_context["roi_stats_combined_tsv"]
            else:
                self.logger.warning("Relaxometry analysis is enabled, but atlas/statistics steps are not available. Skipping post-fit analysis.")
        else:
            self.logger.debug("Relaxometry atlas registration/statistics analysis is disabled. Skipping post-fit analysis.")

        # Quality Control output if enabled
        if self.relax_config.qc.enabled:
            try:
                from ...lib.reporting.reporting_qc import generate_relaxometry_qc
                qc_path = fit_out_dir / f"{base_prefix}_qc_report.html"
                generate_relaxometry_qc(fit_out_dir, output_file=qc_path)
                context["qc_report"] = qc_path
                self.logger.info(f"Generated QC report at {qc_path}")
            except Exception as e:
                self.logger.warning(f"Failed to generate QC report: {e}")

        return stats_results

    def _run_normalization(
        self,
        context: dict,
        model_output_dir: Path,
    ) -> dict:
        """
        Run standard-space normalization on relaxometry fitted maps if enabled.
        """
        norm_cfg = self.relax_config.normalization or {}
        if not norm_cfg.get("enabled", False):
            self.logger.debug("Relaxometry normalization is disabled. Skipping standard-space normalization.")
            return context

        norm_step = next((s for s in self.steps if isinstance(s, NormalizationStep)), None)
        if not norm_step:
            self.logger.warning("Relaxometry normalization is enabled, but no normalization step is configured.")
            return context

        self.logger.info("Running relaxometry normalization to standard space.")
        self.advance_force_state(norm_step)
        force_norm = self.is_forced()
        return norm_step.run(context, model_output_dir, force=force_norm)

    def _apply_configured_exclusions(
        self,
        spgr_files: list[ImageFile],
        ssfp_files: list[ImageFile],
        preproc_cfg,
        intermediate_dir: Path,
        context: dict,
    ) -> tuple[list[ImageFile], list[ImageFile], set[int], set[int]]:
        exclude_cfg = getattr(preproc_cfg, "exclude_indices", {}) or {}
        spgr_exclude = self._normalize_exclude_indices(
            exclude_cfg.get("spgr"), "SPGR"
        )
        ssfp_exclude = self._normalize_exclude_indices(
            exclude_cfg.get("ssfp"), "SSFP"
        )

        if spgr_exclude:
            spgr_files = self._expand_modality_exclusions(
                spgr_files,
                modality_label="SPGR",
                exclude_indices=spgr_exclude,
                derived_dir=intermediate_dir / "excluded_inputs" / "spgr",
            )
        if ssfp_exclude:
            ssfp_files = self._expand_modality_exclusions(
                ssfp_files,
                modality_label="SSFP",
                exclude_indices=ssfp_exclude,
                derived_dir=intermediate_dir / "excluded_inputs" / "ssfp",
            )
        context["spgr_exclude_indices"] = spgr_exclude
        context["ssfp_exclude_indices"] = ssfp_exclude
        return spgr_files, ssfp_files, spgr_exclude, ssfp_exclude

    def _prepare_modeling_inputs(
        self,
        spgr_files: list[ImageFile],
        ssfp_files: list[ImageFile],
        irspgr_files: list[ImageFile],
        anat_out_dir: Path,
        intermediate_dir: Path,
        context: dict,
        spgr_exclude: set[int],
        ssfp_exclude: set[int],
    ) -> tuple[list[ImageFile], list[ImageFile], list[ImageFile], ImageFile]:
        existing_spgr_moco = self._find_existing_preprocessed_series(
            intermediate_dir, modality_label="SPGR", context=context
        ) or self._find_existing_preprocessed_series(
            anat_out_dir, modality_label="SPGR", context=context
        )
        existing_ssfp_moco = self._find_existing_preprocessed_series(
            intermediate_dir, modality_label="SSFP", context=context
        ) or self._find_existing_preprocessed_series(
            anat_out_dir, modality_label="SSFP", context=context
        )

        joint_enabled = self._joint_spgr_ssfp_enabled()
        joint_signature = self._joint_preprocessing_signature()
        reusable_joint_cache = (
            bool(joint_signature)
            and self._joint_series_was_used(existing_spgr_moco, joint_signature)
            and self._joint_series_was_used(existing_ssfp_moco, joint_signature)
        )
        if joint_enabled and not reusable_joint_cache:
            spgr_pre, ssfp_pre = self._preprocess_joint_spgr_ssfp(
                spgr_files, ssfp_files, intermediate_dir
            )
            existing_spgr_moco = []
            existing_ssfp_moco = []
        else:
            if not joint_enabled and (
                self._joint_series_was_used(existing_spgr_moco)
                or self._joint_series_was_used(existing_ssfp_moco)
            ):
                existing_spgr_moco = []
                existing_ssfp_moco = []
            spgr_pre = existing_spgr_moco or self._preprocess_images(
                spgr_files, "SPGR", intermediate_dir
            )
            ssfp_pre = existing_ssfp_moco or self._preprocess_images(
                ssfp_files, "SSFP", intermediate_dir
            )
        ir_pre = self._preprocess_images(
            irspgr_files, "IRSPGR", intermediate_dir
        )

        # Materialize the configured logical SPGR volume as a 3D image before
        # motion correction.  The same image is retained for masking, B1
        # alignment, modeling, normalization, and analysis.
        reference_source = existing_spgr_moco or spgr_pre
        ref_img = self._build_spgr_reference(
            reference_source, anat_out_dir, context
        )
        self.logger.info(
            "Selected shared Relaxometry SPGR Reference: %s", ref_img.img.name
        )

        moco_step = next(
            (
                s
                for s in self.steps
                if isinstance(s, RelaxometryMotionCorrectionStep)
            ),
            None,
        )
        if moco_step is not None:
            moco_step.motion_tables = []
        self.advance_force_state(moco_step or "motion_correction")
        force_moco = self.is_forced()
        if (
            existing_spgr_moco
            and (existing_ssfp_moco or not ssfp_files)
            and not force_moco
        ):
            self.logger.info(
                "Skipping relaxometry motion correction (found existing cached "
                "preprocessed inputs for modeling)."
            )
            spgr_moco = existing_spgr_moco
            ssfp_moco = existing_ssfp_moco
            ir_moco = None
            # IR-SPGR may have been added after the SPGR/SSFP cache was
            # created. Always send it through registration to the shared
            # reference; the step handles its own validated output cache.
            if ir_pre and moco_step:
                ir_moco = moco_step(
                    ir_pre,
                    output_dir=intermediate_dir,
                    reference_image=ref_img,
                    modality="IR-SPGR",
                    force=force_moco,
                )
        else:
            spgr_moco, ssfp_moco, ir_moco = self._run_motion_correction(
                existing_spgr_moco or spgr_pre,
                existing_ssfp_moco or ssfp_pre,
                ir_pre,
                intermediate_dir,
                ref_img,
            )

        self._publish_motion_index(
            moco_step,
            anat_out_dir=anat_out_dir,
            intermediate_dir=intermediate_dir,
            reference=ref_img,
            context=context,
        )

        if spgr_exclude:
            spgr_moco = self._collapse_chunked_series(
                spgr_moco,
                output_dir=intermediate_dir,
                modality_label="SPGR",
                force_merge=True,
            )
        if ssfp_exclude:
            ssfp_moco = self._collapse_chunked_series(
                ssfp_moco,
                output_dir=intermediate_dir,
                modality_label="SSFP",
                force_merge=True,
            )

        # The preprocessing cache lives under the work/intermediate tree, but
        # these canonical series are primary derivatives and must survive even
        # when intermediates are not retained.
        spgr_moco = self._publish_preprocessed_series(
            spgr_moco,
            anat_out_dir=anat_out_dir,
            modality_label="SPGR",
        )
        ssfp_moco = self._publish_preprocessed_series(
            ssfp_moco,
            anat_out_dir=anat_out_dir,
            modality_label="SSFP",
        )
        ir_final = self._publish_preprocessed_series(
            ir_moco if ir_moco is not None else ir_pre,
            anat_out_dir=anat_out_dir,
            modality_label="IRSPGR",
        )
        context["processed_spgr"] = spgr_moco
        context["processed_ssfp"] = ssfp_moco
        context["processed_irspgr"] = ir_final

        spgr_ref = ref_img
        context["relax_reference"] = spgr_ref
        context["spgr_ref"] = spgr_ref
        context["current_image"] = spgr_ref
        self.logger.info(
            "Materialized Relaxometry SPGR Reference: %s", spgr_ref.img.name
        )
        return spgr_moco, ssfp_moco, ir_final, spgr_ref

    def _finalize_intermediates(
        self,
        anat_out_dir: Path,
        intermediate_dir: Path,
        spgr_exclude: set[int],
        ssfp_exclude: set[int],
    ) -> None:
        if not self.config.get("save_intermediates", False):
            cleanup_dirs = []
            if spgr_exclude:
                cleanup_dirs.append(intermediate_dir / "excluded_inputs" / "spgr")
            if ssfp_exclude:
                cleanup_dirs.append(intermediate_dir / "excluded_inputs" / "ssfp")
            self._cleanup_paths([path for path in cleanup_dirs if path.exists()])
            self._cleanup_exclusion_outputs(anat_out_dir)
            self._cleanup_chunk_artifacts(intermediate_dir)
            self._cleanup_chunk_artifacts(anat_out_dir)
            return

        final_inter_dir = anat_out_dir / "intermediate"
        if intermediate_dir == final_inter_dir or not intermediate_dir.exists():
            return
        self.logger.info("Saving intermediate files to %s", final_inter_dir)
        try:
            final_inter_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(intermediate_dir, final_inter_dir, dirs_exist_ok=True)
        except Exception as exc:
            self.logger.warning("Failed to copy intermediates: %s", exc)

    @staticmethod
    def _compose_run_context(
        context: dict,
        fit_maps: dict[str, ImageFile],
        modeling_results: dict[str, dict[str, Path]],
        stats_results: dict[str, Path],
        b1_map: ImageFile | None,
        spgr_ref: ImageFile,
    ) -> PipelineContext:
        context = PipelineContext.ensure(context)
        context.update({
            "fitted_maps": fit_maps,
            "modeling_results": modeling_results,
            "normalized_results": context.get("normalized_results", {}),
            "roi_stats": stats_results,
            "roi_stats_files": context.get("roi_stats_files", {}),
            "roi_stats_combined_csv": context.get("roi_stats_combined_csv", None),
            "roi_stats_combined_tsv": context.get("roi_stats_combined_tsv"),
            "brain_mask": context.get("brain_mask", None),
            "b1_map": b1_map,
            "qc_report": context.get("qc_report", None),
            "reference_image": spgr_ref,
        })
        return context

    def run(
        self,
        output_dir: Path,
        subject: str,
        session: str | None = None,
        context: dict | None = None,
        final_output_dir: Path | None = None,
        reporter=None,
        **kwargs,
    ) -> PipelineContext:
        """
        Run the Relaxometry workflow for a given subject/session.
        """
        self.logger.info(f"Starting RelaxometryWorkflow for sub-{subject} ses-{session or 'n/a'}")
        self._rerun_from_step = get_rerun_from_step(
            self.config,
            "relaxometry.preprocessing",
            "relaxometry.modeling",
            "relaxometry.normalization",
            "relaxometry.analysis",
            "relaxometry",
        )
        self._force_from_step_active = False

        context = PipelineContext.ensure(context)

        context.setdefault("subject", subject)
        context.setdefault("session", session)
        context.setdefault("relax_files", [])

        # Parse inputs
        spgr_files, ssfp_files, irspgr_files, b1_files = self._parse_inputs(context)

        self.logger.info(
            f"Found inputs: {len(spgr_files)} SPGR, {len(ssfp_files)} SSFP, {len(irspgr_files)} IR-SPGR, {len(b1_files)} B1."
        )
        if not spgr_files:
            raise ValueError("No SPGR images found. Cannot proceed with Relaxometry.")

        # Setup directories
        dirs = self._setup_directories(output_dir, context, final_output_dir=final_output_dir)
        anat_out_dir = dirs["anat_out_dir"]
        fmap_out_dir = dirs["fmap_out_dir"]
        intermediate_dir = dirs["intermediate_dir"]

        # Relaxometry persists its work cache under the final anatomical
        # derivative tree. Restore it when scratch/work storage was cleared.
        self.recover_intermediate_tree(
            intermediate_dir,
            anat_out_dir / "intermediate",
        )

        relax_cfg = self.relax_config
        preproc_cfg = relax_cfg.preprocessing

        if not self.config.get("save_intermediates", False):
            # Clear stale chunked artifacts from previous runs before
            # exclusion expansion/preprocessing starts. This must happen
            # before we materialize excluded_inputs chunk files, otherwise
            # the generic "*chunk-*" cleanup will delete the current run's
            # newly created exclusion volumes.
            self._cleanup_exclusion_outputs(anat_out_dir)
            self._cleanup_chunk_artifacts(anat_out_dir)
            self._cleanup_chunk_artifacts(intermediate_dir)

        spgr_files, ssfp_files, spgr_exclude, ssfp_exclude = (
            self._apply_configured_exclusions(
                spgr_files,
                ssfp_files,
                preproc_cfg,
                intermediate_dir,
                context,
            )
        )

        self.logger.info(
            "Using relaxometry inputs after exclusions: %d SPGR, %d SSFP, %d IR-SPGR, %d B1.",
            len(spgr_files),
            len(ssfp_files),
            len(irspgr_files),
            len(b1_files),
        )

        spgr_moco, ssfp_moco, ir_final, spgr_ref = (
            self._prepare_modeling_inputs(
                spgr_files,
                ssfp_files,
                irspgr_files,
                anat_out_dir,
                intermediate_dir,
                context,
                spgr_exclude,
                ssfp_exclude,
            )
        )

        # Brain Masking
        self._run_brain_masking(spgr_ref, anat_out_dir, intermediate_dir, context, preproc_cfg, relax_cfg)

        # Parameter Generation
        subj = context.get("subject")
        sess = context.get("session")
        base_prefix = f"sub-{subj}"
        if sess:
            base_prefix += f"_ses-{sess}"
        params_json = self._generate_params(spgr_moco, ssfp_moco, ir_final, anat_out_dir, base_prefix)

        # B1 Mapping
        b1_step = next((s for s in self.steps if isinstance(s, B1MappingStep)), None)
        fmap_inter_dir = fmap_out_dir / "intermediate"
        b1_map = self._run_b1_mapping(b1_files, b1_step, spgr_ref, fmap_out_dir, fmap_inter_dir)
        if b1_map:
            context["b1_map"] = b1_map

        # Model fitting
        fit_out_dir = anat_out_dir / "models"
        fit_maps, modeling_results = self._run_model_fitting(
            context,
            spgr_moco,
            ssfp_moco,
            ir_final,
            params_json,
            fit_out_dir,
            context.get("brain_mask", None),
            b1_map,
            base_prefix,
        )

        # Standard-space normalization
        context = PipelineContext.ensure(
            self._run_normalization(context, fit_out_dir)
        )

        # Post-processing, atlas registration, segmentation, stats extraction
        stats_results = self._run_postprocessing_and_stats(
            context, fit_out_dir, anat_out_dir, spgr_ref, modeling_results, base_prefix
        )

        self._finalize_intermediates(
            anat_out_dir,
            intermediate_dir,
            spgr_exclude,
            ssfp_exclude,
        )

        # Surface fitted model names for the tracker
        context["models_fitted"] = sorted(modeling_results.keys()) if modeling_results else []

        # Update study tracker
        self._update_study_tracker(context, anat_out_dir)

        return self._compose_run_context(
            context,
            fit_maps,
            modeling_results,
            stats_results,
            b1_map,
            spgr_ref,
        )


from ...core import BasePipeline
from ...io.relax.bids import bids_find_relax
from ...lib.reporting.report import ReportGenerator


class RelaxometryPipeline(BasePipeline):
    """
    Relaxometry Processing Pipeline (DESPOT1/2).
    """

    @property
    def name(self):
        return "relaxometry-pipeline"

    @property
    def version(self):
        return "1.0.0"

    def _initialize_pipeline(self):
        relax_config = parse_relaxometry_config(self.config)
        self.workflow = RelaxometryWorkflow(self.config, self.logger, self.provenance, relax_config=relax_config)

    def _should_skip(self, subject: str, session: str | None) -> bool:
        return False

    def process_subject(self, subject: str, session: str | None):
        ses_str = f"ses-{session}" if session else ""
        subj_dir = Path(self.config.bids_dir) / f"sub-{subject}"
        if session:
            subj_dir = subj_dir / ses_str

        if not subj_dir.exists():
            self.logger.warning(f"Subject directory not found: {subj_dir}")
            return

        output_dir = self._get_output_dir(subject, session)
        output_dir.mkdir(parents=True, exist_ok=True)

        relax_files = bids_find_relax(subj_dir)

        if not relax_files:
            self.logger.warning(f"No relaxometry files found for sub-{subject} {ses_str}. Skipping.")
            return

        self.logger.info(f"Found {len(relax_files)} relaxometry files for sub-{subject}")

        t1w_files = list((subj_dir / "anat").glob("*_T1w.nii.gz"))
        t1w_file = ImageFile(img=t1w_files[0], entities={}) if t1w_files else None

        context = PipelineContext({
            "relax_files": relax_files,
            "t1w_file": t1w_file,
            "subject": subject,
            "session": session,
        })

        report_title = f"QMRI-Neuropipe Report: sub-{subject} {ses_str}"
        reporter = ReportGenerator(
            output_dir.parent,
            title=report_title,
            report_path=self._layout().report_path(subject, session),
            qc_root=output_dir,
        )

        part_summ = f"Participant: sub-{subject}"
        if session:
            part_summ += f", Session: {session}"
        reporter.set_participant_summary(
            part_summ,
            details={
                "Subject": subject,
                "Session": session or "N/A",
                "BIDS Path": str(self.config.bids_dir),
                "Output Path": str(self.config.output_dir),
            },
        )

        try:
            self.workflow.run(output_dir, subject, session, context=context, final_output_dir=output_dir, reporter=reporter)
        except Exception as e:
            self.logger.error(f"Error processing sub-{subject}: {e}")
            if self.config.stop_on_error:
                raise e
        finally:
            # Per-subject report with visual QC at <derivatives>/sub-01_ses-01.html.
            try:
                reporter.generate()
            except Exception as exc:
                self.logger.warning(f"Report generation failed: {exc}")

def run_relaxometry_workflow(
    config: PipelineConfig,
    output_dir: Path,
    subject: str,
    session: str | None = None,
    relax_config: RelaxometryConfig | None = None,
    reporter=None,
    **kwargs,
) -> PipelineContext:
    """
    Convenience function to run relaxometry workflow standalone.

    Returns
    -------
    PipelineContext
        A flat, dict-compatible context with result keys (``fitted_maps``,
        ``modeling_results``, ``roi_stats``, ``roi_stats_files``,
        ``normalized_results``, ``brain_mask``, ``b1_map``, ``qc_report``,
        ``reference_image``) merged in directly as top-level entries.

        BREAKING CHANGE: earlier versions returned a nested results dict of
        the shape ``{"context": ..., "fitted_maps": ..., ...}``, with the
        workflow context only reachable via ``result["context"]``. Callers
        written against that shape must be updated to read keys directly off
        the returned object instead (e.g. ``result["fitted_maps"]`` rather
        than ``result["context"]["fitted_maps"]``, and the context itself is
        simply ``result``).
    """
    logger = logging.getLogger("RelaxometryWorkflow")
    provenance = {}
    workflow = RelaxometryWorkflow(config, logger, provenance, relax_config=relax_config)
    context = PipelineContext.ensure(kwargs.pop("context", None))
    return workflow.run(output_dir, subject, session, context=context, reporter=reporter, **kwargs)
