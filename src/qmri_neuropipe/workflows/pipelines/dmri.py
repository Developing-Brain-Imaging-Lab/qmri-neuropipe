"""
Diffusion MRI Processing Pipeline - Refactored Version

This module provides the main DMRIPipeline class that orchestrates all
diffusion MRI processing workflows. Individual workflow implementations
have been refactored into separate modules for better maintainability.

Module Structure:
    - integrated_preprocessing_workflow.py: Preprocessing steps
    - integrated_modeling_workflow.py: Model fitting
    - normalization_workflow.py: Spatial normalization
    - segmentation_workflow.py: ROI analysis
"""

from __future__ import annotations

import glob
from pathlib import Path

import nibabel as nib
import numpy as np

# Core framework
from qmri_neuropipe.core import BasePipeline, PipelineConfig, PipelineContext
from qmri_neuropipe.core.caching import reuse_if_exists, reuse_path_if_exists
from qmri_neuropipe.core.step_control import any_step_matches, get_rerun_from_step
from qmri_neuropipe.core.types import DWIFile, ImageFile

# External interfaces
from qmri_neuropipe.interfaces.mriqc import run_mriqc
from qmri_neuropipe.io.anat.bids import (
    bids_find_other_anat,
    bids_find_t1w,
    bids_find_t2w,
    select_anatomical_candidates,
)

# BIDS I/O
from qmri_neuropipe.io.bids import bids_sort_key, build_bids_name, parse_bids_filename
from qmri_neuropipe.io.dmri.bids import (
    bids_find_dwi,
    bids_find_epi_fieldmaps,
    find_reversed_phase_groups,
)
from qmri_neuropipe.lib.common.tracking import TrackingStep
from qmri_neuropipe.lib.dmri.topup_inputs import resolve_topup_input_mode
from qmri_neuropipe.lib.dmri.tortoise_v4 import TortoiseV4CorrectionStep
from qmri_neuropipe.lib.reporting.report import ReportGenerator
from qmri_neuropipe.utils.data_io import DataIOManager

# Anatomical workflow
from .anat import AnatPreprocessingWorkflow
from .integrated_modeling_workflow import ModelingWorkflow

# === REFACTORED WORKFLOWS ===
from .integrated_preprocessing_workflow import (
    PreprocessingWorkflow,
    _resolve_tortoise_v4_config,
)
from .normalization_workflow import NormalizationWorkflow
from .segmentation_workflow import SegmentationWorkflow

# ============================


def _select_dwi_inputs(dwi_files, dmri_cfg):
    """Select DWI inputs using exact BIDS-entity matches from configuration."""
    inputs_cfg = (dmri_cfg or {}).get("inputs", {}) or {}
    select = inputs_cfg.get("select", {}) or {}
    if not select:
        return list(dwi_files)
    if not isinstance(select, dict):
        raise ValueError("dmri.inputs.select must be a mapping of BIDS entities to values.")

    normalized = {}
    for entity, values in select.items():
        if isinstance(values, str) or not isinstance(values, (list, tuple, set)):
            values = [values]
        allowed = {str(value) for value in values if value is not None and str(value)}
        if not allowed:
            raise ValueError(f"dmri.inputs.select.{entity} must contain at least one value.")
        normalized[str(entity)] = allowed

    selected = []
    for dwi in dwi_files:
        entities = dict(getattr(dwi, "entities", {}) or {})
        if all(str(entities.get(entity)) in allowed for entity, allowed in normalized.items()):
            selected.append(dwi)
    return selected


def _partition_dwi_inputs(dwi_files, dmri_cfg):
    """Partition DWI inputs into independently processed entity groups."""
    inputs_cfg = (dmri_cfg or {}).get("inputs", {}) or {}
    separate_by = inputs_cfg.get("separate_by")
    if not separate_by:
        return [(None, list(dwi_files))]
    if isinstance(separate_by, str):
        separate_by = [separate_by]
    separate_by = [str(entity).strip() for entity in separate_by if str(entity).strip()]
    if not separate_by:
        return [(None, list(dwi_files))]

    groups = {}
    for dwi in dwi_files:
        entities = dict(getattr(dwi, "entities", {}) or {})
        missing = [entity for entity in separate_by if not entities.get(entity)]
        if missing:
            raise ValueError(
                f"Cannot separate {Path(dwi.img).name}: missing BIDS entity/entities "
                f"{', '.join(missing)}."
            )
        key = tuple(str(entities[entity]) for entity in separate_by)
        groups.setdefault(key, []).append(dwi)

    preserve_as = inputs_cfg.get("preserve_group_as")
    if preserve_as is None and "desc" in separate_by:
        preserve_as = "acq"
    allowed_identity_entities = {"acq", "rec", "run", "task", "dir"}
    if preserve_as and preserve_as not in allowed_identity_entities:
        raise ValueError(
            "dmri.inputs.preserve_group_as must be one of: "
            + ", ".join(sorted(allowed_identity_entities))
        )

    partitioned = []
    for key in sorted(groups, key=lambda k: bids_sort_key(dict(zip(separate_by, k, strict=False)))):
        label = "x".join(key)
        group = groups[key]
        if preserve_as and preserve_as not in separate_by:
            for dwi in group:
                entities = dict(dwi.entities)
                existing = entities.get(preserve_as)
                if existing and str(existing) != label:
                    raise ValueError(
                        f"Cannot preserve DWI group '{label}' as {preserve_as}: "
                        f"{Path(dwi.img).name} already has {preserve_as}-{existing}."
                    )
                entities[preserve_as] = label
                dwi.entities = entities
        work_label = (
            "_".join(f"{entity}-{value}" for entity, value in zip(separate_by, key, strict=False))
            if "run" in separate_by else label
        )
        partitioned.append((work_label, group))
    return partitioned


def _find_dwi_fieldmap_groups(files, all_dwis, fieldmaps, *, use_external_references, resample_epi=False):
    # Other acquisitions can supply explicitly linked references without
    # contributing diffusion volumes to this processing group.
    references = [dwi for dwi in all_dwis if dwi not in files] if use_external_references else []
    return find_reversed_phase_groups(
        files, epi_files=fieldmaps, reference_dwis=references, resample_epi=resample_epi,
    )


def _count_bval_entries(path: Path) -> int:
    values = np.loadtxt(path)
    return int(np.atleast_1d(values).size)


def _count_bvec_entries(path: Path) -> int:
    values = np.loadtxt(path)
    values = np.asarray(values)
    if values.ndim == 1:
        if values.size % 3 != 0:
            raise ValueError(
                f"BVEC file {path} has {values.size} scalar values, which is not divisible by 3."
            )
        return int(values.size // 3)
    if values.ndim != 2:
        raise ValueError(f"BVEC file {path} must be a 2D table, got shape {values.shape}.")
    if 3 in values.shape:
        return int(values.shape[1] if values.shape[0] == 3 else values.shape[0])
    raise ValueError(f"BVEC file {path} must have one dimension of size 3, got shape {values.shape}.")


def _count_dwi_volumes(path: Path) -> int:
    shape = nib.load(str(path)).shape
    return int(shape[3]) if len(shape) > 3 else 1


def _validate_dwi_gradient_tables(dwi_files) -> None:
    """Validate that each DWI image has matching bval/bvec gradient counts."""
    errors = []
    for dwi in dwi_files:
        img = Path(dwi.img)
        bval = Path(dwi.bval) if getattr(dwi, "bval", None) else None
        bvec = Path(dwi.bvec) if getattr(dwi, "bvec", None) else None
        if not bval or not bval.exists():
            errors.append(f"{img.name}: missing matching .bval sidecar")
            continue
        if not bvec or not bvec.exists():
            errors.append(f"{img.name}: missing matching .bvec sidecar")
            continue
        try:
            n_volumes = _count_dwi_volumes(img)
            n_bvals = _count_bval_entries(bval)
            n_bvecs = _count_bvec_entries(bvec)
        except Exception as exc:
            errors.append(f"{img.name}: failed to read image/gradient sidecars ({exc})")
            continue
        if n_bvals != n_volumes or n_bvecs != n_volumes:
            errors.append(
                f"{img.name}: image has {n_volumes} volume(s), "
                f"but {bval.name} has {n_bvals} b-value(s) and "
                f"{bvec.name} has {n_bvecs} b-vector(s)"
            )

    if errors:
        raise ValueError(
            "DWI gradient sidecars do not match their image volume counts. "
            "Check BIDS conversion or select the matching acquisition/run before processing:\n"
            + "\n".join(f"  - {error}" for error in errors)
        )


def _cached_preprocessing_is_model_ready(cached: dict | None) -> bool:
    """Return whether cached preprocessing has images and core gradient sidecars."""
    if not cached:
        return False
    dwis = cached.get("preprocessed_dwis") or []
    if not dwis:
        return False
    return all(
        value and Path(value).is_file()
        for dwi in dwis
        for value in (
            getattr(dwi, "img", None),
            getattr(dwi, "bval", None),
            getattr(dwi, "bvec", None),
        )
    )


class DMRIPipeline(BasePipeline):
    """
    Diffusion MRI Processing Pipeline.

    Orchestrates complete dMRI processing including:
    - Anatomical preprocessing (optional)
    - Diffusion preprocessing
    - Model fitting (DTI, DKI, NODDI, etc.)
    - Spatial normalization
    - ROI segmentation and statistics
    """

    @property
    def name(self):
        return 'dmri-pipeline'

    @property
    def version(self):
        return '1.0.0'

    def _initialize_pipeline(self):
        """Initialize all workflow components."""
        self.preprocessing = PreprocessingWorkflow(self.config, self.logger, self.provenance)
        self.modeling = ModelingWorkflow(self.config, self.logger, self.provenance)
        self.normalization = NormalizationWorkflow(self.config, self.logger, self.provenance)
        self.segmentation = SegmentationWorkflow(self.config, self.logger, self.provenance)
        self.anat_preprocessing = AnatPreprocessingWorkflow(self.config, self.logger, self.provenance)

    def _should_skip(self, subject: str, session: str | None) -> bool:
        """
        Override default skip logic for multi-stage pipeline.

        Returns False to allow granular skip logic in individual workflows.
        """
        return False

    def process_subject(self, subject: str, session: str | None):
        """
        Process a single subject through all enabled workflows.

        Parameters
        ----------
        subject : str
            Subject identifier (without 'sub-' prefix)
        session : Optional[str]
            Session identifier (without 'ses-' prefix), if applicable
        """
        # Setup directories
        ses = f"ses-{session}" if session else ""
        subj_dir = Path(self.config.get('bids_dir')) / f'sub-{subject}' / ses

        # Work directories
        work_root = Path(self.config.get('work_dir', self.config.output_dir / 'work'))
        if session:
            subj_work_dir = work_root / f'sub-{subject}' / f'ses-{session}' / 'dwi'
            anat_work_dir = work_root / f'sub-{subject}' / f'ses-{session}' / 'anat'
        else:
            subj_work_dir = work_root / f'sub-{subject}' / 'dwi'
            anat_work_dir = work_root / f'sub-{subject}' / 'anat'

        subj_work_dir.mkdir(parents=True, exist_ok=True)
        anat_work_dir.mkdir(parents=True, exist_ok=True)

        # Output directories
        output_dir = self._get_output_dir(subject, session) / 'dwi'
        output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize reporter
        report_title = f"QMRI-Neuropipe Report: sub-{subject} {ses}"
        reporter = ReportGenerator(output_dir.parent, title=report_title)
        reporter.set_participant_summary(
            f"Participant: sub-{subject}" + (f", Session: {session}" if session else ""),
            details={
                "Subject": subject,
                "Session": session or "N/A",
                "BIDS Path": str(self.config.bids_dir),
                "Output Path": str(self.config.output_dir)
            }
        )

        # Find input files
        t1w_files = self._find_anat_files(subject, session, 'T1w')
        t2w_files = self._find_anat_files(subject, session, 'T2w')
        other_anat_files = self._find_other_anat_files(subject, session)
        dwi_files = bids_find_dwi(subj_dir / 'dwi')

        if not dwi_files:
            self.logger.warning(f"No DWI files found for sub-{subject} {ses}. Skipping.")
            return

        dmri_cfg = self.config.get("dmri")
        modeling_setting = (dmri_cfg or {}).get("modeling_only", False)
        if isinstance(modeling_setting, str):
            modeling_mode = modeling_setting.strip().lower()
        else:
            modeling_mode = "true" if modeling_setting else "false"
        if modeling_mode not in {"false", "true", "auto"}:
            raise ValueError("dmri.modeling_only must be false, true, or auto.")
        fit_preferred = modeling_mode in {"true", "auto"}
        preprocessed_candidate = any(output_dir.glob("*desc-preproc*_dwi.nii*"))
        reuse_candidate = modeling_mode == "true" or (
            modeling_mode == "auto" and preprocessed_candidate
        )

        # Run MRIQC if enabled
        qc_cfg = self.config.get("qc", {}).get("mriqc", {})
        if qc_cfg.get("enabled") and not reuse_candidate:
            self._run_mriqc(subject, session)

        # Run anatomical preprocessing if enabled
        anat_cfg = self.config.get("anat", {}).get("preprocessing", {})
        if reuse_candidate:
            self.logger.info(
                "Model-fit mode: found staged preprocessing and will reuse it."
            )
        elif anat_cfg and (t1w_files or t2w_files):
            t1w_files, t2w_files = self._run_anatomical_preprocessing(
                subject, session, t1w_files, t2w_files, anat_work_dir, reporter
            )
        elif anat_cfg and other_anat_files:
            self.logger.info(
                "Skipping the T1w/T2w anatomical preprocessing workflow; "
                "the available anatomical contrast will be handled by "
                "SuperSynth within Synb0."
            )

        # Check if dMRI processing is enabled
        if not dmri_cfg:
            self.logger.info("dMRI processing not enabled. Skipping diffusion steps.")
            reporter.generate()
            try:
                reporter.generate_pdf()
            except Exception as e:
                self.logger.warning(f"PDF generation failed: {e}")
            return

        dwi_files = _select_dwi_inputs(dwi_files, dmri_cfg)
        if not dwi_files:
            select = (dmri_cfg.get("inputs", {}) or {}).get("select", {})
            raise ValueError(
                f"No DWI inputs matched dmri.inputs.select={select} for "
                f"sub-{subject}" + (f" ses-{session}." if session else ".")
            )
        _validate_dwi_gradient_tables(dwi_files)

        input_groups = _partition_dwi_inputs(dwi_files, dmri_cfg)
        preproc = dmri_cfg.get("preprocessing", {}) or {}
        dist_method = (preproc.get("distcorr", {}) or {}).get("method")
        tortoise_enabled, tortoise = _resolve_tortoise_v4_config(preproc)
        tortoise_owns_epi = tortoise_enabled and str(tortoise.get("epi", "off")).lower() != "off"
        native_fieldmap_plan = not tortoise_owns_epi and dist_method in {"topup", "topup+drbuddi", "drbuddi"}
        fieldmaps = []
        topup_input_mode = "all"
        if native_fieldmap_plan and dist_method != "drbuddi":
            fieldmaps = bids_find_epi_fieldmaps(subj_dir / "fmap")
            topup_input_mode = resolve_topup_input_mode(preproc.get("distcorr"))
        correction_units = []
        for label, files in input_groups:
            groups = _find_dwi_fieldmap_groups(
                files, dwi_files, fieldmaps,
                use_external_references=native_fieldmap_plan and dist_method != "drbuddi",
                resample_epi=topup_input_mode == "fmap_register",
            )
            if not native_fieldmap_plan or not groups:
                correction_units.append((label, files, groups))
                continue
            targets = {dwi.img for group in groups for dwi in group["targets"]}
            units = [(group["targets"], [group]) for group in groups]
            units.extend(([dwi], []) for dwi in files if dwi.img not in targets)
            for index, (unit_files, unit_groups) in enumerate(units, 1):
                unit_label = label
                if len(units) > 1:
                    unit_label = f"{label}_sdc-{index}" if label else f"sdc-{index}"
                correction_units.append((unit_label, unit_files, unit_groups))

        for group_label, group_dwis, topup_groups in correction_units:
            group_work_dir = subj_work_dir
            if group_label is not None:
                group_work_dir = subj_work_dir / f"group-{group_label}"
                group_work_dir.mkdir(parents=True, exist_ok=True)
                self.logger.info(
                    f"Processing DWI group {group_label}: "
                    f"{len(group_dwis)} input file(s)"
                )

            context = self._build_initial_context(
                subject,
                session,
                group_dwis,
                t1w_files,
                t2w_files,
                other_anat_files,
                topup_groups=topup_groups,
            )
            context["dwi_group"] = group_label
            context["native_fieldmap_plan"] = native_fieldmap_plan

            if fit_preferred:
                cached = self._load_preprocessed_from_output(context, output_dir)
                if _cached_preprocessing_is_model_ready(cached):
                    context.update(cached)
                    context["preprocessing_skipped"] = True
                    preprocessed_context = context
                    self.logger.info(
                        "Model-fit mode: using existing preprocessed DWI derivatives."
                    )
                elif modeling_mode == "true":
                    raise FileNotFoundError(
                        "dmri.modeling_only is enabled, but no complete preprocessed "
                        f"DWI derivative set was found in {output_dir}. Stage the "
                        "subject/session dwi derivative directory before running."
                    )
                else:
                    if cached:
                        self.logger.warning(
                            "Cached preprocessing was found but is missing a DWI image, "
                            "b-value file, or b-vector file; treating it as incomplete."
                        )
                    self.logger.info(
                        "Model-fit auto mode: no complete preprocessing derivatives "
                        "were found; running diffusion preprocessing first."
                    )
                    if reuse_candidate and anat_cfg and (t1w_files or t2w_files):
                        t1w_files, t2w_files = self._run_anatomical_preprocessing(
                            subject,
                            session,
                            t1w_files,
                            t2w_files,
                            anat_work_dir,
                            reporter,
                        )
                        context["t1w_files"] = t1w_files
                        context["t2w_files"] = t2w_files
                    preprocessed_context = self._run_preprocessing(
                        context, group_work_dir, output_dir, reporter
                    )
            else:
                preprocessed_context = self._run_preprocessing(
                    context, group_work_dir, output_dir, reporter
                )

            if self.modeling.steps or dmri_cfg.get('modeling'):
                self._run_modeling(
                    preprocessed_context, group_work_dir, output_dir, reporter
                )

            if not fit_preferred and self.config.get("gratio", {}).get("enabled", False):
                from .gratio import run_aggregate_gratio_subject
                current_dwi = preprocessed_context.get("current_image")
                gratio_results = run_aggregate_gratio_subject(
                    self.config,
                    subject,
                    session,
                    logger=self.logger,
                    entity_filter=getattr(current_dwi, "entities", None),
                )
                bucket = preprocessed_context.setdefault("modeling_results", {}).setdefault(
                    "AggregateGRatio", {}
                )
                image_metrics = {
                    "MVF", "AVF", "FVF", "gratio", "ConductionFactor",
                    "myelinThickness", "RushtonCVIndex", "WaxmanBennettCVIndex",
                    "RushtonCV", "WaxmanBennettCV",
                }
                for result_index, result in enumerate(gratio_results, start=1):
                    for metric, path in result.items():
                        if metric in image_metrics:
                            key = metric if len(gratio_results) == 1 else f"{metric}_set{result_index}"
                            bucket[key] = path

            normalization_cfg = dmri_cfg.get("normalization") or {}
            analysis_cfg = dmri_cfg.get("analysis") or {}
            normalize = bool(normalization_cfg) and normalization_cfg.get("enabled") is not False
            extract_rois = bool(analysis_cfg) and analysis_cfg.get("enabled") is not False
            if not fit_preferred and (
                (normalize and normalization_cfg.get("include_all_metrics", True)) or extract_rois
            ):
                ModelingWorkflow.discover_cached_metrics(
                    preprocessed_context.get("preprocessed_dwis", []),
                    self._model_output_dir(preprocessed_context, output_dir),
                    preprocessed_context,
                )

            if not fit_preferred and normalize:
                self._run_normalization(
                    preprocessed_context, group_work_dir, output_dir, reporter
                )

            if not fit_preferred and extract_rois:
                self._run_segmentation(
                    preprocessed_context, group_work_dir, output_dir, reporter
                )

            if not fit_preferred:
                self._update_study_tracker(preprocessed_context, output_dir)

        # Generate final report
        reporter.generate()
        try:
            reporter.generate_pdf()
        except Exception as e:
            self.logger.warning(f"PDF generation failed: {e}")

        self.logger.info(f"Processing complete for sub-{subject} {ses}. Results in {output_dir}")

    def _find_anat_files(self, subject: str, session: str | None, modality: str = 'T1w') -> list[ImageFile]:
        """Find anatomical files using config overrides or standard BIDS search."""
        # Check for custom inputs
        anat_section = self.config.get('anat') or {}
        anat_cfg = anat_section.get('input') or self.config.get('anat_input') or {}
        selector_key = f"{modality.lower()}_match"

        path_key = f"{modality.lower()}_path"
        pattern_key = f"{modality.lower()}_search_pattern"

        custom_path = anat_cfg.get(path_key)
        custom_pattern = anat_cfg.get(pattern_key)
        selector = anat_cfg.get(selector_key)

        # Use custom paths if provided
        if custom_path or custom_pattern:
            files = self._find_custom_files(subject, session, modality, custom_path, custom_pattern)
            return select_anatomical_candidates(files, selector, modality, logger=self.logger)

        # Standard BIDS search
        search_dir = self.config.bids_dir / f"sub-{subject}"
        if session:
            search_dir = search_dir / f"ses-{session}"
        search_dir = search_dir / "anat"

        if modality == 'T1w':
            files = bids_find_t1w(search_dir)
        elif modality == 'T2w':
            files = bids_find_t2w(search_dir)
        else:
            files = []

        return select_anatomical_candidates(files, selector, modality, logger=self.logger)

    def _find_other_anat_files(
        self, subject: str, session: str | None
    ) -> list[ImageFile]:
        """Expose other undistorted BIDS anatomical scans to SuperSynth/Synb0."""
        search_dir = self.config.bids_dir / f"sub-{subject}"
        if session:
            search_dir /= f"ses-{session}"
        return bids_find_other_anat(search_dir / "anat")

    def _find_custom_files(self, subject: str, session: str | None, modality: str,
                          custom_path: str | None, custom_pattern: str | None) -> list[ImageFile]:
        """Find files using custom paths or patterns."""
        results = []

        if custom_path:
            p = Path(custom_path)
            if p.exists():
                ent = parse_bids_filename(p)
                ent["suffix"] = modality
                results.append(ImageFile(entities=ent, img=p, json=None))
                self.logger.info(f"Using custom anatomical file: {p}")

        elif custom_pattern:
            p_str = custom_pattern.format(subject=subject, session=session if session else "")
            pattern = Path(p_str).expanduser()
            if pattern.is_absolute():
                matches = [Path(match) for match in sorted(glob.glob(str(pattern)))]
            else:
                matches = sorted(self.config.bids_dir.glob(p_str))

            for m in matches:
                ent = parse_bids_filename(m)
                ent["suffix"] = modality
                json_path = m.with_suffix("").with_suffix(".json")
                results.append(ImageFile(entities=ent, img=m, json=json_path if json_path.exists() else None))

            if matches:
                self.logger.info(f"Found {len(matches)} custom anatomical files.")
            else:
                self.logger.error(
                    "Custom %s search pattern matched no files: %s",
                    modality,
                    pattern,
                )

        return results

    def _run_mriqc(self, subject: str, session: str | None):
        """Run MRIQC quality control."""
        qc_cfg = self.config.get("qc", {}).get("mriqc", {})
        target_mods = qc_cfg.get("modalities", ['dwi', 'T1w', 'T2w'])

        if target_mods:
            self.logger.info(f"Running MRIQC for sub-{subject} (modalities={target_mods})")
            mriqc_out = self.config.output_dir.parent / "mriqc"
            try:
                run_mriqc(
                    bids_dir=self.config.bids_dir,
                    output_dir=mriqc_out,
                    participant_label=subject,
                    session_id=session,
                    n_procs=self.config.n_cpus,
                    modalities=target_mods,
                    verbose_reports=self.config.verbose
                )
            except Exception as e:
                self.logger.warning(f"MRIQC failed: {e}. Continuing...")
                if self.config.stop_on_error:
                    raise

    def _run_anatomical_preprocessing(self, subject: str, session: str | None,
                                     t1w_files: list, t2w_files: list,
                                     anat_work_dir: Path, reporter) -> tuple:
        """Run anatomical preprocessing workflow."""
        self.logger.info("="*60)
        self.logger.info("  RUNNING ANATOMICAL PIPELINE  ")
        self.logger.info("="*60)

        anat_context = PipelineContext({
            "subject": subject,
            "session": session,
            "t1w_files": t1w_files,
            "t2w_files": t2w_files
        })

        anat_final_dir = self._get_output_dir(subject, session) / 'anat'
        anat_results = self.anat_preprocessing.run(
            anat_work_dir, anat_context,
            final_output_dir=anat_final_dir,
            reporter=reporter
        )

        # Update file lists with preprocessed versions
        pre_t1 = anat_results.get("preprocessed_t1w")
        pre_t2 = anat_results.get("preprocessed_t2w_coreg") or anat_results.get("preprocessed_t2w")

        if pre_t1:
            self.logger.info("Using preprocessed T1w as structural reference.")
            t1w_files = [pre_t1]

        if pre_t2:
            self.logger.info("Using preprocessed T2w as additional reference.")
            t2w_files = [pre_t2]

        return t1w_files, t2w_files

    def _build_initial_context(self, subject: str, session: str | None,
                               dwi_files: list, t1w_files: list, t2w_files: list,
                               other_anat_files: list | None = None,
                               topup_groups: list | None = None) -> PipelineContext:
        """Build initial processing context."""
        if topup_groups is None:
            topup_groups = find_reversed_phase_groups(dwi_files)

        return PipelineContext({
            "subject": subject,
            "session": session,
            "current_image": dwi_files[0],
            "dwi_files": dwi_files,
            "topup_groups": topup_groups,
            "t1w_files": t1w_files,
            "t2w_files": t2w_files,
            "anatomical_files": [
                *t2w_files,
                *(other_anat_files or []),
            ],
            "study_name": self.config.get('study_name')
        })

    def _run_preprocessing(self, context: dict, work_dir: Path, output_dir: Path, reporter) -> dict:
        """Run preprocessing workflow."""
        self.logger.info("="*60)
        self.logger.info("  RUNNING DIFFUSION PREPROCESSING   ")
        self.logger.info("="*60)

        self.preprocessing.build_pipeline(context)

        rerun_from_step = get_rerun_from_step(self.config, "dmri.preprocessing", "preprocessing")
        rerun_hits_preprocessing = any_step_matches(self.preprocessing.steps, rerun_from_step) if self.preprocessing.steps else False
        if self.config.get("skip_existing", True) and not self.config.get("force", False) and not rerun_hits_preprocessing:
            cached = self._load_preprocessed_from_output(context, output_dir)
            if _cached_preprocessing_is_model_ready(cached):
                self.logger.info(
                    f"⚡ FAST SKIP: Found {len(cached['preprocessed_dwis'])} "
                    f"preprocessed DWI output(s) in {output_dir}"
                )
                context.update(cached)
                context["preprocessing_skipped"] = True
                return context
            if cached:
                self.logger.info(
                    "Published DWI is missing gradient sidecars. Checking preprocessing intermediates."
                )

        # Restore saved step directories before executing the ordered workflow.
        # Each step remains responsible for validating its cached outputs and
        # adopting them into the current context; execution therefore resumes
        # at the first missing, stale, or invalid step.
        self.preprocessing.recover_intermediates(work_dir, output_dir, group=context.get("dwi_group"))

        result = self.preprocessing.run(work_dir, context, reporter=reporter)
        if rerun_hits_preprocessing:
            result["preprocessing_rerun_from_step"] = rerun_from_step
        return result

    def _model_output_dir(self, context: dict, output_dir: Path) -> Path:
        if self.config.models_dir:
            # Keep the same sub-*/ses-*/dwi hierarchy as the preprocessing
            # derivative while allowing models to use a separate root.
            relative_output_dir = output_dir.relative_to(self.config.output_dir)
            models_out = self.config.models_dir / relative_output_dir
        else:
            models_out = output_dir / "models"
        if context.get("dwi_group"):
            models_out /= f"group-{context['dwi_group']}"
        return models_out

    def _run_modeling(self, context: dict, work_dir: Path, output_dir: Path, reporter):
        """Run modeling workflow."""
        self.logger.info("RUNNING MODEL FITTING")
        models_out = self._model_output_dir(context, output_dir)
        models_out.mkdir(parents=True, exist_ok=True)

        self.modeling.build_pipeline(context)
        return self.modeling.run(work_dir, context, reporter=reporter, final_output_dir=models_out)

    def _run_normalization(self, context: dict, work_dir: Path, output_dir: Path, reporter):
        """Run normalization workflow."""
        self.logger.info("="*60)
        self.logger.info("  RUNNING NORMALIZATION        ")
        self.logger.info("="*60)

        norm_output_dir = output_dir / "normalization"
        if context.get("dwi_group"):
            norm_output_dir /= f"group-{context['dwi_group']}"
        norm_output_dir.mkdir(parents=True, exist_ok=True)

        self.normalization.build_pipeline(context)
        return self.normalization.run(work_dir, context, reporter=reporter, final_output_dir=norm_output_dir)

    def _run_segmentation(self, context: dict, work_dir: Path, output_dir: Path, reporter):
        """Run segmentation workflow."""
        self.logger.info("="*60)
        self.logger.info("  RUNNING SEGMENTATION         ")
        self.logger.info("="*60)

        if context.get("dwi_group"):
            output_dir = output_dir / f"group-{context['dwi_group']}"
        self.segmentation.build_pipeline(context)
        return self.segmentation.run(work_dir, context, reporter=reporter, final_output_dir=output_dir)

    def _update_study_tracker(self, context: dict, output_dir: Path):
        """Update study tracking system."""
        if not self.config.get('tracker.enabled', False):
            return
        try:
            context['study_name'] = self.config.get('study_name')
            tracking = TrackingStep(self.config, self.logger)
            tracking.run(context, output_dir)
        except Exception as e:
            self.logger.warning(f"Tracker update failed: {e}")

    def _load_preprocessed_from_output(self, context: dict, output_dir: Path) -> dict | None:
        """Load existing preprocessed DWIs from the final output directory."""
        dwi_files = context.get("dwi_files", [])
        if not dwi_files:
            return None

        subject = context.get("subject")
        session = context.get("session")
        io_manager = DataIOManager(self.config, self.logger)

        preprocessed_dwis = []
        preprocessed_masks = []
        gnl_map_by_image = {}
        gnl_maps = []
        missing = 0
        stale_gnl = False
        expect_merged = self._should_expect_merged_preprocessed_dwi(context)
        expected_dwis = [dwi_files[0]] if expect_merged else dwi_files
        drop_dir = expect_merged and not (
            context.get("dwi_group")
            and all(item.entities.get("dir") == dwi_files[0].entities.get("dir") for item in dwi_files)
        )
        preproc = (self.config.get("dmri") or {}).get("preprocessing", {}) or {}
        tortoise_enabled, tortoise_options = _resolve_tortoise_v4_config(preproc, context)
        if tortoise_enabled and not expect_merged:
            up = dwi_files[0]
            if tortoise_options.get("use_synthetic_reverse_pe"):
                drop_dir = True
            elif tortoise_options.get("use_reverse_pe"):
                step = TortoiseV4CorrectionStep(self.config, self.logger, **tortoise_options)
                up, down = step._select_up_down(context, up)
                drop_dir = down is not None
            expected_dwis = [up]

        expected_entities = io_manager.derivative_entities_for_dwis(
            expected_dwis,
            context,
            desc="preproc",
            suffix="dwi",
        )

        for ents in expected_entities:
            ents = ents.copy()
            if drop_dir:
                ents.pop("dir", None)
            fname = build_bids_name(ents)
            if not fname.endswith(".nii.gz"):
                fname += ".nii.gz"

            target_img = output_dir / fname
            cached_dwi = reuse_path_if_exists(target_img, ents)
            if cached_dwi is None:
                missing += 1
                continue

            bval = io_manager._find_sidecar_for_image(target_img, ".bval", [output_dir])
            bvec = io_manager._find_sidecar_for_image(target_img, ".bvec", [output_dir])
            jsn = io_manager._find_sidecar_for_image(target_img, ".json", [output_dir])
            Delta = (
                io_manager._find_sidecar_for_image(target_img, ".bigdelta", [output_dir])
                or io_manager._find_sidecar_for_image(target_img, ".Delta", [output_dir])
            )
            delta = io_manager._find_sidecar_for_image(target_img, ".delta", [output_dir])

            preprocessed_dwis.append(
                DWIFile(img=cached_dwi.img, bval=bval, bvec=bvec, json=jsn, Delta=Delta, delta=delta, entities=ents)
            )

            gnl_path = self._find_saved_gnl_tensor(target_img, ents)
            if gnl_path:
                if self._gnl_matches_image_grid(gnl_path, target_img):
                    gnl_map_by_image[target_img] = gnl_path
                    gnl_map_by_image[str(target_img)] = gnl_path
                    if gnl_path not in gnl_maps:
                        gnl_maps.append(gnl_path)
                else:
                    stale_gnl = True

            mask_path = io_manager._find_mask_for_image(target_img, [output_dir])
            if mask_path:
                mask_ents = ents.copy()
                mask_ents["suffix"] = "mask"
                preprocessed_masks.append(ImageFile(img=mask_path, json=None, entities=mask_ents))
            else:
                preprocessed_masks.append(None)

        if missing and preprocessed_dwis:
            self.logger.info(
                f"Found {len(preprocessed_dwis)} preprocessed DWI outputs, "
                f"but {missing} expected file(s) were missing"
            )
            return None

        if not preprocessed_dwis:
            if expect_merged or context.get("dwi_group"):
                return None
            candidates = sorted(output_dir.glob("*desc-preproc*_dwi.nii*"))
            for candidate in candidates:
                try:
                    ents = parse_bids_filename(candidate)
                except Exception:
                    ents = {"sub": subject, "ses": session, "suffix": "dwi", "desc": "preproc"}

                bval = io_manager._find_sidecar_for_image(candidate, ".bval", [output_dir])
                bvec = io_manager._find_sidecar_for_image(candidate, ".bvec", [output_dir])
                jsn = io_manager._find_sidecar_for_image(candidate, ".json", [output_dir])
                Delta = (
                    io_manager._find_sidecar_for_image(candidate, ".bigdelta", [output_dir])
                    or io_manager._find_sidecar_for_image(candidate, ".Delta", [output_dir])
                )
                delta = io_manager._find_sidecar_for_image(candidate, ".delta", [output_dir])
                preprocessed_dwis.append(
                    DWIFile(img=candidate, bval=bval, bvec=bvec, json=jsn, Delta=Delta, delta=delta, entities=ents)
                )

                gnl_path = self._find_saved_gnl_tensor(candidate, ents)
                if gnl_path:
                    if self._gnl_matches_image_grid(gnl_path, candidate):
                        gnl_map_by_image[candidate] = gnl_path
                        gnl_map_by_image[str(candidate)] = gnl_path
                        if gnl_path not in gnl_maps:
                            gnl_maps.append(gnl_path)
                    else:
                        stale_gnl = True

                mask_path = io_manager._find_mask_for_image(candidate, [output_dir])
                if mask_path:
                    mask_ents = ents.copy()
                    mask_ents["suffix"] = "mask"
                    preprocessed_masks.append(ImageFile(img=mask_path, json=None, entities=mask_ents))
                else:
                    preprocessed_masks.append(None)

        if not preprocessed_dwis:
            return None

        if stale_gnl:
            self.logger.warning(
                "Cached preprocessed DWI outputs were found, but one or more saved GNL tensors "
                "do not match the cached DWI grid. Re-running preprocessing to refresh the "
                "final-space GNL tensor export."
            )
            return None

        cached = {
            "preprocessed_dwis": preprocessed_dwis,
            "preprocessed_masks": preprocessed_masks,
            "current_image": preprocessed_dwis[0]
        }
        if gnl_map_by_image:
            current_gnl = (
                gnl_map_by_image.get(preprocessed_dwis[0].img)
                or gnl_map_by_image.get(str(preprocessed_dwis[0].img))
            )
            cached["gnl_map_by_image"] = gnl_map_by_image
            cached["gnl_maps"] = gnl_maps
            cached["gnl_map"] = current_gnl or gnl_maps[0]
        return cached

    def _should_expect_merged_preprocessed_dwi(self, context: dict) -> bool:
        dmri_cfg = (self.config.get("dmri") or {}).get("preprocessing", {}) or {}
        return self.preprocessing.should_merge(dmri_cfg, context)

    def _find_saved_gnl_tensor(self, dwi_img: Path, entities: dict | None = None) -> Path | None:
        """Find the canonical saved GNL tensor that corresponds to a cached preprocessed DWI."""
        image_entities = (entities or {}).copy()
        if image_entities:
            image_entities["desc"] = "gnl_tensor"
            image_entities["suffix"] = "dwi"
            cached_gnl = reuse_if_exists(image_entities, dwi_img.parent)
            if cached_gnl is not None:
                return cached_gnl.img

        identity = ("sub", "ses", "acq", "rec", "run", "dir", "task")
        siblings = []
        for path in dwi_img.parent.glob("*desc-gnl_tensor*_dwi.nii.gz"):
            candidate = parse_bids_filename(path)
            if all(candidate.get(key) == image_entities.get(key) for key in identity):
                siblings.append(path)
        if len(siblings) == 1:
            return siblings[0]
        return None

    def _gnl_matches_image_grid(self, gnl_img: Path, dwi_img: Path) -> bool:
        """Check whether a saved GNL tensor is on the same grid as the cached DWI."""
        try:
            gnl = nib.load(str(gnl_img))
            dwi = nib.load(str(dwi_img))
            return gnl.shape[:3] == dwi.shape[:3] and np.allclose(gnl.affine, dwi.affine, atol=1e-4)
        except Exception as exc:
            self.logger.warning(f"Could not validate cached GNL tensor grid for {gnl_img.name}: {exc}")
            return False


# Example usage
if __name__ == '__main__':
    # Create configuration
    config = PipelineConfig(
        bids_dir='/data/my_study',
        output_dir='/data/derivatives/qmri-neuropipe',
        n_cpus=8,
        skip_existing=True,
        log_level='INFO'
    )

    # Create and run pipeline
    pipeline = DMRIPipeline(config)
    pipeline.run()  # Processes all subjects automatically
