from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep
from ...core.tracking import flush_tracker, mark_tracker_dirty
from ...core.types import ImageFile
from .tracker import NeuroimagingTracker

# Output folders that sit one level below the session root.
SESSION_SUBDIRS = ('anat', 'dwi', 'relax', 'statistics', 'qc', 'registration')

# ``<step>_status`` context keys -> modality-sheet column.
STEP_STATUS_COLUMNS = {
    # Common / Anat
    'denoising': 'Denoising',
    'gibbs_ringing': 'Gibbs_Ringing',
    'gibbs': 'Gibbs_Ringing',
    'gibbs_correction': 'Gibbs_Correction',  # Relaxometry
    'bias_correction': 'Bias_Correction',
    'brain_masking': 'Brain_Masking',
    'segmentation': 'Segmentation',
    'coregistration': 'Coregistration',
    'reorienting': 'Reorienting',
    # Diffusion
    'eddy': 'Eddy_Correction',
    'eddy_correction': 'Eddy_Correction',
    'topup': 'Topup',
    'synb0': 'SynB0',
    # Relaxometry
    'motion_correction': 'Motion_Correction',
}

# eddy_quad ``qc.json`` keys -> tracker metric names.
EDDY_QUAD_METRICS = (
    ('qc_mot_abs', 'DWI_Motion_Abs_mm'),
    ('qc_mot_rel', 'DWI_Motion_Rel_mm'),
    ('qc_s2s_b0_avg', 'DWI_SNR'),
    ('qc_outliers_tot', 'DWI_Outliers_Total_Pct'),
)

# Session-root folders that show a diffusion model was fitted.
DIFFUSION_MODEL_DIRS = (('dti', 'DTI'), ('dki', 'DKI'), ('noddi', 'NODDI'))


def _infer_modality(output_dir: Path) -> str | None:
    """Guess the tracker modality sheet from the output path."""
    out_str = str(output_dir).lower()
    if 'dwi' in out_str or 'diffusion' in out_str:
        return 'Diffusion'
    if 'anat' in out_str:
        return 'Anatomical'
    if 'relax' in out_str:
        return 'Relaxometry'
    return None


def _session_root(output_dir: Path) -> Path:
    """Session folder: one level up when ``output_dir`` is a modality subfolder."""
    return output_dir.parent if output_dir.name in SESSION_SUBDIRS else output_dir


def _report_data_file(output_dir: Path) -> Path | None:
    """
    The report data for a modality folder (``.../sub-01/ses-01/dwi``).

    Looks in ``<derivatives>/reports/sub-01_ses-01_report-data.json`` first,
    then the older ``report_data.json`` in the session and modality folders.
    """
    from ...core.layout import report_data_candidates

    output_dir = Path(output_dir)
    for candidate in (*report_data_candidates(output_dir.parent), output_dir / "report_data.json"):
        if candidate.exists():
            return candidate
    return None


def _atlas_from_name(name: str) -> str | None:
    """Atlas label from a stats file's ``desc-`` entity, or ``None``."""
    if 'desc-' not in name:
        return None
    return name.split('desc-')[1].split('_')[0]


class TrackingStep(BaseProcessingStep):
    """
    Pipeline step that records per-subject/session results into the
    study-wide ``NeuroimagingTracker`` Excel file.

    What is recorded
    ----------------
    - Per-modality processing statuses (denoising, motion correction, eddy,
      brain masking, coregistration, segmentation, …) inferred from the
      pipeline context and by scanning existing output files on disk.
    - Model fits: for relaxometry, records which of DESPOT1, DESPOT2FM, and
      mcDESPOT were run (``Model_Fits`` column of ``Relaxometry_Status``).
    - Atlas names: the ``Atlases`` column is populated from
      ``context['roi_stats_files']`` keys.
    - QC metrics: DWI motion, SNR, outlier counts from eddy_quad JSON files
      and ``*desc-outliers_stats.json`` sidecar files.

    Filesystem recovery
    -------------------
    If ``roi_stats_files`` is absent from the context (e.g. the current run
    skipped the analysis step but a previous run produced results),
    ``TrackingStep`` automatically scans the ``statistics/`` directory for
    both ``*.csv`` and ``*.tsv`` stat files and reconstructs the atlas name
    list from BIDS ``desc-`` entities in the filenames.
    """

    def __init__(self, config, logger: logging.Logger | None = None, provenance = None):
        super().__init__(config, logger, provenance)
        self.tracker_path = (
            self.config.get('tracker_file') or
            self.config.get('tracker.file') or
            self.config.get('tracker.tracker_file') or
            self.config.get('tracker.path')
        )
        if not self.tracker_path:
            # Try to find it in the output_dir
            out_dir = Path(self.config.get('output_dir', '.'))
            self.tracker_path = out_dir / "study_tracker.xlsx"
        else:
            self.tracker_path = Path(self.tracker_path)

    def run(self, context: dict[str, Any], output_dir: Path, **kwargs) -> dict[str, Any]:
        """
        Aggregate data from the current context and update the tracker.
        """
        if not self.config.get('tracker.enabled', False):
            return context
        tracker = self._resolve_tracker()
        if tracker is None:
            return context

        try:
            self.logger.info(f"Tracker update target: {tracker.excel_path}")
        except Exception:
            pass

        subject = context.get('subject')
        session = context.get('session')
        study = self._resolve_study(context)

        if not subject:
            self.logger.error("Missing subject in context. Cannot update tracker.")
            return context

        self.logger.info(f"Updating study-wide tracker: {tracker.excel_path.name}")
        self._update_baseline(tracker, context, subject, session, study)

        modality = _infer_modality(output_dir)
        if modality:
            self._update_modality_statuses(tracker, context, output_dir, subject, session, study, modality)

        qc_metrics = self._collect_qc_metrics(context, output_dir)
        if qc_metrics:
            tracker.add_metrics(subject, session, qc_metrics, study)

        self._import_report_details(tracker, output_dir, subject, session, study)
        self._update_roi_stats(tracker, context, output_dir, subject, session, study)

        # Save the tracker (force save at the end of subject).
        mark_tracker_dirty(self.config)
        flush_tracker(self.config, force=True)

        return context

    # ------------------------------------------------------------------ #
    # Setup                                                              #
    # ------------------------------------------------------------------ #

    def _resolve_tracker(self):
        """Return the active tracker, creating one from ``tracker_path`` if needed."""
        tracker = self.config.tracker
        if not tracker:
            if not self.tracker_path:
                self.logger.warning("No tracker file specified and no active tracker in config. Skipping TrackingStep.")
                return None
            tracker = NeuroimagingTracker(self.tracker_path, logger=self.logger)
            self.config.tracker = tracker
        return tracker

    def _resolve_study(self, context: dict[str, Any]):
        study = (
            context.get('study_name') or
            self.config.get('study_name') or
            self.config.get('study.name') or
            self.config.get('tracker.study_name') or
            self.config.get('tracker.study')
        )
        if study is not None and str(study).strip().lower() == 'nan':
            study = None
        return study

    def _update_baseline(self, tracker, context, subject, session, study) -> None:
        """Record when and where this subject/session was last processed."""
        metadata = {
            "Last_Seen_Date": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "BIDS_Dir": str(self.config.get('bids_dir', '')),
            "Output_Dir": str(self.config.get('output_dir', ''))
        }
        # Add any extra metadata from context if available (e.g. from participants.tsv)
        if 'subject_metadata' in context:
            metadata.update(context['subject_metadata'])

        tracker.update_metadata(subject, session, metadata, study)
        tracker.update_status(subject, session, "Overall_Pipeline", "Complete", study)

    # ------------------------------------------------------------------ #
    # Per-modality statuses                                              #
    # ------------------------------------------------------------------ #

    def _update_modality_statuses(self, tracker, context, output_dir, subject, session, study, modality) -> None:
        session_root = _session_root(output_dir)

        # Self-healing: detect existing outputs on disk
        detected_statuses = self._detect_existing_outputs(output_dir, subject, session)

        # Start with detected statuses for THIS modality as defaults
        final_statuses = {k: v for k, v in detected_statuses.get(modality, {}).items()}

        # Cross-modality recovery: statuses detected for other modalities
        # (e.g. Anatomical during a Diffusion run) are written immediately.
        for mod, statuses in detected_statuses.items():
            if mod != modality and statuses:
                for col, stat in statuses.items():
                    tracker.update_status(subject, session, col, stat, study, modality=mod)

        # Segmentation is often study-wide
        if 'Segmentation' in detected_statuses.get('Anatomical', {}) and modality == 'Anatomical':
            final_statuses.update(detected_statuses['Anatomical'])

        self._merge_context_statuses(tracker, context, final_statuses, subject, session, study)

        for col, stat in final_statuses.items():
            tracker.update_status(subject, session, col, stat, study, modality=modality)

        self._update_atlases(tracker, context, session_root, subject, session, study, modality)
        self._update_model_fits(tracker, context, session_root, subject, session, study, modality)

        overall_stat = final_statuses.get('Overall_Status', 'Complete')
        tracker.update_status(subject, session, "Overall_Status", overall_stat, study, modality=modality)

    def _merge_context_statuses(self, tracker, context, final_statuses, subject, session, study) -> None:
        """Override detected statuses with ``<step>_status`` values from the context."""
        for key, val in context.items():
            if not (key.endswith('_status') and isinstance(val, str)):
                continue
            base_key = key[:-7]  # remove _status
            target_col = STEP_STATUS_COLUMNS.get(base_key.lower())
            if target_col:
                final_statuses[target_col] = val

            # Always update the legacy Processing_Status sheet for backward compatibility
            mod_name = base_key.replace("_", " ").title().replace(" ", "")
            tracker.update_status(subject, session, mod_name, val, study)

            # Method detection from context
            is_complete = val.lower() in ['complete', 'completed', 'completed (cached)']
            if base_key.lower() == 'recon_all' and is_complete:
                final_statuses['Segmentation'] = 'Complete'
                final_statuses['Segmentation_Method'] = 'FreeSurfer'
            elif base_key.lower() == 'fsl_anat' and is_complete:
                final_statuses['Segmentation'] = 'Complete'
                final_statuses['Segmentation_Method'] = 'FSL_Anat'
            elif (base_key.lower() == 'b1_mapping' or base_key.lower() == 'b1_mapping_method') and is_complete:
                final_statuses['B1_Mapping_Method'] = context.get('b1_method', 'Unknown')

    def _update_atlases(self, tracker, context, session_root, subject, session, study, modality) -> None:
        """Record atlas names, recovering them from ``statistics/`` when absent from context."""
        roi_files = context.get('roi_stats_files', {})
        if roi_files:
            atlases = ", ".join(sorted(roi_files.keys()))
            tracker.update_status(subject, session, "Atlases", atlases, study, modality=modality)
            return
        # Filesystem recovery: check both .csv and .tsv stats files.
        # The recovered entries are added to the context's mapping, as before.
        stats_dir = session_root / "statistics"
        if not stats_dir.exists():
            return
        recovered_atlases = []
        for stat_file in list(stats_dir.glob("*.tsv")) + list(stats_dir.glob("*.csv")):
            atlas = _atlas_from_name(stat_file.name)
            if atlas is not None and atlas not in recovered_atlases:
                recovered_atlases.append(atlas)
                roi_files[atlas] = stat_file
        if recovered_atlases:
            tracker.update_status(subject, session, "Atlases", ", ".join(sorted(set(recovered_atlases))), study, modality=modality)

    def _update_model_fits(self, tracker, context, session_root, subject, session, study, modality) -> None:
        models = context.get('models_fitted', [])
        if not models and 'model_fits' in context:
            models = context['model_fits']

        if modality == 'Diffusion':
            if not models:
                model_hints = [label for folder, label in DIFFUSION_MODEL_DIRS if (session_root / folder).exists()]
                if model_hints:
                    models = model_hints
            if models:
                model_str = ", ".join(models) if isinstance(models, list) else str(models)
                tracker.update_status(subject, session, "Model_Fits", model_str, study, modality='Diffusion')

        elif modality == 'Relaxometry':
            if not models:
                # Filesystem recovery: look for model subdirectories
                models_dir = session_root / "models"
                if models_dir.exists():
                    models = [d.name for d in models_dir.iterdir() if d.is_dir()]
            if models:
                model_str = ", ".join(sorted(models)) if isinstance(models, list) else str(models)
                tracker.update_status(subject, session, "Model_Fits", model_str, study, modality='Relaxometry')

    # ------------------------------------------------------------------ #
    # QC metrics                                                         #
    # ------------------------------------------------------------------ #

    def _collect_qc_metrics(self, context, output_dir) -> dict[str, Any]:
        """Gather QC metrics from disk, report data and context, in priority order."""
        qc_metrics: dict[str, Any] = {}
        self._add_outlier_file_metrics(qc_metrics, output_dir)
        self._add_eddy_quad_metrics(qc_metrics, output_dir)
        if not qc_metrics or 'DWI_Motion_Abs_mm' not in qc_metrics:
            self._recover_report_qc_metrics(qc_metrics, output_dir)
        self._add_context_qc_metrics(qc_metrics, context)
        self._add_context_outlier_stats(qc_metrics, context)
        # Record zero outliers explicitly when neither disk nor context had counts.
        qc_metrics.setdefault('DWI_Outliers_Removed_Volumes', 0)
        qc_metrics.setdefault('DWI_Outliers_Total_Volumes', 0)
        qc_metrics.setdefault('DWI_Outliers_Removed_Pct', 0.0)
        self._add_scan_metadata(qc_metrics, context)
        self._add_outlier_slice_count(qc_metrics, output_dir)
        return qc_metrics

    def _add_outlier_file_metrics(self, qc_metrics, output_dir) -> None:
        """Sum ``*desc-outliers_stats.json`` files (removed volumes, per-shell counts)."""
        total_removed = 0
        total_vols = 0
        bval_stats_agg: dict[Any, dict[str, int]] = {}

        for out_json in output_dir.glob("*desc-outliers_stats.json"):
            try:
                with open(out_json) as f:
                    stats = json.load(f)
                total_removed += stats.get('removed_volumes', 0)
                total_vols += stats.get('total_volumes', 0)
                for b_entry in stats.get('bvalue_stats', []):
                    bv = b_entry.get('b_value', 0)
                    if bv not in bval_stats_agg:
                        bval_stats_agg[bv] = {'total': 0, 'removed': 0}
                    bval_stats_agg[bv]['total'] += b_entry.get('total', 0)
                    bval_stats_agg[bv]['removed'] += b_entry.get('removed', 0)
            except Exception as e:
                self.logger.warning(f"Failed to read outlier stats {out_json.name}: {e}")

        if total_vols > 0:
            qc_metrics['DWI_Outliers_Removed_Volumes'] = total_removed
            qc_metrics['DWI_Outliers_Removed_Pct'] = (total_removed / total_vols) * 100
            qc_metrics['DWI_Outliers_Total_Volumes'] = total_vols

        for bv, counts in bval_stats_agg.items():
            qc_metrics[f'DWI_Bval_{bv}_Total'] = counts['total']
            qc_metrics[f'DWI_Bval_{bv}_Removed'] = counts['removed']
            if counts['total'] > 0:
                qc_metrics[f'DWI_Bval_{bv}_Pct'] = (counts['removed'] / counts['total']) * 100

    def _add_eddy_quad_metrics(self, qc_metrics, output_dir) -> None:
        """Average eddy_quad metrics over ``qc/eddy_quad*/qc.json`` and ``qc_summary.json``."""
        quad_files = list(output_dir.glob("qc/eddy_quad*/qc.json")) + \
            list(output_dir.glob("qc/eddy_quad*/qc_summary.json"))
        all_quad_metrics: dict[str, list] = {}

        for q_json in quad_files:
            try:
                with open(q_json) as f:
                    m = json.load(f)

                # Our persistent summary already has the DWI_ prefixes
                if q_json.name == "qc_summary.json":
                    for k, v in m.items():
                        if k.startswith("DWI_"):
                            all_quad_metrics.setdefault(k, [])
                            try:
                                all_quad_metrics[k].append(float(v))
                            except Exception as exc:
                                self.logger.debug(f"Skipping non-numeric QC metric {k}={v!r}: {exc}")
                    continue

                for src_key, target_key in EDDY_QUAD_METRICS:
                    if src_key in m:
                        all_quad_metrics.setdefault(target_key, []).append(m[src_key])

                # CNR per shell (list of dicts)
                if 'cnr' in m and isinstance(m['cnr'], list):
                    for entry in m['cnr']:
                        label = entry.get('Metric', 'Unknown')
                        val = entry.get('Value', 0)
                        all_quad_metrics.setdefault(f"DWI_{label.replace(' ', '_')}_CNR", []).append(val)
            except Exception as e:
                self.logger.warning(f"Failed to read QC metrics {q_json}: {e}")

        for k, vals in all_quad_metrics.items():
            if vals:
                qc_metrics[k] = np.mean(vals)
                if 'Motion_Rel' in k:
                    qc_metrics['DWI_Motion_FD_Mean'] = qc_metrics[k]  # Alias Rel to FD Mean

    def _recover_report_qc_metrics(self, qc_metrics, output_dir) -> None:
        """Fallback: read QC tables from the report data when eddy_quad files are gone."""
        report_data_file = _report_data_file(output_dir)
        if report_data_file is None:
            return
        try:
            self.logger.debug(f"Attempting to recover metrics from {report_data_file}")
            with open(report_data_file) as f:
                rd = json.load(f)

            # report_data.json -> dmri -> steps -> [{name: "Quality Control", tables: [...]}, ...]
            for step in rd.get('dmri', {}).get('steps', []):
                if step.get('name') != 'Quality Control':
                    continue
                for table in step.get('tables', []):
                    title = table.get('title', '')
                    rows = table.get('rows', [])
                    if 'Motion' in title:
                        self._recover_motion_rows(qc_metrics, rows)
                    elif 'CNR' in title:
                        self._recover_cnr_rows(qc_metrics, rows)
                    elif 'Outliers Summary' in title:
                        self._recover_outlier_rows(qc_metrics, rows)
        except Exception as e:
            self.logger.warning(f"Failed to recover metrics from report_data.json: {e}")

    @staticmethod
    def _recover_motion_rows(qc_metrics, rows) -> None:
        for row in rows:
            m_name = row.get('Metric', '')
            val = row.get('Value')
            if val is None:
                continue
            if 'Absolute' in m_name:
                qc_metrics['DWI_Motion_Abs_mm'] = float(val)
            elif 'Relative' in m_name:
                qc_metrics['DWI_Motion_Rel_mm'] = float(val)
                qc_metrics['DWI_Motion_FD_Mean'] = float(val)

    @staticmethod
    def _recover_cnr_rows(qc_metrics, rows) -> None:
        for row in rows:
            # Shell row looks like {'Shell': 'Shell 1 (CNR)', 'Value': '14.96'}
            sh = row.get('Shell', row.get('Metric', ''))
            val = row.get('Value')
            if val is not None:
                key = f"DWI_{sh.replace(' ', '_').replace('(', '').replace(')', '')}"
                qc_metrics[key] = float(val)

    def _recover_outlier_rows(self, qc_metrics, rows) -> None:
        for row in rows:
            m_name = row.get('Metric', '')
            val = row.get('Value')
            if val is not None and 'Total Outliers (%)' in m_name:
                try:
                    qc_metrics['DWI_Outliers_Total_Pct'] = float(str(val).replace('%', '').strip())
                except Exception as exc:
                    self.logger.debug(f"Skipping non-numeric outlier percentage {val!r}: {exc}")

    @staticmethod
    def _add_context_qc_metrics(qc_metrics, context) -> None:
        """Context ``qc_metrics`` fill gaps; ``qc_registry`` entries override."""
        for k, v in context.get('qc_metrics', {}).items():
            if k.startswith('QC_DWI_'):
                new_k = k.replace('QC_DWI_', 'DWI_')
                if new_k not in qc_metrics:
                    qc_metrics[new_k] = v
            elif k.startswith('DWI_'):
                if k not in qc_metrics:
                    qc_metrics[k] = v

        for _img_name, record in context.get('qc_registry', {}).items():
            for k, v in record.items():
                if k.startswith('QC_DWI_'):
                    qc_metrics[k.replace('QC_DWI_', 'DWI_')] = v
                elif k.startswith('DWI_'):
                    qc_metrics[k] = v

    @staticmethod
    def _add_context_outlier_stats(qc_metrics, context) -> None:
        """Fill outlier counts from the outlier-removal step's context stats."""
        outlier_stats = context.get('outlier_stats', {})
        if not (isinstance(outlier_stats, dict) and outlier_stats):
            return
        total_vols = outlier_stats.get('total_volumes')
        removed_vols = outlier_stats.get('removed_volumes')
        removed_pct = outlier_stats.get('percent_removed')

        if removed_vols is not None and 'DWI_Outliers_Removed_Volumes' not in qc_metrics:
            qc_metrics['DWI_Outliers_Removed_Volumes'] = removed_vols
        if total_vols is not None and 'DWI_Outliers_Total_Volumes' not in qc_metrics:
            qc_metrics['DWI_Outliers_Total_Volumes'] = total_vols
        if removed_pct is not None and 'DWI_Outliers_Removed_Pct' not in qc_metrics:
            qc_metrics['DWI_Outliers_Removed_Pct'] = removed_pct

        for b_entry in outlier_stats.get('bvalue_stats', []) or []:
            bv = b_entry.get('b_value', 0)
            if f'DWI_Bval_{bv}_Total' not in qc_metrics:
                qc_metrics[f'DWI_Bval_{bv}_Total'] = b_entry.get('total', 0)
            if f'DWI_Bval_{bv}_Removed' not in qc_metrics:
                qc_metrics[f'DWI_Bval_{bv}_Removed'] = b_entry.get('removed', 0)
            if f'DWI_Bval_{bv}_Pct' not in qc_metrics and b_entry.get('total', 0) > 0:
                qc_metrics[f'DWI_Bval_{bv}_Pct'] = (b_entry.get('removed', 0) / b_entry.get('total', 1)) * 100

    def _add_scan_metadata(self, qc_metrics, context) -> None:
        """Volumes, voxel size and rounded b-values of ``context['current_image']``."""
        current_img = context.get('current_image')
        if not isinstance(current_img, ImageFile):
            return
        try:
            img_path = Path(current_img.img)
            if not img_path.exists():
                return
            img = nib.load(str(img_path))
            if len(img.shape) > 3:
                qc_metrics['DWI_Directions'] = img.shape[3]
            pixdim = img.header.get_zooms()[:3]
            qc_metrics['DWI_Resolution'] = " x ".join([f"{p:.2f}" for p in pixdim])
            if hasattr(current_img, 'bval') and current_img.bval and current_img.bval.exists():
                bvals = np.loadtxt(current_img.bval)
                unique_b = np.unique(np.round(bvals, -1)).astype(int)
                qc_metrics['DWI_Bvals'] = ", ".join(map(str, unique_b))
        except Exception as e:
            self.logger.warning(f"Failed to extract scan metadata for tracker: {e}")

    def _add_outlier_slice_count(self, qc_metrics, output_dir) -> None:
        """Total slices flagged in the first ``*.eddy_outlier_map``."""
        outlier_maps = list(output_dir.glob("*.eddy_outlier_map"))
        if not outlier_maps:
            return
        try:
            out_data = np.loadtxt(outlier_maps[0], skiprows=1)
            qc_metrics['DWI_Total_Outlier_Slices'] = int(np.sum(out_data))
        except Exception as exc:
            self.logger.debug(f"Could not read eddy outlier map {outlier_maps[0]}: {exc}")

    # ------------------------------------------------------------------ #
    # Report details and ROI stats                                       #
    # ------------------------------------------------------------------ #

    def _import_report_details(self, tracker, output_dir, subject, session, study) -> None:
        """Copy step details and table rows from ``report_data.json`` into the tracker."""
        report_data_file = _report_data_file(output_dir)
        if report_data_file is None:
            return
        try:
            with open(report_data_file) as f:
                rd = json.load(f)

            for step in rd.get('dmri', {}).get('steps', []):
                step_name = step.get('name', 'Unknown')
                details = step.get('details', {})
                if details:
                    tracker.log_processing_step(subject, session, 'Diffusion', step_name, details, study)
                # Table rows (QC tables, outliers, ...) become step details too
                for table in step.get('tables', []):
                    title = table.get('title', step_name)
                    for row in table.get('rows', []):
                        row_details = {k: v for k, v in row.items() if k not in ['figures']}
                        if row_details:
                            tracker.log_processing_step(subject, session, 'Diffusion', title, row_details, study)

            for step in rd.get('anat', {}).get('steps', []):
                step_name = step.get('name', 'Unknown')
                details = step.get('details', {})
                if details:
                    tracker.log_processing_step(subject, session, 'Anatomical', step_name, details, study)

            self.logger.debug(f"Imported processing details from {report_data_file.name}")
        except Exception as e:
            self.logger.warning(f"Failed to import processing details from report: {e}")

    def _update_roi_stats(self, tracker, context, output_dir, subject, session, study) -> None:
        roi_files = context.get('roi_stats_files', {}).copy()

        # Recover ROI stats from disk if missing
        stats_dir = output_dir / "statistics"
        if stats_dir.exists():
            for tsv in stats_dir.glob("*.tsv"):
                atlas_name = _atlas_from_name(tsv.name)
                if atlas_name is None:
                    atlas_name = "Unknown"
                if atlas_name not in roi_files:
                    roi_files[atlas_name] = tsv

        try:
            self.logger.info(
                f"Tracker ROI stats: {len(roi_files)} atlas TSV(s) found: {', '.join(sorted(roi_files.keys()))}"
            )
        except Exception:
            pass

        for atlas_name, tsv_path in roi_files.items():
            tracker.add_roi_stats(subject, session, Path(tsv_path), atlas_name, study)

    def _detect_existing_outputs(self, output_dir: Path, subject: str, session: str | None) -> dict[str, dict[str, str]]:
        """Scan the output directory and associated derivatives to see what has already been completed."""
        results = {'Anatomical': {}, 'Diffusion': {}, 'Relaxometry': {}}
        # Normalize session - strip ses- prefix if present to avoid double-prefix
        session_clean = str(session).replace("ses-", "") if session else None
        ses_suffix = f"_ses-{session_clean}" if session_clean else ""
        sub_prefix = f"sub-{subject}{ses_suffix}"

        # Determine session root (one level up if we are in anat/dwi/relax)
        session_root = _session_root(output_dir)

        # 1. FreeSurfer / Segmentation (Anatomical)
        from ...core.utils import resolve_freesurfer_subjects_dir
        recon_cfg = self.config.get("anat.preprocessing.recon_all", {}) or {}
        fs_dir = resolve_freesurfer_subjects_dir(
            self.config, recon_cfg.get("subjects_dir")
        ) / sub_prefix
        if (fs_dir / "mri" / "brain.mgz").exists():
            results['Anatomical']['Segmentation'] = 'Complete'
            results['Anatomical']['Segmentation_Method'] = 'FreeSurfer'

        # Check fsl_anat
        fsl_anat_dir = session_root / "anat" / f"{sub_prefix}_T1w.anat"
        if (fsl_anat_dir / "T1_biascorr_brain.nii.gz").exists():
             results['Anatomical']['Segmentation'] = 'Complete'
             results['Anatomical']['Segmentation_Method'] = 'FSL_Anat'

        # 2. Preprocessing Markers
        anat_path = session_root / "anat"
        dwi_path = session_root / "dwi"
        relax_path = session_root / "relax"

        # Anatomical - Generalize for T1w and T2w and other entities
        if anat_path.exists():
            # Check for generic "brain_mask" desc
            if list(anat_path.glob("*desc-*brain_mask.nii.gz")):
                results['Anatomical']['Brain_Masking'] = 'Complete'

            # Check for denoised (T1w or T2w)
            if list(anat_path.glob("*desc-*denoised*.nii.gz")):
                results['Anatomical']['Denoising'] = 'Complete'

            # Check for gibbs (T1w or T2w)
            if list(anat_path.glob("*desc-*gibbs*.nii.gz")):
                results['Anatomical']['Gibbs_Ringing'] = 'Complete'

            # Check for bias (T1w or T2w)
            if list(anat_path.glob("*desc-*bias*.nii.gz")):
                results['Anatomical']['Bias_Correction'] = 'Complete'

            # Check for reorienting
            if list(anat_path.glob("*desc-*reorient*.nii.gz")):
                results['Anatomical']['Reorienting'] = 'Complete'

            # Check for coregistration (T2 to T1 or vice-versa)
            if list(anat_path.glob("*desc-*coreg*.nii.gz")):
                results['Anatomical']['Coregistration'] = 'Complete'

            # Check for normalization
            if list(anat_path.glob("*desc-*norm*.nii.gz")):
                results['Anatomical']['Coregistration'] = 'Complete' # Standard space usually implies coreg/norm done
                # Results could also distinguish if we have separate columns

        # Diffusion
        if dwi_path.exists():
            if list(dwi_path.glob("*desc-*denoised_dwi.nii.gz")): results['Diffusion']['Denoising'] = 'Complete'
            if list(dwi_path.glob("*desc-*gibbs_dwi.nii.gz")): results['Diffusion']['Gibbs_Ringing'] = 'Complete'

            # Eddy can be _desc-eddy_ or _desc-preproc_
            if list(dwi_path.glob("*_desc-eddy_*.nii.gz")) or list(dwi_path.glob("*_desc-preproc_*.nii.gz")):
                results['Diffusion']['Eddy_Correction'] = 'Complete'

            # Topup/SynB0 (check qc or dwi folder)
            qc_path = session_root / "qc"
            if list(qc_path.glob("topup_*")) or list(dwi_path.glob("*_desc-topup_*.nii.gz")): results['Diffusion']['Topup'] = 'Complete'
            if list(qc_path.glob("synb0_*")) or list(dwi_path.glob("*_desc-synb0_*.nii.gz")): results['Diffusion']['SynB0'] = 'Complete'

            if list(dwi_path.glob("*_coreg.nii.gz")) or (session_root / "registration").exists():
                results['Diffusion']['Coregistration'] = 'Complete'

        # Relaxometry
        if relax_path.exists():
            if list(relax_path.glob("*_desc-motion_relaxed.nii.gz")): results['Relaxometry']['Motion_Correction'] = 'Complete'
            if list(relax_path.glob("*_desc-denoised_*.nii.gz")): results['Relaxometry']['Denoising'] = 'Complete'

        # 3. Model Fits & Analysis
        stats_dir = session_root / "statistics"
        if stats_dir.exists() and list(stats_dir.glob("*.tsv")):
            results['Anatomical']['Analysis'] = 'Complete'
            results['Diffusion']['Analysis'] = 'Complete'
            results['Relaxometry']['Analysis'] = 'Complete'

        return results
