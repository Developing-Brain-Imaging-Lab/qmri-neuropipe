"""
FreeSurfer Recon-all step.
"""

from pathlib import Path
from typing import Optional, Any

from ...core import BaseProcessingStep, ValidationError
from ...core.types import ImageFile
from ...core.utils import resolve_freesurfer_subjects_dir
from ...interfaces import freesurfer
from ...io.bids import build_bids_name
from ...io.derivative_tables import roi_stats_path, write_roi_stats
from ...io.anat.bids import bids_find_t1w
import pandas as pd

class ReconAllStep(BaseProcessingStep):
    """
    Run FreeSurfer recon-all.
    """
    
    def __init__(self, config, logger=None, provenance=None):
        super().__init__(config, logger, provenance)
        # Look up config in anat.preprocessing.recon_all
        anat_cfg = config.get("anat", {}).get("preprocessing", {})
        self.recon_config = anat_cfg.get("recon_all", {})
        self.enabled = self.recon_config.get("enabled", False)
        self.method = self.recon_config.get("method", "standard") # Default to standard
        
        base_args = self.recon_config.get("args", "-all")
        extra_args = self.recon_config.get("extra_args", "")
        self.args = f"{base_args} {extra_args}".strip()
        self.subjects_dir = self.recon_config.get("subjects_dir")
        longitudinal = self.recon_config.get("longitudinal", {}) or {}
        if isinstance(longitudinal, bool):
            longitudinal = {"enabled": longitudinal}
        self.longitudinal_config = longitudinal
        self.longitudinal = bool(longitudinal.get("enabled", False))
        
        # Check global use_freesurfer flag (or nested in generic options)
        # Checking: anat.use_freesurfer OR anat.preprocessing.use_freesurfer
        self.use_freesurfer = config.get("anat", {}).get("use_freesurfer", False) or \
                              config.get("anat", {}).get("preprocessing", {}).get("use_freesurfer", False)

    @staticmethod
    def _is_t2w_image(image: Any) -> bool:
        if not image:
            return False
        entities = getattr(image, "entities", {}) or {}
        suffix = str(entities.get("suffix", "")).lower()
        if suffix == "t2w":
            return True
        img_path = getattr(image, "img", image)
        try:
            name = Path(img_path).name.lower()
        except Exception:
            return False
        return "_t2w" in name

    @staticmethod
    def _select_recon_input(context: Optional[dict], input_image: Any) -> Any:
        if not context:
            return input_image
        pre_t1 = context.get("preprocessed_t1w")
        if pre_t1:
            return pre_t1
        t1w_files = context.get("t1w_files") or []
        if t1w_files:
            return t1w_files[0]
        return input_image

    @staticmethod
    def _aparc_aseg_path(subj_dir: Path) -> Path:
        return subj_dir / "mri" / "aparc+aseg.mgz"

    @classmethod
    def critical_outputs(cls, subj_dir: Path) -> list[Path]:
        return [
            subj_dir / "mri" / "brain.mgz",
            subj_dir / "mri" / "aseg.mgz",
            cls._aparc_aseg_path(subj_dir),
            subj_dir / "surf" / "lh.white",
            subj_dir / "surf" / "rh.white",
            subj_dir / "scripts" / "recon-all.done",
        ]

    @classmethod
    def clinical_outputs(cls, subj_dir: Path) -> list[Path]:
        return [
            subj_dir / "mri" / "brainmask.mgz",
            cls._aparc_aseg_path(subj_dir),
            subj_dir / "surf" / "lh.white",
            subj_dir / "surf" / "rh.white",
        ]

    @classmethod
    def has_complete_recon(cls, subj_dir: Path, method: Optional[str] = None) -> bool:
        method = str(method or "").lower()
        standard_complete = all(path.exists() for path in cls.critical_outputs(subj_dir))
        clinical_complete = (
            all(path.exists() for path in cls.clinical_outputs(subj_dir))
            and ((subj_dir / "mri" / "native.mgz").exists() or (subj_dir / "mri" / "brain.mgz").exists())
        )
        if method == "clinical":
            return clinical_complete
        if method == "standard":
            return standard_complete
        return standard_complete or clinical_complete

    @staticmethod
    def longitudinal_subject_id(timepoint_id: str, base_id: str) -> str:
        return f"{timepoint_id}.long.{base_id}"

    @staticmethod
    def longitudinal_base_id(subject: str, configured: Optional[str] = None) -> str:
        value = str(configured or "sub-{subject}_base")
        try:
            return value.format(subject=subject)
        except (KeyError, ValueError) as exc:
            raise ValidationError(
                "FreeSurfer longitudinal base_id may only use the {subject} placeholder."
            ) from exc

    @staticmethod
    def _normalize_session_label(value: Any) -> str:
        label = str(value)
        return label[4:] if label.startswith("ses-") else label

    def _timepoint_specs(
        self,
        subject: str,
        current_session: Optional[str],
        current_input: Any,
    ) -> list[dict[str, Any]]:
        """Resolve configured or BIDS-discovered longitudinal timepoints."""
        configured = self.longitudinal_config.get("timepoints") or []
        specs: list[dict[str, Any]] = []

        if configured:
            for item in configured:
                if isinstance(item, dict):
                    session = item.get("session") or item.get("ses")
                    timepoint_id = item.get("id") or item.get("subject_id")
                    image = item.get("input") or item.get("in_file")
                else:
                    value = str(item)
                    session = None if value.startswith("sub-") else value
                    timepoint_id = value if value.startswith("sub-") else None
                    image = None

                if session is None and timepoint_id and "_ses-" in str(timepoint_id):
                    session = str(timepoint_id).split("_ses-", 1)[1]

                if session is not None:
                    session = self._normalize_session_label(session)
                if not timepoint_id:
                    timepoint_id = f"sub-{subject}"
                    if session:
                        timepoint_id += f"_ses-{session}"
                if image is None and session:
                    images = bids_find_t1w(
                        Path(self.config.bids_dir)
                        / f"sub-{subject}"
                        / f"ses-{session}"
                        / "anat"
                    )
                    if images:
                        image = images[0]
                specs.append({"id": str(timepoint_id), "session": session, "input": image})
        else:
            subject_dir = Path(self.config.bids_dir) / f"sub-{subject}"
            session_dirs = sorted(path for path in subject_dir.glob("ses-*") if path.is_dir())
            if session_dirs:
                for session_dir in session_dirs:
                    session = session_dir.name[4:]
                    images = bids_find_t1w(session_dir / "anat")
                    if images:
                        specs.append({
                            "id": f"sub-{subject}_ses-{session}",
                            "session": session,
                            "input": images[0],
                        })
            else:
                images = bids_find_t1w(subject_dir / "anat")
                if images:
                    specs.append({"id": f"sub-{subject}", "session": None, "input": images[0]})

        current_session = (
            self._normalize_session_label(current_session)
            if current_session is not None
            else None
        )
        current_id = f"sub-{subject}"
        if current_session:
            current_id += f"_ses-{current_session}"
        matched_current = False
        for spec in specs:
            if spec["id"] == current_id or spec.get("session") == current_session:
                spec["id"] = current_id
                spec["session"] = current_session
                spec["input"] = current_input
                matched_current = True
                break
        if not matched_current:
            specs.append({"id": current_id, "session": current_session, "input": current_input})

        seen: set[str] = set()
        unique_specs = []
        for spec in specs:
            if spec["id"] not in seen:
                seen.add(spec["id"])
                unique_specs.append(spec)
        return unique_specs

    def _run_longitudinal_unlocked(
        self,
        *,
        subject: str,
        session: Optional[str],
        current_input: Any,
        subjects_dir: Path,
        n_threads: int,
        force: bool,
    ) -> tuple[Path, Path, Path, list[str]]:
        if self.method != "standard":
            raise ValidationError(
                "FreeSurfer longitudinal processing requires recon_all.method: standard."
            )

        specs = self._timepoint_specs(subject, session, current_input)
        timepoint_ids = [spec["id"] for spec in specs]
        if not timepoint_ids:
            raise ValidationError("No T1w timepoints were found for longitudinal recon-all.")

        base_id = self.longitudinal_base_id(
            subject, self.longitudinal_config.get("base_id")
        )
        if base_id in timepoint_ids:
            raise ValidationError("FreeSurfer longitudinal base_id must differ from every timepoint ID.")

        current_id = f"sub-{subject}"
        if session:
            current_id += f"_ses-{self._normalize_session_label(session)}"
        if current_id not in timepoint_ids:
            raise ValidationError(f"Current longitudinal timepoint {current_id} was not resolved.")

        import shutil

        # Stage 1: independent cross-sectional reconstructions for every timepoint.
        for spec in specs:
            cross_dir = subjects_dir / spec["id"]
            if force and cross_dir.exists():
                shutil.rmtree(cross_dir)
            if not self.has_complete_recon(cross_dir, method="standard"):
                if not spec.get("input"):
                    raise ValidationError(
                        f"Cross-sectional FreeSurfer input is missing for {spec['id']}. "
                        "Provide longitudinal.timepoints[].input or process that timepoint first."
                    )
                if self._is_t2w_image(spec["input"]):
                    raise ValidationError(f"Longitudinal timepoint {spec['id']} resolved to a T2w image.")
                self.logger.info(f"Running cross-sectional recon-all for {spec['id']}...")
                freesurfer.recon_all(
                    in_file=spec["input"],
                    subject_id=spec["id"],
                    subjects_dir=subjects_dir,
                    openmp=n_threads,
                    extra_args=self.args,
                )
            if not self.has_complete_recon(cross_dir, method="standard"):
                raise ValidationError(f"Cross-sectional recon-all is incomplete for {spec['id']}.")

        # Stage 2: unbiased within-subject template.
        base_dir = subjects_dir / base_id
        if force and base_dir.exists():
            shutil.rmtree(base_dir)
        if not self.has_complete_recon(base_dir, method="standard"):
            self.logger.info(
                f"Creating FreeSurfer longitudinal base {base_id} from {len(timepoint_ids)} timepoint(s)..."
            )
            freesurfer.recon_all_base(
                timepoint_ids=timepoint_ids,
                base_id=base_id,
                subjects_dir=subjects_dir,
                openmp=n_threads,
                extra_args=self.longitudinal_config.get("base_args", "-all"),
            )
        if not self.has_complete_recon(base_dir, method="standard"):
            raise ValidationError(f"FreeSurfer longitudinal base is incomplete: {base_dir}")

        # Stage 3: initialize each longitudinal timepoint from the base.
        for timepoint_id in timepoint_ids:
            long_id = self.longitudinal_subject_id(timepoint_id, base_id)
            long_dir = subjects_dir / long_id
            if force and long_dir.exists():
                shutil.rmtree(long_dir)
            if not self.has_complete_recon(long_dir, method="standard"):
                self.logger.info(f"Running longitudinal recon-all for {timepoint_id}...")
                freesurfer.recon_all_longitudinal(
                    timepoint_id=timepoint_id,
                    base_id=base_id,
                    subjects_dir=subjects_dir,
                    openmp=n_threads,
                    extra_args=self.longitudinal_config.get("long_args", "-all"),
                )
            if not self.has_complete_recon(long_dir, method="standard"):
                raise ValidationError(f"Longitudinal recon-all is incomplete: {long_dir}")

        current_cross_dir = subjects_dir / current_id
        current_long_dir = subjects_dir / self.longitudinal_subject_id(current_id, base_id)
        return current_long_dir, current_cross_dir, base_dir, timepoint_ids

    def _run_longitudinal(
        self,
        *,
        subject: str,
        session: Optional[str],
        current_input: Any,
        subjects_dir: Path,
        n_threads: int,
        force: bool,
    ) -> tuple[Path, Path, Path, list[str]]:
        """Serialize shared base/long writes across parallel session workers."""
        subjects_dir.mkdir(parents=True, exist_ok=True)
        lock_path = subjects_dir / f".sub-{subject}.longitudinal.lock"
        with lock_path.open("a+") as lock_file:
            try:
                import fcntl
            except ImportError:  # pragma: no cover - FreeSurfer targets POSIX systems.
                fcntl = None
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                return self._run_longitudinal_unlocked(
                    subject=subject,
                    session=session,
                    current_input=current_input,
                    subjects_dir=subjects_dir,
                    n_threads=n_threads,
                    force=force,
                )
            finally:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def run(self, first_arg, output_dir: Path, **kwargs) -> Any:
        # Check explicit enable OR use_freesurfer
        if not self.enabled and not self.use_freesurfer:
             self.logger.info("ReconAllStep disabled.")
             return first_arg

        context, input_image = self.unpack_input(first_arg)
        recon_input = self._select_recon_input(context, input_image)
        
        # Subject ID logic
        sub = context.get('subject') if context else None
        if not sub and hasattr(input_image, 'entities'):
             sub = input_image.entities.get('sub')
        
        if not sub:
             self.logger.warning("Could not determine subject ID for recon-all. Using 'subject'.")
             sub = "subject"
             
        ses = context.get('session') if context else getattr(input_image, 'entities', {}).get('ses')
        
        fs_sub_id = f"sub-{sub}"
        if ses:
             fs_sub_id += f"_ses-{ses}"

        # FS Directory
        fs_dir = resolve_freesurfer_subjects_dir(self.config, self.subjects_dir)
        subj_dir = fs_dir / fs_sub_id
        if self.longitudinal:
            base_id = self.longitudinal_base_id(
                str(sub), self.longitudinal_config.get("base_id")
            )
            subj_dir = fs_dir / self.longitudinal_subject_id(fs_sub_id, base_id)
        
        # === FAST PATH: Check if we can skip everything ===
        # Define expected output files
        out_name = build_bids_name({
            'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'T1w'
        })
        t1w_nii = output_dir / out_name
        mask_nii = output_dir / out_name.replace('T1w', 'mask')
        aparc_aseg = self._aparc_aseg_path(subj_dir)
        fs_complete = self.has_complete_recon(subj_dir, method=self.method)
        
        # If skip_existing enabled and final outputs exist, skip entirely
        if self.config.skip_existing and not kwargs.get('force', False):
            if subj_dir.exists() and fs_complete and t1w_nii.exists() and mask_nii.exists():
                # Quick validation
                if (t1w_nii.stat().st_size > 1000 and 
                    mask_nii.stat().st_size > 1000):
                    
                    self.logger.info(f"Skipping ReconAll - outputs already exist for {fs_sub_id}")
                    
                    # Return properly structured output without doing any work
                    entities = {'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'T1w'}
                    new_img = ImageFile(img=t1w_nii, entities=entities)
                    
                    mask_entities = {'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'mask'}
                    new_mask = ImageFile(img=mask_nii, entities=mask_entities)
                    
                    if context:
                        context['current_image'] = new_img
                        context['brain_mask'] = new_mask
                        context["freesurfer_dir"] = subj_dir
                        return context
                    else:
                        return new_img
        
        # === END FAST PATH ===
        
        # Check force run
        if not self.longitudinal and kwargs.get('force', False) and subj_dir.exists():
             self.logger.info(f"Recon-all force run: Removing existing subject dir {subj_dir}")
             import shutil
             shutil.rmtree(subj_dir)
        elif not self.longitudinal and subj_dir.exists() and not aparc_aseg.exists():
             self.logger.warning(
                 f"FreeSurfer directory exists for {fs_sub_id} but {aparc_aseg.name} is missing. "
                 "Removing the subject directory and restarting recon-all."
             )
             import shutil
             shutil.rmtree(subj_dir)
             
        fs_dir.mkdir(parents=True, exist_ok=True)
        
        # Check integrity of key FS outputs, including aparc+aseg.mgz as a completion sentinel.
        fs_complete = self.has_complete_recon(subj_dir, method=self.method)
        
        if self.longitudinal:
             if not recon_input:
                 raise ValidationError("No T1w input image was provided for longitudinal recon-all.")
             n_threads = kwargs.get("nthreads") or self.config.get("n_cpus") or 8
             subj_dir, cross_dir, base_dir, timepoint_ids = self._run_longitudinal(
                 subject=str(sub),
                 session=ses,
                 current_input=recon_input,
                 subjects_dir=fs_dir,
                 n_threads=n_threads,
                 force=bool(kwargs.get("force", False)),
             )
             aparc_aseg = self._aparc_aseg_path(subj_dir)
             if context:
                 context["freesurfer_cross_sectional_dir"] = cross_dir
                 context["freesurfer_base_dir"] = base_dir
                 context["freesurfer_timepoint_ids"] = timepoint_ids
                 context["freesurfer_longitudinal_dir"] = subj_dir
        elif not fs_complete:
             if not recon_input:
                 raise ValidationError("FreeSurfer output missing and no input image provided to run recon-all.")
             if self._is_t2w_image(recon_input):
                 raise ValidationError(
                     "Recon-all input resolved to a T2w image. FreeSurfer recon-all requires T1w input."
                 )
                 
             n_threads = kwargs.get("nthreads") or self.config.get("n_cpus") or 8
             
             if self.method == "clinical":
                 self.logger.info(f"Running FreeSurfer recon-all-clinical for {fs_sub_id}...")
                 freesurfer.recon_all_clinical(
                    in_file=recon_input,
                    subject_id=fs_sub_id,
                    subjects_dir=fs_dir,
                    nthreads=n_threads
                 )
             else:
                 self.logger.info(f"Running FreeSurfer recon-all for {fs_sub_id}...")
                 freesurfer.recon_all(
                    in_file=recon_input,
                    subject_id=fs_sub_id,
                    subjects_dir=fs_dir,
                    openmp=n_threads,
                    extra_args=self.args
                 )
        else:
             self.logger.info(f"Using existing FreeSurfer output for {fs_sub_id}")

        if not aparc_aseg.exists():
             raise ValidationError(
                 f"FreeSurfer output for {fs_sub_id} is incomplete: missing {aparc_aseg}. "
                 "The subject directory should be removed and recon-all rerun."
             )

        # Post-Processing / Injection
        if context:
             context["freesurfer_dir"] = subj_dir
             
        if self.use_freesurfer:
             # Convert brain.mgz -> NIfTI
             fs_out_dir = output_dir
             
             out_name = build_bids_name({
                 'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'T1w'
             })
             
             t1w_nii = fs_out_dir / out_name
             mask_nii = fs_out_dir / out_name.replace('T1w', 'mask')
             
             # OPTIMIZATION: Skip conversion if outputs already exist and valid
             skip_conversion = False
             if self.config.skip_existing:
                 if t1w_nii.exists() and mask_nii.exists():
                     # Quick validation: check if files are non-zero size
                     if t1w_nii.stat().st_size > 1000 and mask_nii.stat().st_size > 1000:
                         self.logger.info(f"Skipping FS conversion - outputs already exist: {t1w_nii.name}")
                         skip_conversion = True
             
             if not skip_conversion:
                 # Convert brain.mgz
                 self.logger.info(f"Converting FS brain.mgz to {t1w_nii.name}")
                 
                 brain_mgz = subj_dir / "mri" / "brain.mgz"
                 if not brain_mgz.exists() and self.method == "clinical":
                     native_mgz = subj_dir / "mri" / "native.mgz"
                     if native_mgz.exists():
                         self.logger.info("FreeSurfer brain.mgz not found; using recon-all-clinical native.mgz.")
                         brain_mgz = native_mgz
                 
                 freesurfer.mri_convert(brain_mgz, t1w_nii)
                 
                 # Create mask
                 self.logger.info(f"Creating brain mask from FS output...")
                 freesurfer.mri_binarize(brain_mgz, mask_nii, min_val=1)
             
             # Define new image objects
             entities = {'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'T1w'}
             new_img = ImageFile(img=t1w_nii, entities=entities)
             
             mask_entities = {'sub': sub, 'ses': ses, 'desc': 'preproc', 'suffix': 'mask'}
             new_mask = ImageFile(img=mask_nii, entities=mask_entities)

             # Update Context if available
             if context:
                 context['current_image'] = new_img
                 context['brain_mask'] = new_mask
                 
                 self.logger.info("Updated pipeline context to use FreeSurfer-derived structural images.")
                 return context
             else:
                 # Standalone mode: return the new image directly
                 return new_img
                  
        # Fallback if not using FS as primary but just running it
        return context if context else input_image

def parse_freesurfer_stats(stats_file: Path) -> pd.DataFrame:
    """Parse FreeSurfer .stats file into a pandas DataFrame.
    
    Optimized version with faster parsing and better error handling.
    """
    if not stats_file.exists():
        return pd.DataFrame()
    
    try:
        # Read entire file at once (faster than line-by-line)
        with open(stats_file, 'r') as f:
            content = f.read()
            
        lines = content.splitlines()
        
        # Pre-allocate lists for better performance
        column_names = []
        data_lines = []
        
        # Single pass through lines
        for line in lines:
            if line.startswith('# ColName'):
                # Extract column name efficiently
                parts = line.split()
                if len(parts) > 1:
                    column_names.append(parts[-1])
            elif line and not line.startswith('#'):
                # Only split non-empty, non-comment lines
                data_lines.append(line.split())
        
        if not column_names or not data_lines:
            return pd.DataFrame()
        
        # Create DataFrame efficiently
        # Handle variable column counts
        max_cols = max(len(row) for row in data_lines)
        min_cols = min(len(column_names), max_cols)
        
        # Pad rows if needed
        padded_data = [row[:min_cols] if len(row) >= min_cols else row + [None]*(min_cols - len(row)) 
                       for row in data_lines]
        
        df = pd.DataFrame(padded_data, columns=column_names[:min_cols])
        
        # Vectorized numeric conversion (much faster than iterating)
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='ignore')
        
        return df
        
    except Exception as e:
        # Log error but don't crash
        import logging
        logging.getLogger(__name__).warning(f"Failed to parse {stats_file}: {e}")
        return pd.DataFrame()

class FreeSurferStatsStep(BaseProcessingStep):
    """
    Step to parse FreeSurfer stats and add them to the tracker.
    """
    def run(self, context: dict, output_dir: Path, **kwargs) -> dict:
        fs_dir = context.get("freesurfer_dir")
        if not fs_dir or not Path(fs_dir).exists():
             self.logger.warning("FreeSurfer directory missing. Skipping FS stats extraction.")
             return context
             
        fs_dir = Path(fs_dir)
        stats_dir = fs_dir / "stats"
        
        # Early exit if stats dir doesn't exist
        if not stats_dir.exists():
            self.logger.warning(f"FreeSurfer stats directory missing: {stats_dir}")
            return context
        
        subject = context.get("subject")
        session = context.get("session")
        study = context.get("study_name")
        
        # Check if we should skip (outputs already exist)
        output_dir.mkdir(parents=True, exist_ok=True)
        entities = {"sub": subject, "ses": session}
        expected_outputs = [
            roi_stats_path(output_dir, entities, label)
            for label in ("aseg", "lhAparc", "rhAparc")
        ]
        
        if self.config.skip_existing:
            if all(f.is_file() and f.stat().st_size > 0 and f.with_suffix(".json").is_file()
                   for f in expected_outputs):
                self.logger.info("Skipping FS stats - outputs already exist")
                # Populate context with existing files
                context.setdefault('roi_stats_files', {})
                context['roi_stats_files']['aseg'] = expected_outputs[0]
                context['roi_stats_files']['lh_aparc'] = expected_outputs[1]
                context['roi_stats_files']['rh_aparc'] = expected_outputs[2]
                return context
        
        # Initialize context dict once
        context.setdefault('roi_stats_files', {})
        
        # 1. Parse Aseg (Subcortical)
        aseg_stats = stats_dir / "aseg.stats"
        if aseg_stats.exists():
            df = parse_freesurfer_stats(aseg_stats)
            if not df.empty:
                # Vectorized processing for better performance
                # Filter valid rows first
                valid_mask = df.get("StructName").notna() & df.get("Volume_mm3").notna()
                if valid_mask.any():
                    df_valid = df[valid_mask]
                    
                    # Build stats list efficiently
                    stats_list = [
                        {
                            "roi_name": row["StructName"],
                            "model": "Structural",
                            "metric": "Volume",
                            "mean": row["Volume_mm3"],
                            "median": row["Volume_mm3"],
                            "std": 0
                        }
                        for _, row in df_valid.iterrows()
                    ]
                    
                    if stats_list:
                        out_tsv = expected_outputs[0]
                        write_roi_stats(pd.DataFrame(stats_list), out_tsv, "FreeSurfer aseg regional volumes.")
                        context['roi_stats_files']['aseg'] = out_tsv

        # 2. Parse Aparc (Cortical) - Process both hemispheres efficiently
        for hemi_idx, hemi in enumerate(['lh', 'rh'], start=1):
            aparc_stats = stats_dir / f"{hemi}.aparc.stats"
            if aparc_stats.exists():
                df = parse_freesurfer_stats(aparc_stats)
                if not df.empty:
                    # Vectorized processing
                    valid_mask = df.get("StructName").notna()
                    if not valid_mask.any():
                        continue
                        
                    df_valid = df[valid_mask]
                    
                    # Build stats list with list comprehension (faster)
                    stats_list = []
                    for _, row in df_valid.iterrows():
                        roi = row["StructName"]
                        
                        # Process multiple metrics efficiently
                        for metric_name, col_name in [
                            ("Volume", "Volume_mm3"),
                            ("Thickness", "ThickAvg"),
                            ("Area", "SurfArea")
                        ]:
                            metric_val = row.get(col_name)
                            if pd.notna(metric_val):
                                stats_list.append({
                                    "roi_name": f"{hemi}_{roi}",
                                    "model": "Structural",
                                    "metric": metric_name,
                                    "mean": metric_val,
                                    "median": metric_val,
                                    "std": 0
                                })
                    
                    if stats_list:
                        out_tsv = expected_outputs[hemi_idx]
                        write_roi_stats(
                            pd.DataFrame(stats_list), out_tsv,
                            f"FreeSurfer {hemi} cortical parcellation measurements.",
                        )
                        context['roi_stats_files'][f"{hemi}_aparc"] = out_tsv

        return context
