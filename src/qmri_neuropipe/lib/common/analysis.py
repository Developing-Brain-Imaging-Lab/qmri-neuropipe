"""
Atlas registration and ROI statistics extraction (lib/common/analysis.py).

Shared across all quantitative MRI modalities (diffusion, relaxometry,
anatomical, etc.).  The two main classes — ``AtlasRegistrationStep`` and
``StatsExtractionStep`` — implement a modality-agnostic atlas-to-native
registration and per-ROI statistics pipeline that is reused by every workflow.
"""

from pathlib import Path
from typing import Any
import numpy as np
import nibabel as nib
import shutil
import pandas as pd

from ...core import BaseProcessingStep
from ...interfaces import ants # Assuming ANTs or FSL for registration
from ...io.bids import build_bids_name, get_entities_from_path
from ...core.utils import get_nifti_stem, publish_file
from ...io.derivative_tables import derivative_label, roi_stats_path, write_roi_stats
from .registration import _describe_registration, _registration_path


def _resolve_analysis_cfg(config, context: dict | object) -> dict:
    """Resolve analysis config for the active modality."""
    if isinstance(context, dict):
        inline_cfg = context.get("analysis_cfg")
        if isinstance(inline_cfg, dict):
            return inline_cfg

        modality = str(context.get("analysis_modality", "") or "").lower()
        if modality == "relaxometry":
            return config.get("relaxometry", {}).get("analysis", {}) or {}
        if modality == "anat":
            return config.get("anat", {}).get("segmentation", {}) or {}

    return (
        config.get("analysis")
        or config.get("dmri", {}).get("analysis", {})
        or {}
    )


def _resolve_normalization_cfg(config, context: dict | object) -> dict:
    """Resolve normalization config for the active modality."""
    if isinstance(context, dict):
        modality = str(context.get("analysis_modality", "") or "").lower()
        if modality == "relaxometry":
            return config.get("relaxometry", {}).get("normalization", {}) or {}
        if modality == "anat":
            return config.get("anat", {}).get("normalization", {}) or {}

    return (
        config.get("normalization")
        or config.get("dmri", {}).get("normalization", {})
        or {}
    )


def _is_reference_registration_target(value: Any) -> bool:
    token = "".join(ch for ch in str(value or "").lower() if ch.isalnum())
    return token in {
        "spgrref",
        "reference",
        "ref",
        "currentimage",
        "sourceimage",
    }

class AtlasRegistrationStep(BaseProcessingStep):
    """
    Register standard-space atlases into the subject's native imaging space.

    Supports any atlas configured under ``analysis.atlases`` (e.g. JHU,
    HarvardOxford, MNI, IIT).  One ANTs SyN registration is performed per
    unique template, and the resulting warp is applied to all atlases that
    share that template.

    Key configuration keys
    ----------------------
    ``analysis.registration_target``
        Selects which native-space image is used as the fixed (reference)
        image during registration.  Accepts a metric name (e.g. ``"FA"``,
        ``"T1"``), the token ``"reference"`` / ``"spgrRef"`` to use the
        workflow reference image directly, or a list of metric names tried
        in order.  Defaults to ``"FA"`` for diffusion and ``"reference"``
        for relaxometry.

    ``analysis.registration_template``
        Global template override — all atlases are registered through this
        single template, ignoring any per-atlas ``template`` keys.  Critical
        for relaxometry: FSL/JHU atlas templates are FA maps whose contrast
        differs strongly from a T1w SPGR reference, causing SyN to fail.
        Setting this to the normalization MNI T1w template ensures correct
        contrast matching while atlas label placement remains valid because
        all FSL atlases share the same MNI coordinate system.

    Canonical-axis reorientation
    ----------------------------
    Both the registered atlas label file and every metric map are reoriented
    to RAS+ canonical axis order using ``nib.as_closest_canonical()`` before
    shape comparison and voxel extraction.  This resolves orientation
    mismatches that arise when fitting tools emit outputs with transposed axes
    relative to the input NIfTI convention.

    4-D metric handling
    -------------------
    If a metric file is 4-D, volume 0 is extracted and used as the scalar
    map.  A log message is emitted so the choice is visible in the run log.
    """
    def __init__(self, config, logger, provenance, method='ants', nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.method = method 
        self.nthreads = nthreads
        if hasattr(self.config, 'n_cpus'):
             self.nthreads = self.config.n_cpus
        elif isinstance(self.config, dict):
             self.nthreads = self.config.get('n_cpus', nthreads)
        self.kwargs = kwargs

    def run(self, context: dict | object, output_dir: Path, mask=None, **kwargs) -> dict | object:
        dwi = context if not isinstance(context, dict) else context.get('current_image')
        atlas_out = output_dir / "atlases"
        atlas_out.mkdir(parents=True, exist_ok=True)
        
        # 1. Identify Target Image (Subject Space)
        # Best target for atlas registration is usually FA.
        # Check context for FA map.
        # 1. Identify Target Image (Subject Space)
        # Search all models for FA map (e.g. DTI, DKI)
        analysis_cfg = _resolve_analysis_cfg(self.config, context)

        target_img = None
        modeling_results = context.get('modeling_results', {})

        reg_target = analysis_cfg.get("registration_target") or analysis_cfg.get("registration_metric")
        if isinstance(reg_target, (list, tuple)):
            target_metrics = [str(t).upper() for t in reg_target if t]
        elif reg_target:
            target_metrics = [str(reg_target).upper()]
        else:
            target_metrics = ["FA"]

        if any(_is_reference_registration_target(metric) for metric in target_metrics):
            if hasattr(dwi, "img"):
                target_img = dwi.img
            else:
                target_img = dwi
            self.logger.info("Using workflow reference image as registration target.")
        
        for model_name, metrics in modeling_results.items():
             if target_img:
                 break
             for t in target_metrics:
                 # Check exact match
                 if t in metrics:
                     target_img = metrics[t]
                     break
                 # Check case-insensitive
                 for k, v in metrics.items():
                     if k.upper() == t:
                         target_img = v
                         break
                 if target_img:
                     break
             if target_img:
                 break
        
        if not target_img:
            # Fallback to b0 logic...
            self.logger.warning(
                f"No {', '.join(target_metrics)} map found for registration target. Trying DWI/B0 (First Volume)..."
            )
            
            # Ensure we use a 3D volume.
            # If dwi.img is 4D, we must extract B0.
            # However, the registration interface expects a file path.
            # We can try to assume the interface handles splitting or we create a temp B0.
            # For now, let's try to find an explicit B0 if available in context?
            # Or just use the dwi path and hope the user provided a 3D image?
            # Creating a temp file requires more logic. 
            # Let's trust the improved lookup first.
            target_img = dwi.img
            
            # Check dimensions if possible
            try:
                hdr = nib.load(target_img).header
                if hdr.get_data_shape()[3] > 1:
                     # It's 4D. 
                     pass # We can't fix it easily without writing a new file.
                     # But we can warn.
                     self.logger.warning(f"Target image {target_img.name} is 4D. Registration may fail if fixed/moving dimensions mismatch.")
            except Exception as exc:
                self.logger.debug(f"Could not inspect target header {target_img}: {exc}")
            # Ideally we compute FA quickly or use b0? b0 has different contrast from T1 template.
        
        # Ensure fixed image is 3D for registration
        try:
            fixed_path = Path(target_img.img) if hasattr(target_img, 'img') else Path(target_img)
            fixed_img = nib.load(str(fixed_path))
            if len(fixed_img.shape) == 4:
                reg_tmp = atlas_out / "reg_tmp"
                reg_tmp.mkdir(parents=True, exist_ok=True)

                b0_mean = None
                bvals_path = getattr(dwi, 'bval', None)
                if bvals_path and Path(bvals_path).exists():
                    try:
                        bvals = np.loadtxt(bvals_path)
                        if bvals.ndim > 1:
                            bvals = bvals.ravel()
                        b0_idx = np.where(bvals <= 50)[0]
                        if b0_idx.size > 0:
                            data = fixed_img.get_fdata()
                            b0_mean = np.mean(data[..., b0_idx], axis=3)
                    except Exception as e:
                        self.logger.warning(f"Failed to compute b0 mean for registration: {e}")

                if b0_mean is None:
                    data = fixed_img.get_fdata()
                    b0_mean = data[..., 0]

                fixed_3d = nib.Nifti1Image(b0_mean, fixed_img.affine, fixed_img.header)
                fixed_path = reg_tmp / "fixed_3d.nii.gz"
                nib.save(fixed_3d, fixed_path)
                target_img = fixed_path
        except Exception as e:
            self.logger.warning(f"Failed to coerce fixed image to 3D for registration: {e}")

        # 2. Identify Templates & Atlases
        # These paths should be provided in config or found in standard locations.
        # We assume standard FSL/MNI paths if not provided.
        
        # TODO: Parameterize this via config or environment
        # For now, we will look for FSLDIR.
        # Ideally, user config 'normalization.template' provides the template.
        
        norm_cfg = _resolve_normalization_cfg(self.config, context)
        template_img = norm_cfg.get("template")
        # Global template is optional if atlases define their own.
        if not template_img:
             self.logger.debug("No global template specified. Atlases must define their own 'template'.")
             
        # Where are the atlas labels?
        # Usually in same dir as template or specified.
        # Implementation Detail: We need a mapping of "Atlas Name" -> "Label File".
        # Let's assume a simplified config structure or standard FSL atlases.
        
        atlases_to_reg = analysis_cfg.get("atlases", {})
        # Example config:
        # analysis:
        #   atlases:
        #      JHU: /path/to/JHU-ICBM-labels.nii.gz
        
        if not atlases_to_reg:
             self.logger.warning(
                 "No atlases configured for registration — atlas ROI statistics will not be produced. "
                 "Add an 'atlases' block under your analysis config (e.g. analysis.atlases.JHU.labels: /path/to/labels.nii.gz)."
             )
             return context
             
        # 2. Parse Atlases and Group by Template
        # Structure: template_groups[template_path] = list of (atlas_name, label_path)
        template_groups = {}

        # A registration_template override forces all atlases through the same template,
        # ignoring per-atlas 'template' keys. Critical for relaxometry: atlas templates
        # are FA-based (JHU-ICBM-FA, FSL_HCP1065_FA) which have completely different
        # contrast from a T1w SPGR reference — SyN fails. Setting registration_template
        # to the normalization MNI T1w template ensures good contrast matching while
        # still correctly placing the labels (all FSL atlases share the MNI coordinate
        # system regardless of the contrast image used).
        override_template = analysis_cfg.get("registration_template") or analysis_cfg.get("atlas_template")
        default_template = override_template or norm_cfg.get("template")

        if override_template:
            self.logger.info(
                f"Using registration template override for all atlases: {Path(override_template).name}"
            )

        for name, cfg in atlases_to_reg.items():
             label_p = None
             tpl_p = default_template

             if isinstance(cfg, (str, Path)):
                 label_p = cfg
             elif isinstance(cfg, dict):
                 label_p = cfg.get('labels') or cfg.get('file') # support 'labels' or 'file'
                 # Only use atlas-specific template when no global override is active
                 if not override_template and 'template' in cfg:
                      tpl_p = cfg['template']

             if not label_p:
                 self.logger.warning(f"Atlas {name} missing label path. Skipping.")
                 continue

             if not tpl_p:
                  self.logger.warning(f"Atlas {name} has no template defined and no global default. Skipping.")
                  continue

             tpl_p = str(tpl_p) # Ensure string key
             if tpl_p not in template_groups:
                 template_groups[tpl_p] = []
             template_groups[tpl_p].append((name, cfg))
             
        # 3. Registration (Template -> Subject)
        
        # We need to handle warps.
        # User requested: atlases/{AtlasName}/transforms/
        # Since we group by template, we register once per template.
        # We can store the warp in a temporary/shared location and then copy/link to each atlas folder.
        
        registered_atlases = {}
        
        # Iterate unique templates
        for tpl_str, atlases in template_groups.items():
             tpl_path = Path(tpl_str)
             if not tpl_path.exists():
                 self.logger.warning(f"Template not found: {tpl_path}. Skipping associated atlases: {[a[0] for a in atlases]}")
                 continue
                 
             self.logger.info(f"Processing Template group: {tpl_path.name} ({len(atlases)} atlases)")
             
             # Run Registration (Template -> Subject) ONCE
             
             # We need a stable place to run registration.
             # Use a generic 'transforms' cache folder for the raw registration output.
             cache_dir = atlas_out / "transforms_work"
             cache_dir.mkdir(exist_ok=True)
             
             t_name = derivative_label(get_nifti_stem(tpl_path))
             fixed_path = Path(getattr(target_img, "img", target_img))
             fixed_entities = get_entities_from_path(fixed_path)
             target_space = fixed_entities.get("space") or fixed_entities.get("suffix") or "orig"
             
             ents = dwi.entities.copy()
             ents['suffix'] = 'xfm'
             ents['from'] = t_name
             ents['to'] = target_space
             ents['mode'] = 'image'
             if 'desc' in ents: del ents['desc']
             
             prefix_ents = ents.copy()
             prefix_ents['desc'] = t_name 
             
             warp_prefix_name = build_bids_name(prefix_ents).replace('.nii.gz', '') + "_"
             warp_cache_prefix = cache_dir / warp_prefix_name
             
             try:
                 fixed_path_dbg = Path(target_img.img) if hasattr(target_img, 'img') else Path(target_img)
                 moving_path_dbg = Path(tpl_path)
                 fixed_shape_dbg = nib.load(str(fixed_path_dbg)).shape
                 moving_shape_dbg = nib.load(str(moving_path_dbg)).shape
                 _tgt_label = (
                     "SPGR reference"
                     if any(_is_reference_registration_target(m) for m in target_metrics)
                     else (target_metrics[0] if target_metrics else "native space")
                 )
                 self.logger.info(
                     f"Registering {tpl_path.name} to Subject {_tgt_label} "
                     f"(fixed={fixed_shape_dbg}, moving={moving_shape_dbg})..."
                 )
             except Exception as e:
                 self.logger.info(f"Registering {tpl_path.name} to subject native space...")
                 self.logger.warning(f"Failed to read image shapes for registration debug: {e}")
             
             _, tx_forward = ants.registration(
                fixed_file=target_img,
                moving_file=tpl_path,
                out_prefix=warp_cache_prefix, 
                transform_type='SyN',
                nthreads=self.nthreads
             )
             
             # Fix 'Ensure Dir' artifact (empty folder named as prefix)
             # ants.registration wrapper calls ensure_dir(out_prefix).
             artifact_dir = Path(str(warp_cache_prefix))
             if artifact_dir.exists() and artifact_dir.is_dir():
                 try:
                     artifact_dir.rmdir()
                 except Exception as exc:
                     self.logger.debug(f"Could not remove empty folder {artifact_dir}: {exc}")
             
             # Apply to all atlases in this group
             for name, atlas_cfg in atlases:
                  # Resolve label path from config
                  label_path = None
                  if isinstance(atlas_cfg, (str, Path)):
                       label_path = atlas_cfg
                  elif isinstance(atlas_cfg, dict):
                       label_path = atlas_cfg.get('labels') or atlas_cfg.get('file')

                  if not label_path:
                      self.logger.warning("Atlas %s has no label file configured.", name)
                      continue
                  label_path = Path(label_path)
                  if not label_path.exists():
                      self.logger.warning(f"Atlas {name} label file not found: {label_path}")
                      continue
                      
                  # Interpolator: Default to genericLabel for discrete and linear for probabilistic
                  # But allow user override in config
                  interp = None
                  if isinstance(atlas_cfg, dict):
                       is_prob = atlas_cfg.get('is_probabilistic', False)
                       interp = atlas_cfg.get('interpolation')
                  else:
                       is_prob = False
                  
                  if not interp:
                       interp = 'linear' if is_prob else 'genericLabel'

                  # Create Atlas Directory: atlases/{Name}
                  atlas_subdir = atlas_out / name
                  atlas_subdir.mkdir(parents=True, exist_ok=True)
                  
                  # Create Transforms Directory: atlases/{Name}/transforms
                  atlas_tx_dir = atlas_subdir / "transforms"
                  atlas_tx_dir.mkdir(exist_ok=True)
                  
                  # Copy Warps to Atlas Transforms Dir
                  final_tx_forward = []
                  for index, tx in enumerate(tx_forward, start=1):
                      tx_p = Path(tx)
                      extension = ".nii.gz" if tx_p.name.endswith(".nii.gz") else tx_p.suffix
                      dest = _registration_path(
                          atlas_tx_dir, dwi.entities, t_name, target_space,
                          f"atlasANTs{index:02d}", extension,
                      )
                      publish_file(tx_p, dest)
                      _describe_registration(dest, t_name, target_space, fixed_path, "ANTs", tpl_path)
                      final_tx_forward.append(str(dest))
                  
                  self.logger.info(f"Warping {name} atlas to subject space (Probabilistic={is_prob}, Interp={interp})...")
                  
                  # BIDS Naming: sub-XX_ses-XX_desc-<atlas-name>_dseg.nii.gz
                  # For probabilistic, maybe suffix should be 'probseg'? usage of dseg implies discrete.
                  # But keeping dseg/probseg consistent helps downstream.
                  lbl_ents = dwi.entities.copy()
                  lbl_ents['desc'] = derivative_label(name)
                  lbl_ents['suffix'] = 'probseg' if is_prob else 'dseg'
                  
                  out_label_name = build_bids_name(lbl_ents)
                  if not out_label_name.endswith('.nii.gz'): out_label_name += '.nii.gz'
                  
                  out_label = atlas_subdir / out_label_name
                  
                  # Prepare extra args for ANTs
                  apply_kwargs = {}
                  if is_prob:
                       apply_kwargs['imagetype'] = 3 # TimeSeries/Vector for 4D atlas
                  
                  ants.apply_transforms(
                     fixed_file=target_img,
                     moving_file=label_path,
                     transforms=final_tx_forward,
                     out_file=out_label,
                     interpolator=interp,
                     nthreads=self.nthreads,
                     **apply_kwargs
                  )
                  
                  registered_atlases[name] = out_label
             
             # Clean up cache
             if cache_dir.exists():
                 shutil.rmtree(cache_dir, ignore_errors=True)
                  
        # Populate context with ALL registered atlases
        context.setdefault('segmentations', {})['Atlases'] = registered_atlases
        
        return context


class StatsExtractionStep(BaseProcessingStep):
    """
    Extract per-ROI statistics for all fitted metric maps and segmentations.

    Iterates over:
    - Modeling results (DTI, NODDI, DESPOT1, mcDESPOT, …) -> metric maps
      (FA, MD, T1, VFm, …)
    - Segmentations: registered atlas label maps and binary/probabilistic
      tract masks (TractSeg bundles, PyAFQ bundles, etc.)

    Output layout
    -------------
    All files are written into a ``statistics/`` sub-directory of the
    provided output directory:

    ``desc-{atlas}_stats.tsv``
        One table and JSON sidecar per atlas source.

    ``desc-roiStats_stats.tsv``
        Combined table that concatenates per-atlas statistics.

    TSV columns: ``roi_name``, ``model``, ``metric``, ``mean``,
    ``median``, ``std``.

    Probabilistic atlases use weighted statistics; deterministic (label-map)
    atlases use unweighted statistics over all voxels belonging to each label.
    """
    def __init__(self, config, logger, provenance, nthreads=1, **kwargs):
        super().__init__(config, logger, provenance)
        self.nthreads = nthreads
        if hasattr(self.config, 'n_cpus'):
             self.nthreads = self.config.n_cpus
        elif isinstance(self.config, dict):
             self.nthreads = self.config.get('n_cpus', nthreads)
        self.kwargs = kwargs
        
    def _load_lut(self, lut_path: Path):
        """
        Load a label lookup table (LUT).
        Expects column with indices and column with names.
        Supported formats: FSL XML (.xml), FreeSurfer (txt), CSV, TSV.
        """
        import xml.etree.ElementTree as ET
        lut = {}
        try:
            # FSL XML Format
            if lut_path.suffix.lower() == '.xml':
                 try:
                     tree = ET.parse(lut_path)
                     root = tree.getroot()
                     # FSL XML structure: <label index="0" x=".." y=".." z="..">LabelName</label>
                     for label in root.iter('label'):
                          if 'index' in label.attrib:
                               idx = int(label.attrib['index'])
                               name = label.text.strip()
                               lut[idx] = name
                     return lut
                 except Exception as ex:
                      self.logger.warning(f"Failed to parse XML LUT {lut_path}: {ex}")
                      return {}
            # Fallback for FS LUT (whitespace separated, # comments)
            if lut_path.suffix == '.txt' or 'FreeSurfer' in lut_path.name:
                 # Custom parser for FS LUT: id name r g b a
                 with open(lut_path, 'r') as f:
                     for line in f:
                         line = line.strip()
                         if not line or line.startswith('#'): continue
                         parts = line.split()
                         if len(parts) >= 2:
                             try:
                                 idx = int(parts[0])
                                 name = parts[1]
                                 lut[idx] = name
                             except: pass
                 return lut
            
            # Use pandas for CSV/TSV
            df = pd.read_csv(lut_path, sep=None, engine='python')
            # Look for suitable columns
            idx_col = None
            name_col = None
            
            for c in df.columns:
                cl = str(c).lower()
                if any(x in cl for x in ['index', 'id', 'label_id', 'roi_id']):
                    idx_col = c
                if any(x in cl for x in ['name', 'label', 'roi_name', 'structure']):
                    name_col = c
                    
            if idx_col and name_col:
                for _, row in df.iterrows():
                     lut[int(row[idx_col])] = str(row[name_col])
            else:
                self.logger.warning(f"Could not identify ID/Name columns in LUT {lut_path}. Columns: {df.columns}")
        except Exception as e:
            self.logger.warning(f"Failed to load LUT {lut_path}: {e}")
            
        return lut
    
    def _matching_metrics(self, loaded_maps, reference, shape, label):
        """Select scalar maps on the ROI's canonical voxel grid."""
        matching = []
        for item in loaded_maps.values():
            if item["data"].shape == shape and np.allclose(
                item["img"].affine, reference.affine, rtol=0, atol=1e-4
            ):
                matching.append(item)
            else:
                self.logger.warning("ROI %s and metric %s/%s have different voxel grids.",
                                    label, item["model"], item["metric"])
        return matching

    def run(self, context: dict | object, output_dir: Path, mask=None, **kwargs):
        """
        Run statistics extraction.
        """
        import numpy as np
        import nibabel as nib
        
        output_dir = Path(output_dir)
        dwi = context.get('current_image')
        entities = {"sub": context.get("subject"), "ses": context.get("session")}
        entities.update(getattr(dwi, "entities", {}) or {})
        source_labels = {}

        # Lowercase directory logic: 'statistics'
        output_dir = output_dir / "statistics"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load LUTs
        analysis_cfg = _resolve_analysis_cfg(self.config, context)
        if not analysis_cfg:
             analysis_cfg = self.config.get("dmri", {}).get("modeling", {}).get("analysis", {})
             
        lut_map = {}
        atlases_cfg = analysis_cfg.get("atlases", {})
        
        # Determine global threshold for probabilistic atlases
        prob_thresh_global = analysis_cfg.get('atlas_threshold')
        if prob_thresh_global is None:
             prob_thresh_global = 0.01 # Default fallback
             
        for name, cfg in atlases_cfg.items():
             if isinstance(cfg, dict) and cfg.get('lut'):
                 lut_map[name] = self._load_lut(Path(cfg['lut']))
                 
        # 1. Gather Metrics
        # structure: context['modeling_results'][ModelName][MetricName] = Path
        all_models = context.get('modeling_results', {})
        if not all_models:
             self.logger.warning("No modeling results found. Skipping statistics extraction.")
             return context

        # Load all metrics once into memory (map name -> data).
        # Reorient every map to RAS+ canonical so that shape comparisons against
        # the registered atlas (also canonicalized below) are orientation-agnostic.
        # Fitting tools may write outputs with transposed axes relative to the
        # input NIfTI convention, producing e.g. (80,128,128) when the atlas and
        # reference image are (128,128,80) — canonicalization resolves this mismatch.
        loaded_maps = {}
        for model_name, metrics in all_models.items():
            for metric_name, metric_path in metrics.items():
                if not Path(metric_path).exists(): continue
                try:
                    img = nib.as_closest_canonical(nib.load(str(metric_path)))
                    data = img.get_fdata()
                    if data.ndim == 4:
                        if data.shape[3] == 1:
                            data = data[..., 0]
                        else:
                            self.logger.info(
                                f"Metric '{model_name}/{metric_name}' ({Path(metric_path).name}) "
                                f"has 4D shape {data.shape} — using volume 0 as the scalar map."
                            )
                            data = data[..., 0]
                    loaded_maps[f"{model_name}_{metric_name}"] = {
                        'model': model_name,
                        'metric': metric_name,
                        'img': img,
                        'data': data
                    }
                except Exception as e:
                    self.logger.warning(f"Failed to load metric {metric_path}: {e}")

        # 2. Iterate Segmentations
        segmentations = context.get('segmentations', {})
        # Flatten: {'Atlases': {'JHU': path}, 'TractSeg': {'Bundle': path}}
        
        for seg_type, seg_dict in segmentations.items():
             
             # Use one table per atlas or segmentation source.
             
             if seg_type == 'Atlases':
                 # Treat each Atlas separately
                 for atlas_name, atlas_path in seg_dict.items():
                      if not Path(atlas_path).exists(): continue
                      
                      self.logger.info(f"Extracting stats for Atlas: {atlas_name}")
                      
                      lut = lut_map.get(atlas_name, {})
                      
                      # Retrieve config for this atlas
                      atlas_cfg = atlases_cfg.get(atlas_name, {})
                      is_prob = False
                      prob_thresh = prob_thresh_global
                      
                      include_zero_label = analysis_cfg.get('include_zero_label', False)
                      background_label = analysis_cfg.get('background_label', 0)
                      if isinstance(atlas_cfg, dict):
                           is_prob = atlas_cfg.get('is_probabilistic', False)
                           include_zero_label = atlas_cfg.get('include_zero_label', include_zero_label)
                           background_label = atlas_cfg.get('background_label', background_label)
                           if 'threshold' in atlas_cfg:
                                prob_thresh = atlas_cfg['threshold']
                           elif 'atlas_threshold' in atlas_cfg:
                                prob_thresh = atlas_cfg['atlas_threshold']

                      try:
                          # Canonicalize to RAS+ so the shape matches the
                          # metric maps which are also canonicalized on load.
                          seg_img = nib.as_closest_canonical(nib.load(str(atlas_path)))
                          if is_prob:
                               seg_data = seg_img.get_fdata()
                          else:
                               seg_data = seg_img.get_fdata().astype(int)
                      except Exception as e:
                          self.logger.error(f"Failed to load atlas {atlas_name}: {e}")
                          continue
                      if not is_prob and seg_data.ndim == 4 and seg_data.shape[3] == 1:
                          seg_data = seg_data[..., 0]
                      if seg_data.ndim != 3 and not (is_prob and seg_data.ndim == 4):
                          self.logger.warning("Atlas %s has unsupported shape %s.", atlas_name, seg_data.shape)
                          continue

                      seg_stats = []

                      # Diagnostic: log shapes so mismatches are immediately visible
                      metric_shapes = {k: v['data'].shape for k, v in loaded_maps.items()}
                      self.logger.debug(
                          f"Atlas '{atlas_name}': shape={seg_data.shape}, "
                          f"metric map shapes={metric_shapes}"
                      )
                      if metric_shapes:
                          shape_mismatches = [
                              f"{k}={s}" for k, s in metric_shapes.items()
                              if s[:3] != seg_data.shape[:3]
                          ]
                          if shape_mismatches:
                              self.logger.warning(
                                  f"Atlas '{atlas_name}' shape {seg_data.shape[:3]} does not match "
                                  f"metric map(s): {', '.join(shape_mismatches)}. "
                                  "Re-run atlas registration so the atlas is warped to the same "
                                  "native-space grid as the metric maps."
                              )

                      matching = self._matching_metrics(loaded_maps, seg_img, seg_data.shape[:3], atlas_name)
                      if is_prob:
                           
                           n_vols = seg_data.shape[3] if seg_data.ndim == 4 else 1
                           
                           for vol_idx in range(n_vols):
                                if seg_data.ndim == 4:
                                     weights = seg_data[..., vol_idx]
                                else:
                                     weights = seg_data
                                
                                roi_name = lut.get(vol_idx, f"ROI_{vol_idx}")
                                
                                # Optimization: Skip empty ROIs
                                if weights.max() <= 0: continue
                                
                                mask_bool = np.isfinite(weights) & (weights > prob_thresh)
                                if not np.any(mask_bool): continue # Moved this line up
                                
                                for m_info in matching:
                                     m_data = m_info['data']
                                     
                                     # Select voxels
                                     w_vals = weights[mask_bool]
                                     d_vals = m_data[mask_bool]
                                     
                                     # Filter NaNs
                                     valid = np.isfinite(d_vals) & (d_vals != 0)
                                     w_vals = w_vals[valid]
                                     d_vals = d_vals[valid]
                                     
                                     if d_vals.size == 0: continue
                                     
                                     # Weighted Stats
                                     w_sum = np.sum(w_vals)
                                     if w_sum <= 0: continue
                                     
                                     w_mean = np.sum(d_vals * w_vals) / w_sum
                                     w_var = np.sum(w_vals * (d_vals - w_mean)**2) / w_sum
                                     w_std = np.sqrt(w_var)
                                     
                                     # Weighted Median
                                     try:
                                         order = np.argsort(d_vals)
                                         d_sorted = d_vals[order]
                                         w_sorted = w_vals[order]
                                         cum_w = np.cumsum(w_sorted)
                                         cutoff = 0.5 * w_sum
                                         w_median = d_sorted[cum_w >= cutoff][0]
                                     except:
                                         w_median = 0
                                     
                                     stat = {
                                        "roi_id": vol_idx,
                                        "roi_name": roi_name,
                                        "model": m_info['model'],
                                        "metric": m_info['metric'],
                                        "mean": w_mean,
                                        "median": w_median,
                                        "std": w_std,
                                        "count": d_vals.size, # Number of voxels > threshold
                                        "vol_sum": w_sum # Total weight (volume-ish)
                                     }
                                     seg_stats.append(stat)

                      else:
                           # DETERMINISTIC / LABEL MAP
                           rois = np.unique(seg_data)
                           if include_zero_label and background_label == 0:
                                self.logger.warning(
                                    f"Atlas {atlas_name} include_zero_label=True with background_label=0. "
                                    "Label 0 will be included as an ROI."
                                )
                                background_label = None
                           if background_label is not None:
                                rois = rois[rois != background_label]
                           if not include_zero_label:
                                rois = rois[rois != 0]
                           
                           for roi_idx in rois:
                                roi_mask = (seg_data == roi_idx)
                                roi_name = lut.get(int(roi_idx), f"Label_{roi_idx}")
                                for m_info in matching:
                                     m_data = m_info['data']
                                     vals = m_data[roi_mask]
                                     vals = vals[np.isfinite(vals)]
                                     vals = vals[vals != 0] # Ignore background/zeros
                                     if vals.size == 0: continue
                                     
                                     stat = {
                                         "roi_id": roi_idx,
                                         "roi_name": roi_name,
                                         "model": m_info['model'],
                                         "metric": m_info['metric'],
                                         "mean": np.mean(vals),
                                         "median": np.median(vals),
                                         "std": np.std(vals),
                                         "count": vals.size
                                     }
                                     seg_stats.append(stat)
                      
                      if seg_stats:
                          out_path = roi_stats_path(output_dir, entities, atlas_name)
                          weighting = "Probability-weighted" if is_prob else "Unweighted"
                          write_roi_stats(
                              pd.DataFrame(seg_stats), out_path,
                              f"{weighting} ROI statistics for atlas {atlas_name}.",
                          )
                          source_labels[out_path] = atlas_name
                          context.setdefault('segmentation_stats', []).append(out_path)
                          context.setdefault('roi_stats_files', {})[atlas_name] = out_path
                          self.logger.info(f"Saved ROI stats for atlas '{atlas_name}': {out_path}")
                      else:
                          self.logger.warning(
                              f"No ROI statistics were produced for atlas '{atlas_name}'. "
                              "Possible causes: (1) shape mismatch between atlas and metric maps — "
                              "check that the atlas was registered to the correct target image; "
                              "(2) all voxel values within ROIs are zero or non-finite; "
                              "(3) the registered atlas label file is empty (registration may have failed)."
                          )

             else:
                 # Binary/Probabilistic Masks (TractSeg, etc.)
                 # Treat 'seg_type' as the source name (e.g. 'TractSeg')
                 self.logger.info(f"Extracting stats for: {seg_type}")

                 # Check if specific morphology/cleaning is requested for this type
                 seg_cfg = analysis_cfg.get(seg_type, {})
                 morph_op = seg_cfg.get('morphology', None) # e.g. 'erode', 'dilate'
                 morph_iters = seg_cfg.get('morphology_iterations', 1)
                 prob_thresh = seg_cfg.get('threshold', 0.1) # Lower threshold for probabilities

                 from scipy.ndimage import binary_erosion, binary_dilation

                 seg_stats = []
                 for roi_name, roi_path in seg_dict.items():
                      if not Path(roi_path).exists(): continue

                      try:
                          mask_img = nib.as_closest_canonical(nib.load(str(roi_path)))
                          mask_data_raw = mask_img.get_fdata()
                          if mask_data_raw.ndim == 4 and mask_data_raw.shape[3] == 1:
                              mask_data_raw = mask_data_raw[..., 0]
                          if mask_data_raw.ndim != 3:
                              self.logger.warning("ROI %s requires a 3D mask, got %s.", roi_name, mask_data_raw.shape)
                              continue

                          is_prob = False
                          # If it's a probability map or TOM, use weights.
                          # Typically max is 1.0, but let's check if it's not strictly binary
                          if mask_data_raw.max() <= 1.0 and not np.array_equal(mask_data_raw, mask_data_raw.astype(bool)):
                              is_prob = True
                              weights = mask_data_raw
                              mask_data = weights > prob_thresh
                          else:
                              # Binary Mask
                              mask_data = mask_data_raw > 0.5

                          if morph_op == 'erode':
                              mask_data = binary_erosion(mask_data, iterations=morph_iters)
                          elif morph_op == 'dilate':
                              mask_data = binary_dilation(mask_data, iterations=morph_iters)
                          if not is_prob:
                              weights = mask_data.astype(float)

                      except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
                          self.logger.warning("Failed to load ROI %s: %s", roi_path, exc)
                          continue

                      if np.sum(mask_data) == 0: continue

                      for m_info in self._matching_metrics(loaded_maps, mask_img, mask_data.shape, roi_name):
                           m_data = m_info['data']

                           w_vals = weights[mask_data]
                           d_vals = m_data[mask_data]

                           # Filter NaNs
                           valid = np.isfinite(d_vals) & (d_vals != 0)
                           w_vals = w_vals[valid]
                           d_vals = d_vals[valid]

                           if d_vals.size == 0 or np.sum(w_vals) <= 0: continue

                           w_sum = np.sum(w_vals)
                           w_mean = np.sum(d_vals * w_vals) / w_sum
                           w_var = np.sum(w_vals * (d_vals - w_mean)**2) / w_sum
                           w_std = np.sqrt(w_var)

                           try:
                               order = np.argsort(d_vals)
                               d_sorted = d_vals[order]
                               w_sorted = w_vals[order]
                               cum_w = np.cumsum(w_sorted)
                               cutoff = 0.5 * w_sum
                               w_median = d_sorted[cum_w >= cutoff][0]
                           except:
                               w_median = np.median(d_vals)

                           stat = {
                                "roi_id": roi_name,
                                "roi_name": roi_name,
                                "model": m_info['model'],
                                "metric": m_info['metric'],
                                "mean": w_mean,
                                "median": w_median,
                                "std": w_std,
                                "count": d_vals.size
                            }
                           seg_stats.append(stat)

                 if seg_stats:
                      out_path = roi_stats_path(output_dir, entities, seg_type)
                      write_roi_stats(pd.DataFrame(seg_stats), out_path, f"Probability-weighted ROI statistics for {seg_type}.")
                      source_labels[out_path] = seg_type
                      context.setdefault('segmentation_stats', []).append(out_path)
                      context.setdefault('roi_stats_files', {})[seg_type] = out_path

        combined_path = roi_stats_path(output_dir, entities, "roiStats")
        frames = []
        for path in dict.fromkeys(map(Path, context.get("segmentation_stats", []))):
            if path == combined_path:
                continue
            try:
                frame = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",")
                if "source" not in frame:
                    source = source_labels.get(path) or get_entities_from_path(path).get("desc") or path.stem
                    frame.insert(0, "source", source)
                frames.append(frame)
            except Exception as exc:
                self.logger.warning(f"Could not read stats file for aggregation: {path}: {exc}")
        if frames:
            write_roi_stats(
                pd.concat(frames, ignore_index=True), combined_path,
                "Combined region-of-interest statistics across atlases and segmentations.",
            )
            context["roi_stats_combined_tsv"] = combined_path
            self.logger.info(f"Saved combined ROI statistics: {combined_path}")

        return context
