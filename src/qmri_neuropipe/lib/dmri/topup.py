"""
Topup field estimation module for dMRI data.

Encapsulates FSL topup functionality as a processing step.
"""

from __future__ import annotations

import logging
from hashlib import sha256
from pathlib import Path
from typing import Any

from ...core import BaseProcessingStep, ProcessingError
from ...interfaces import fsl
from .topup_inputs import prepare_topup_inputs, resolve_topup_input_mode


class TopupStep(BaseProcessingStep):
    """
    Step to run FSL Topup for field map estimation.

    This step processes groups of reversed phase encoding images found in the context.
    It updates the context with the location of topup results ('topup_base') for
    subsequent steps like Eddy.
    """

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance = None,
        topup_config: str | None = None,
    ):
        super().__init__(config, logger, provenance)
        self.topup_config = topup_config

    def validate_inputs(self, first_arg, **kwargs) -> None:
        """
        Validate inputs for Topup.

        Detailed validation happens in run() because we need to check the context
        for topup groups.
        """
        pass

    def validate_outputs(self, result) -> None:
        """
        Validate Topup outputs.
        """
        pass

    def run(self, first_arg, output_dir: Path, **kwargs) -> dict[str, Any]:
        """
        Run Topup on groups of reversed phase encoding images.

        Args:
            first_arg: Context dictionary containing 'topup_groups' and 'do_topup'.
            output_dir: Output directory for topup results.

        Returns:
            Updated context dictionary with 'topup_map' (path mapping).
        """
        context, _ = self.unpack_input(first_arg)
        if context is None:
            raise ProcessingError("TopupStep must run in pipeline context mode.")
        topup_groups = context.get("topup_groups", [])
        do_topup = context.get("do_topup", False)

        if not do_topup:
            self.logger.info("Topup logic skipped (do_topup=False or not configured).")
            return context

        # Retrieve topup config from distcorr section
        dmri_cfg = self.config.get('dmri', {}).get('preprocessing', {})
        distcorr_cfg = dmri_cfg.get('distcorr', {})
        topup_config = self.topup_config or distcorr_cfg.get('config')

        if topup_config:
            self.logger.info(f"Using Topup config file: {topup_config}")

        if not topup_groups:
            self.logger.info("No reversed phase encoding groups found for Topup.")
            return context

        if distcorr_cfg.get("method") == "synb0":
            topup_groups = [
                group for group in topup_groups
                if isinstance(group, dict) and group.get("synthetic_reference")
            ]
            if not topup_groups:
                raise ProcessingError("TOPUP requested Synb0, but no synthetic reference is available.")

        topup_dir = self.get_step_output_dir(output_dir)

        topup_map: dict[Path, str] = context.get("topup_map", {})

        self.logger.info(f"Running Topup on {len(topup_groups)} groups...")

        single_base = None
        for idx, group_item in enumerate(topup_groups):
            if isinstance(group_item, dict):
                 group = group_item.get('inputs', [])
                 targets = group_item.get('targets', [])
                 group_acqp = group_item.get('acqp')
                 group_index = group_item.get('index')
            else:
                 group = group_item
                 targets = []
                 group_acqp = None
                 group_index = None

            if not group:
                self.logger.warning(f"Topup group {idx} is empty, skipping.")
                continue

            try:
                # We use a base name for the topup output files
                base_name = f"topup_group{idx}"
                if context.get("native_fieldmap_plan"):
                    files = [path for item in group for path in (item.img, item.json, item.bval) if path]
                    files.extend(Path(path) for path in (group_acqp, group_index) if path)
                    fingerprint = [
                        (str(path), path.stat().st_mtime_ns, path.stat().st_size)
                        for path in files if path.exists()
                    ]
                    digest = sha256(repr((fingerprint, distcorr_cfg)).encode()).hexdigest()[:12]
                    base_name += f"_{digest}"
                base = topup_dir / base_name
                single_base = base

                acqp = Path(group_acqp) if group_acqp else None
                index = Path(group_index) if group_index else None
                should_skip = not kwargs.get("force", False) and fsl.topup_outputs_current(
                    group, base, config=topup_config, field_output=True, acqp=acqp, index=index,
                )
                if should_skip:
                    self.logger.info("Reusing TOPUP group %d: %s", idx, base)
                else:
                    selected = self._select_topup_inputs(
                        group_item, group, targets, context, distcorr_cfg,
                        topup_dir / f"{base_name}_inputs",
                    )
                    # Optional Coregistration to first b0
                    has_epi = any(item.entities.get("suffix") == "epi" for item in group)
                    if selected is not None:
                        if distcorr_cfg.get('coregister_inputs', False):
                            self.logger.info(
                                "Skipping Topup input coregistration: distcorr.topup_inputs "
                                "prepares the TOPUP inputs."
                            )
                        group = selected
                    elif distcorr_cfg.get('coregister_inputs', False) and not (group_acqp or group_index or has_epi):
                        self.logger.info(f"Coregistering Topup inputs using MCFLIRT...")
                        import shutil

                        import nibabel as nib
                        import numpy as np

                        from ...core.types import DWIFile
                        from ...core.utils import extract_image_path

                        # 0. Extract b0 volumes from input group
                        # The inputs might be full DWI series. We only want b=0 for Topup/MCFLIRT.
                        b0_group = []
                        for idx, img_obj in enumerate(group):
                            img_path = extract_image_path(img_obj)
                            bval_path = getattr(img_obj, 'bval', None)

                            # If no bval, assume it's already a b0 or just an image
                            if not bval_path or not Path(bval_path).exists():
                                b0_group.append(img_obj)
                                continue

                            try:
                                bvals = np.loadtxt(bval_path)
                                # Handle single value
                                if bvals.ndim == 0: bvals = np.array([bvals])

                                # Default b0 threshold
                                b0_indices = np.where(bvals < 50)[0]

                                if len(b0_indices) == 0:
                                    self.logger.warning(f"No b0 volumes found in {img_path.name}. Skipping.")
                                    continue

                                # If all volumes are b0, keep original
                                if len(b0_indices) == len(bvals):
                                    b0_group.append(img_obj)
                                    continue

                                # Extract specific frames individualy to ensure flat 1-to-1 mapping
                                self.logger.debug(f"  Extracting {len(b0_indices)} b0 volumes from {img_path.name}")
                                nii = nib.load(str(img_path))
                                data = nii.get_fdata()

                                orig_json = getattr(img_obj, 'json', None)

                                for _v_i, vol_idx in enumerate(b0_indices):
                                    # Extract single volume
                                    if data.ndim == 4:
                                        b0_vol = data[..., vol_idx]
                                    else:
                                        b0_vol = data

                                    # Save extracted b0
                                    b0_out = topup_dir / f"{base_name}_input{idx}_vol{vol_idx}.nii.gz"
                                    nib.save(nib.Nifti1Image(b0_vol, nii.affine, nii.header), str(b0_out))

                                    # Prepare metadata
                                    b0_json = None
                                    if orig_json and orig_json.exists():
                                        b0_json = b0_out.with_suffix('').with_suffix('.json')
                                        b0_json = b0_out.parent / (b0_out.name.split('.')[0] + '.json')
                                        shutil.copy(orig_json, b0_json)

                                    b0_bval = b0_out.parent / (b0_out.name.split('.')[0] + '.bval')
                                    b0_bvec = b0_out.parent / (b0_out.name.split('.')[0] + '.bvec')

                                    b0_bval.write_text("0\n")
                                    b0_bvec.write_text("0 0 0\n")

                                    b0_img = DWIFile(
                                        img=b0_out,
                                        bval=b0_bval,
                                        bvec=b0_bvec,
                                        json=b0_json,
                                        entities=getattr(img_obj, 'entities', {})
                                    )
                                    b0_group.append(b0_img)

                            except Exception as e:
                                self.logger.warning(f"Failed to extract b0s from {img_path}: {e}. Using full image.")
                                # If fallback, assume full image is what we want?
                                # But this might break the flat list assumption if full image is 4D.
                                # Let's assume fallback is rare or user checks logs.
                                b0_group.append(img_obj)

                        # Update group to use extracted b0s
                        group = b0_group

                        # 1. Merge all b0 inputs into 4D volume
                        merged_b0 = topup_dir / f"{base_name}_merged_b0.nii.gz"
                        self.logger.debug(f"  Merging b0s -> {merged_b0}")
                        fsl.merge(group, merged_b0, dimension='t')

                        # 2. Run MCFLIRT on the formatted 4D volume
                        # (Registers to volume 0 by default, which matches our 'ref_img = group[0]' logic)
                        mcf_b0 = topup_dir / f"{base_name}_merged_b0_mcf.nii.gz"
                        self.logger.debug(f"  Running MCFLIRT -> {mcf_b0}")
                        fsl.mcflirt(merged_b0, mcf_b0, ref_vol=0, extra_args="-stages 3 -dof 6")

                        # 3. Split the motion-corrected 4D volume back into 3D files
                        split_prefix = topup_dir / f"{base_name}_mcf_split_"
                        self.logger.debug(f"  Splitting corrected volume...")
                        split_files = fsl.split(mcf_b0, split_prefix, dimension='t')

                        if len(split_files) != len(group):
                            raise RuntimeError(f"MCFLIRT split produced {len(split_files)} files, expected {len(group)}")

                        # 4. Wrap split files as DWIFiles with original metadata
                        new_group = []
                        for i, (split_path, original_img) in enumerate(zip(split_files, group, strict=True)):
                            # Identify original JSON from the source image
                            mov_json = getattr(original_img, 'json', None)
                            if not mov_json and hasattr(original_img, 'path'):
                                candidate = Path(original_img.path).with_suffix('.json')
                                if candidate.exists(): mov_json = candidate
                            elif not mov_json:
                                orig_path = extract_image_path(original_img)
                                candidate = orig_path.with_suffix('').with_suffix('.json')
                                if candidate.exists(): mov_json = candidate

                            # Copy JSON to accompany the split file
                            if mov_json and mov_json.exists():
                                split_json = split_path.parent / (split_path.name.split('.')[0] + '.json')
                                shutil.copy(mov_json, split_json)
                            else:
                                split_json = None
                                self.logger.warning(f"Could not find JSON sidecar for input {i}. Topup might fail to detect PE direction.")

                            # Create dummy bval/bvec for the split 3D file
                            split_bval = split_path.parent / (split_path.name.split('.')[0] + '.bval')
                            split_bvec = split_path.parent / (split_path.name.split('.')[0] + '.bvec')
                            split_bval.write_text("0\n")
                            split_bvec.write_text("0 0 0\n")

                            # Copy entities
                            ents = getattr(original_img, 'entities', {})

                            # Wrap
                            new_img_obj = DWIFile(img=split_path, bval=split_bval, bvec=split_bvec, json=split_json, entities=ents)
                            new_group.append(new_img_obj)

                        # Use the new group for topup
                        group = new_group
                    elif distcorr_cfg.get('coregister_inputs', False):
                        self.logger.info(
                            "Skipping Topup input coregistration for merged acquisition rows or dedicated EPI fieldmaps."
                        )

                    nthreads = kwargs.get('nthreads', self.config.n_cpus)
                    fsl.topup(
                        group,
                        out_base=base,
                        field_output=True,
                        nthreads=nthreads,
                        config=topup_config,
                        acqp=acqp,
                        index=index,
                        force=True,
                    )

                # Map each input image in the group to this topup result
                if not targets:
                    for d in group:
                        topup_map[d.img] = str(base)

                # Map targets
                for t in targets:
                    if hasattr(t, 'img'):
                        topup_map[t.img] = str(base)
                    else:
                        topup_map[t] = str(base)

                self.logger.info(f"Topup successful for group {idx}.")

            except Exception as exc:
                self.logger.error(f"TOPUP failed for group {idx}: {exc}")
                raise ProcessingError(f"Topup failed for group {idx}: {exc}") from exc

        # Update context
        context["topup_map"] = topup_map

        if len(topup_groups) == 1 and single_base is not None:
            context["topup_base"] = str(single_base)

        return context

    def _select_topup_inputs(self, group_item, group, targets, context, distcorr_cfg, work_dir):
        """Return the TOPUP inputs chosen by ``distcorr.topup_inputs``.

        Returns None for the default ``all`` mode and for groups the option does
        not apply to (merged acquisition rows, Synb0 references, legacy list
        groups), so those run exactly as before.
        """
        mode = resolve_topup_input_mode(distcorr_cfg)
        if mode == "all":
            return None
        if (
            not isinstance(group_item, dict) or not targets
            or group_item.get("acqp") or group_item.get("index")
            or group_item.get("synthetic_reference")
        ):
            self.logger.info(
                "topup_inputs=%s does not apply to this TOPUP group; using all inputs.", mode
            )
            return None
        # DWIs merged into the target are corrected too, so they are not field sources.
        merged_sources = [
            item["img"] for item in context.get("merge_source_info") or []
            if isinstance(item, dict) and item.get("img")
        ]
        selected = prepare_topup_inputs(
            group, [*targets, *merged_sources], mode, work_dir,
            registration=distcorr_cfg.get("fmap_registration"), log=self.logger,
        )
        return None if selected == list(group) else selected
