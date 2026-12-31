"""
Synb0 Distortion Correction module (Deep Learning).

Uses dipy.nn.tf.synb0 to estimate an undistorted (or reverse PE) b0 signal
from a distorted b0 and a T1w image.
"""

from __future__ import annotations

import gzip
import json
import logging
import multiprocessing
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.types import DWIFile, ImageFile
from ...interfaces import ants, c3d, freesurfer, fsl
from ...io.bids import _load_json_field
from ...io.dmri.bids import infer_fsl_phase_encoding_direction
from ..common.mask import mask_brain


def _write_text_if_changed(path: Path, content: str) -> None:
    """Write ``content`` only when it differs, so cached files keep their mtime."""
    try:
        if path.read_text() == content:
            return
    except OSError:
        pass
    path.write_text(content)


@dataclass(frozen=True)
class _LinearTransform:
    """An ANTs-compatible linear transform and its application direction."""

    path: Path
    invert: bool = False


def _run_synb0_worker(in_file, t1_file, out_file, gpu_ids=None, device="cpu"):
    """
    Worker function to run Synb0 estimation in a separate process.
    This ensures GPU memory is released when the process terminates.
    """
    try:
        import os

        device = str(device or "cpu").lower()
        if device == "cpu":
             os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
             print("Synb0 Worker: Running TensorFlow on CPU (CUDA_VISIBLE_DEVICES=-1)")
        elif gpu_ids is not None:
             gpus = gpu_ids
             if isinstance(gpus, int):
                 gpus = [gpus]
             os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
             print(f"Synb0 Worker: Setting CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}")

        # Import inside the worker process to avoid initializing TF in main process
        from ...interfaces import dipy

        print("Synb0 Worker: Running estimation...")
        dipy.synb0_estimation(
            in_file=in_file,
            t1_file=t1_file,
            out_file=out_file
        )
        print("Synb0 Worker: Finished successfully.")

    except Exception:
        print("Synb0 Worker failed with error:")
        traceback.print_exc()
        sys.exit(1)

def _validate_nifti(path: Path, logger: logging.Logger, label: str) -> None:
    if not path.exists():
        raise ProcessingError(f"{label} does not exist: {path}")
    if path.stat().st_size == 0:
        raise ProcessingError(f"{label} is empty (0 bytes): {path}")
    if path.suffix == ".gz":
        try:
            with gzip.open(path, "rb") as f:
                _ = f.read(2)
        except Exception as e:
            raise ProcessingError(f"{label} is not valid gzip: {path} ({e})") from e


def _spatial_grids_match(first: Path, second: Path) -> bool:
    """Return whether two images occupy the same voxel grid."""
    try:
        first_image = nib.load(str(first))
        second_image = nib.load(str(second))
    except (OSError, ValueError):
        return False
    return (
        first_image.shape[:3] == second_image.shape[:3]
        and np.allclose(first_image.affine, second_image.affine, atol=1e-4)
    )


def _image_has_only_finite_values(path: Path) -> bool:
    """Return whether an image contains no NaN or infinite intensities."""
    try:
        image = nib.load(str(path))
        return bool(np.isfinite(np.asanyarray(image.dataobj)).all())
    except (OSError, ValueError):
        return False


class Synb0EstimationStep(BaseProcessingStep):
    """
    Synb0 estimation step.

    Generates an undistorted synthetic b0 image using a Deep Learning model
    (DIPY Synb0).

    The synthetic b0 can be used directly as an undistorted structural target,
    or paired with the real b0 using Synb0's zero-readout Topup convention.

    Attributes:
        method: 'dipy-dl'
    """

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance = None,
        synb0_config: dict | None = None,
    ):
        super().__init__(config, logger, provenance)
        self.method = 'dipy-dl'
        if isinstance(synb0_config, dict):
            self.synb0_cfg = dict(synb0_config)
        else:
            self.synb0_cfg = dict(
                config.get("dmri.preprocessing.distcorr.synb0", {}) or {}
            )
            sibling_skull_strip = config.get(
                "dmri.preprocessing.distcorr.skull_strip", {}
            )
            if isinstance(sibling_skull_strip, dict):
                self.synb0_cfg.setdefault("skull_strip", sibling_skull_strip)
        nested_skull_strip = self.synb0_cfg.get("skull_strip") or {}
        if isinstance(nested_skull_strip, dict):
            self.synb0_cfg.setdefault(
                "skull_strip_registration",
                bool(nested_skull_strip.get("enabled", False)),
            )
            self.synb0_cfg.setdefault(
                "skull_strip_method",
                nested_skull_strip.get("method", "synthstrip"),
            )
            self.synb0_cfg.setdefault(
                "skull_strip_moving",
                bool(nested_skull_strip.get("strip_moving", True)),
            )
            self.synb0_cfg.setdefault(
                "skull_strip_fixed",
                bool(nested_skull_strip.get("strip_fixed", True)),
            )
        self.synb0_cfg.pop("enabled", None)
        self.logger.info("Initialized Synb0 estimation (Deep Learning).")

    @staticmethod
    def _is_dwi_supersynth_source(source: str, preference: str) -> bool:
        return (
            source in {"dwi_supersynth", "supersynth_dwi", "diffusion_supersynth", "b0_supersynth"}
            or (source in {"supersynth", "prefer_supersynth"} and preference in {"dwi", "b0", "diffusion", "mean_b0"})
        )

    @staticmethod
    def _synb0_phase_encoding(direction: str) -> str:
        """Keep the acquired PE sign; zero readout makes Synb0 undistorted."""
        direction = str(direction or "").strip()
        if direction not in {"i", "i-", "j", "j-", "k", "k-"}:
            raise ProcessingError(
                f"Cannot create Synb0 metadata from direction {direction!r}"
            )
        return direction

    def _bias_correct_t1(self, t1w_mgz: Path, output_dir: Path) -> Path:
        """Bias-correct the Synb0 T1, using ANTs when FreeSurfer lacks MINC."""
        t1w_n3 = output_dir / "t1w_n3.mgz"
        try:
            freesurfer.mri_nu_correct(in_file=t1w_mgz, out_file=t1w_n3)
        except Exception as exc:
            self.logger.warning(
                "FreeSurfer mri_nu_correct failed during Synb0 T1 preprocessing "
                "(%s). Falling back to ANTs N4 bias correction.",
                exc,
            )
            if t1w_n3.exists():
                t1w_n3.unlink()
            t1w_n4_input = output_dir / "t1w_n4_input.nii.gz"
            t1w_n4 = output_dir / "t1w_n4.nii.gz"
            freesurfer.mri_convert(in_file=t1w_mgz, out_file=t1w_n4_input)
            ants.n4bias(
                in_file=t1w_n4_input,
                out_file=t1w_n4,
                nthreads=int(getattr(self.config, "n_cpus", 1) or 1),
            )
            freesurfer.mri_convert(in_file=t1w_n4, out_file=t1w_n3)
        return t1w_n3

    def _normalize_t1(self, t1w_bias_corrected: Path, output_dir: Path) -> Path:
        """Normalize T1 intensities when FreeSurfer can identify control points."""
        t1w_norm = output_dir / "t1w_norm.mgz"
        try:
            freesurfer.mri_normalize(
                in_file=t1w_bias_corrected,
                out_file=t1w_norm,
            )
        except Exception as exc:
            self.logger.warning(
                "FreeSurfer mri_normalize failed during Synb0 T1 preprocessing "
                "(%s). Continuing with the bias-corrected T1.",
                exc,
            )
            if t1w_norm.exists():
                t1w_norm.unlink()
            freesurfer.mri_convert(
                in_file=t1w_bias_corrected,
                out_file=t1w_norm,
            )
        return t1w_norm

    def _register_t1w_to_dwi(
        self,
        t1w_registration_path: Path,
        registration_ref_path: Path,
        output_dir: Path,
        *,
        moving_apply_path: Path | None = None,
    ) -> tuple[_LinearTransform, _LinearTransform]:
        """Estimate rigid T1w↔DWI transforms using the selected fixed contrast."""
        # SuperSynth commonly writes SynthT1.mgz. Normalize both sides of the
        # registration boundary to NIfTI so FSL and ANTs see identical inputs.
        if t1w_registration_path.suffix.lower() == ".mgz":
            registration_moving_nii = output_dir / "registration_moving.nii.gz"
            freesurfer.mri_convert(
                in_file=t1w_registration_path,
                out_file=registration_moving_nii,
            )
            t1w_registration_path = registration_moving_nii

        if registration_ref_path.suffix.lower() == ".mgz":
            registration_ref_nii = output_dir / "registration_ref.nii.gz"
            freesurfer.mri_convert(
                in_file=registration_ref_path,
                out_file=registration_ref_nii,
            )
            registration_ref_path = registration_ref_nii

        moving_registration_path = t1w_registration_path
        fixed_registration_path = registration_ref_path
        if self._skull_strip_registration_enabled():
            if self.synb0_cfg.get("skull_strip_moving", True):
                moving_registration_path = self._skull_strip_registration_image(
                    t1w_registration_path,
                    output_dir / "registration_masks" / "t1w_moving",
                )
            if self.synb0_cfg.get("skull_strip_fixed", True):
                fixed_registration_path = self._skull_strip_registration_image(
                    registration_ref_path,
                    output_dir / "registration_masks" / "dwi_fixed",
                )

        return self._estimate_linear_registration(
            moving_registration_path=moving_registration_path,
            fixed_registration_path=fixed_registration_path,
            moving_apply_path=moving_apply_path or t1w_registration_path,
            fixed_apply_path=registration_ref_path,
            output_dir=output_dir,
            stem="t1w_2_dwi",
            transform_type="Rigid",
            dof=6,
            output_image=output_dir / "t1w_brain_reg.nii.gz",
            artifact_tag=(
                "supersynth" if self._uses_supersynth_registration() else None
            ),
        )

    def _registration_backend(self) -> str:
        backend = str(
            self.synb0_cfg.get(
                "registration_backend",
                self.synb0_cfg.get("registration_tool", "fsl"),
            )
        ).strip().lower()
        if backend == "mri_synthmorph":
            backend = "synthmorph"
        if backend not in {"fsl", "ants", "synthmorph"}:
            raise ValidationError(
                "synb0.registration_backend must be 'fsl', 'ants', or "
                "'synthmorph'."
            )
        return backend

    def _synthmorph_model(self, transform_type: str) -> str:
        """Resolve a linear SynthMorph model for a Synb0 registration stage."""
        stage = str(transform_type).strip().lower()
        default = "affine" if stage == "affine" else "rigid"
        model = str(
            self.synb0_cfg.get(
                f"synthmorph_{default}_model",
                self.synb0_cfg.get("synthmorph_model", default),
            )
        ).strip().lower()
        if model not in {"rigid", "affine"}:
            raise ValidationError(
                "Synb0 SynthMorph registration requires a linear model: "
                "'rigid' or 'affine'."
            )
        return model

    def _skull_strip_registration_enabled(self) -> bool:
        return bool(
            self.synb0_cfg.get(
                "skull_strip_registration",
                self.synb0_cfg.get("skull_strip_registration_inputs", False),
            )
        )

    def _skull_strip_registration_image(
        self,
        image_path: Path,
        output_dir: Path,
    ) -> Path:
        """Create a brain-only proxy used solely to estimate a transform."""
        method = str(
            self.synb0_cfg.get(
                "skull_strip_method",
                self.synb0_cfg.get(
                    "registration_skull_strip_method",
                    "synthstrip",
                ),
            )
        ).lower()
        brain = mask_brain(
            input_image=image_path,
            output_dir=output_dir,
            method=method,
            nthreads=int(getattr(self.config, "n_cpus", 1) or 1),
            use_gpu=bool(getattr(self.config, "use_gpu", False)),
        )
        return Path(brain.img)

    def _estimate_linear_registration(
        self,
        *,
        moving_registration_path: Path,
        fixed_registration_path: Path,
        moving_apply_path: Path,
        fixed_apply_path: Path,
        output_dir: Path,
        stem: str,
        transform_type: Literal["Rigid", "Affine"],
        dof: int,
        output_image: Path,
        artifact_tag: str | None = None,
    ) -> tuple[_LinearTransform, _LinearTransform]:
        """
        Estimate on registration proxies and resample the original moving image.

        The returned transforms are always directly consumable by
        ``ants.apply_transforms``. For ANTs linear transforms, the inverse is
        represented by the same affine matrix with ``invert=True``.
        """
        backend = self._registration_backend()
        nthreads = int(getattr(self.config, "n_cpus", 1) or 1)
        suffix_parts = [
            part
            for part in (
                artifact_tag,
                "brain" if self._skull_strip_registration_enabled() else None,
            )
            if part
        ]
        artifact_suffix = (
            f"_{'_'.join(suffix_parts)}" if suffix_parts else ""
        )
        proxy_output = (
            output_dir
            / f"{stem}{artifact_suffix}_{backend}_registration_proxy.nii.gz"
        )

        self.logger.info(
            "Estimating %s registration with %s%s",
            stem,
            backend.upper(),
            " on skull-stripped proxies"
            if self._skull_strip_registration_enabled()
            else "",
        )

        if backend == "ants":
            prefix = output_dir / f"{stem}{artifact_suffix}_ants_"
            _, transforms = ants.registration(
                fixed_file=fixed_registration_path,
                moving_file=moving_registration_path,
                out_prefix=prefix,
                transform_type=transform_type,
                interpolator="linear",
                nthreads=nthreads,
            )
            transforms = [Path(transform) for transform in transforms]
            if len(transforms) != 1:
                raise ProcessingError(
                    f"ANTs {transform_type} registration for {stem} returned "
                    f"{len(transforms)} transforms; expected one affine transform."
            )
            forward = _LinearTransform(transforms[0], False)
            inverse = _LinearTransform(transforms[0], True)
        elif backend == "synthmorph":
            model = self._synthmorph_model(transform_type)
            moving_name, fixed_name = stem.split("_2_", 1)
            inverse_stem = f"{fixed_name}_2_{moving_name}"
            forward_lta = (
                output_dir
                / f"{stem}{artifact_suffix}_synthmorph_{model}.lta"
            )
            inverse_lta = (
                output_dir
                / f"{inverse_stem}{artifact_suffix}_synthmorph_{model}.lta"
            )
            freesurfer.mri_synthmorph_register(
                moving=moving_registration_path,
                target=fixed_registration_path,
                transform_out=forward_lta,
                inverse_transform_out=inverse_lta,
                model=model,
                extra_args=str(
                    self.synb0_cfg.get("synthmorph_register_args", "") or ""
                ),
                overwrite=True,
            )

            forward_itk = (
                output_dir
                / f"{stem}{artifact_suffix}_synthmorph_{model}.txt"
            )
            inverse_itk = (
                output_dir
                / f"{inverse_stem}{artifact_suffix}_synthmorph_{model}.txt"
            )
            # lta_to_itk intentionally caches existing outputs. This method is
            # reached only when Synb0 is rerunning registration, so invalidate
            # conversions that may describe an older SynthMorph transform.
            for converted_transform in (forward_itk, inverse_itk):
                if converted_transform.exists():
                    converted_transform.unlink()
            freesurfer.lta_to_itk(
                forward_lta,
                forward_itk,
                src=moving_registration_path,
                trg=fixed_registration_path,
            )
            freesurfer.lta_to_itk(
                inverse_lta,
                inverse_itk,
                src=fixed_registration_path,
                trg=moving_registration_path,
            )
            forward = _LinearTransform(forward_itk, False)
            inverse = _LinearTransform(inverse_itk, False)
        else:
            forward_fsl = output_dir / f"{stem}{artifact_suffix}.mat"
            _, forward_fsl = fsl.flirt(
                in_file=moving_registration_path,
                ref_file=fixed_registration_path,
                out_file=proxy_output,
                omat=forward_fsl,
                cost="normmi",
                dof=dof,
                extra_args=(
                    "-searchcost normmi -searchrx -180 180 "
                    "-searchry -180 180 -searchrz -180 180"
                ),
            )
            forward_ants = output_dir / f"{stem}{artifact_suffix}.txt"
            c3d.fsl2ants(
                ref_file=fixed_registration_path,
                in_file=moving_registration_path,
                transform_file=forward_fsl,
                out_file=forward_ants,
            )

            moving_name, fixed_name = stem.split("_2_", 1)
            inverse_stem = f"{fixed_name}_2_{moving_name}"
            inverse_fsl = output_dir / f"{inverse_stem}{artifact_suffix}.mat"
            fsl.convert_xfm(
                in_file=forward_fsl,
                out_file=inverse_fsl,
                inverse=True,
            )
            inverse_ants = output_dir / f"{inverse_stem}{artifact_suffix}.txt"
            c3d.fsl2ants(
                ref_file=moving_registration_path,
                in_file=fixed_registration_path,
                transform_file=inverse_fsl,
                out_file=inverse_ants,
            )
            forward = _LinearTransform(forward_ants, False)
            inverse = _LinearTransform(inverse_ants, False)

        ants.apply_transforms(
            fixed_file=fixed_apply_path,
            moving_file=moving_apply_path,
            out_file=output_image,
            transforms=[forward.path],
            invert_transforms=[forward.invert],
            interpolator="linear",
            nthreads=nthreads,
        )
        return forward, inverse

    def _register_t1w_to_mni(
        self,
        t1w_norm_path: Path,
        t1w_brain_path: Path,
        mni_atlas_path: Path,
        output_dir: Path,
    ) -> tuple[_LinearTransform, _LinearTransform]:
        """Estimate the affine T1w↔MNI transform with the selected backend."""
        moving_registration_path = t1w_norm_path
        fixed_registration_path = mni_atlas_path
        if self._skull_strip_registration_enabled():
            if self.synb0_cfg.get("skull_strip_moving", True):
                moving_registration_path = t1w_brain_path
            if self.synb0_cfg.get("skull_strip_fixed", True):
                fixed_registration_path = self._skull_strip_registration_image(
                    mni_atlas_path,
                    output_dir / "registration_masks" / "mni_fixed",
                )

        return self._estimate_linear_registration(
            moving_registration_path=moving_registration_path,
            fixed_registration_path=fixed_registration_path,
            moving_apply_path=t1w_norm_path,
            fixed_apply_path=mni_atlas_path,
            output_dir=output_dir,
            stem="t1w_2_mni",
            transform_type="Affine",
            dof=12,
            output_image=output_dir / "t1w_mni.nii.gz",
        )

    def _extract_mean_b0(self, input_dwi: DWIFile, b0_path: Path, force: bool = False, as_4d: bool = True,
                         first_only: bool = False) -> Path:
        """Write the mean b0, or only volume 0 when ``first_only`` is set."""
        if b0_path.exists() and not force:
            try:
                if (
                    b0_path.stat().st_mtime >= Path(input_dwi.img).stat().st_mtime
                    and _spatial_grids_match(b0_path, Path(input_dwi.img))
                    and _image_has_only_finite_values(b0_path)
                ):
                    return b0_path
                self.logger.info(
                    "Cached Synb0 real-b0 reference is stale or uses a different "
                    "DWI grid; extracting it again."
                )
            except (OSError, ValueError) as exc:
                self.logger.warning(
                    "Could not validate cached Synb0 real-b0 reference %s (%s); "
                    "extracting it again.",
                    b0_path,
                    exc,
                )

        _validate_nifti(input_dwi.img, self.logger, "Input DWI")
        try:
            img = nib.load(str(input_dwi.img))
        except Exception as e:
            size = input_dwi.img.stat().st_size
            raise ProcessingError(
                f"Failed to read input DWI NIfTI: {input_dwi.img} (size={size} bytes). "
                f"Original error: {e}"
            ) from e

        data = img.get_fdata()
        b0_vol = data[..., 0]
        if not first_only and input_dwi.bval and input_dwi.bval.exists():
            try:
                bvals = np.loadtxt(str(input_dwi.bval))
                if bvals.ndim == 2:
                    bvals = bvals[0]
                b0_indices = np.where(bvals < 50)[0]
                if len(b0_indices) > 0:
                    b0_vol = data[..., b0_indices]
            except Exception as e:
                self.logger.warning(f"Could not parse bvals for Synb0 b0 extraction; using first volume: {e}")

        nonfinite_count = int(np.size(b0_vol) - np.count_nonzero(np.isfinite(b0_vol)))
        if nonfinite_count:
            self.logger.warning(
                "Synb0 b0 source contains %d non-finite samples; ignoring them "
                "when averaging and replacing voxels with no finite sample by zero.",
                nonfinite_count,
            )
        if b0_vol.ndim == 4:
            finite = np.isfinite(b0_vol)
            finite_count = finite.sum(axis=-1)
            finite_sum = np.where(finite, b0_vol, 0.0).sum(axis=-1)
            b0_vol = np.divide(
                finite_sum,
                finite_count,
                out=np.zeros_like(finite_sum),
                where=finite_count > 0,
            )
        else:
            b0_vol = np.nan_to_num(b0_vol, nan=0.0, posinf=0.0, neginf=0.0)

        if not np.any(np.isfinite(b0_vol) & (b0_vol > 0)):
            raise ProcessingError(
                "Synb0 could not extract a usable b0: the selected b0 volumes "
                "contain no finite positive signal"
            )
        b0_vol = np.asarray(b0_vol, dtype=np.float32)
        if as_4d and b0_vol.ndim == 3:
            b0_vol = b0_vol[..., np.newaxis]

        b0_img = nib.Nifti1Image(b0_vol, img.affine, img.header)
        # A mean b0 is not a vector field; a VECTOR intent copied from the DWI
        # header makes ANTsPy segfault when it warps this image.
        b0_img.header.set_intent("none")
        b0_img.to_filename(b0_path)
        return b0_path

    def _prepare_anatomical_series(
        self,
        images: list[ImageFile],
        output_dir: Path,
        *,
        force: bool = False,
    ) -> ImageFile:
        """Collapse a VFA-like or 4-D anatomical series to one 3-D image."""
        first = images[0]
        suffix = str(first.entities.get("suffix", "")).lower()
        vfa_like = suffix in {"vfa", "spgr", "ssfp", "flash"}
        selected = images if vfa_like else [first]

        first_img = nib.load(str(first.img))
        if len(selected) == 1 and first_img.ndim == 3:
            return first

        mode = str(
            self.synb0_cfg.get("anatomical_series_mode", "mean")
        ).lower()
        if mode not in {"mean", "representative", "first"}:
            raise ProcessingError(
                "synb0.anatomical_series_mode must be 'mean' or 'representative'."
            )

        prepared_path = output_dir / (
            f"anatomical_desc-{'mean' if mode == 'mean' else 'representative'}"
            "_supersynthInput.nii.gz"
        )
        if prepared_path.exists() and not force:
            return ImageFile(
                entities={**first.entities, "desc": f"{mode}SupersynthInput"},
                img=prepared_path,
                json=None,
            )

        volumes: list[np.ndarray] = []
        reference_img = None
        for image in selected:
            loaded = nib.load(str(image.img))
            data = loaded.get_fdata()
            image_volumes = (
                [data[..., index] for index in range(data.shape[-1])]
                if data.ndim == 4
                else [data]
            )
            if reference_img is None:
                reference_img = loaded
            elif (
                loaded.shape[:3] != reference_img.shape[:3]
                or not np.allclose(loaded.affine, reference_img.affine)
            ):
                raise ProcessingError(
                    "VFA/SPGR/SSFP anatomical images must share geometry "
                    "before they can be averaged for SuperSynth."
                )
            volumes.extend(image_volumes)

        if mode == "mean":
            prepared_data = np.mean(np.stack(volumes, axis=-1), axis=-1)
        else:
            index = int(self.synb0_cfg.get("anatomical_series_index", 0))
            if index < 0 or index >= len(volumes):
                raise ProcessingError(
                    f"anatomical_series_index={index} is outside the available "
                    f"range 0..{len(volumes) - 1}."
                )
            prepared_data = volumes[index]

        assert reference_img is not None
        nib.Nifti1Image(
            prepared_data,
            reference_img.affine,
            reference_img.header,
        ).to_filename(prepared_path)
        return ImageFile(
            entities={**first.entities, "desc": f"{mode}SupersynthInput"},
            img=prepared_path,
            json=None,
        )

    def _prepare_anatomical_t1w(
        self,
        context: dict,
        output_dir: Path,
        *,
        force: bool = False,
    ) -> ImageFile | None:
        """Return an acquired T1w or synthesize one from another anatomy scan."""
        t1w_files = context.get("t1w_files", [])
        if t1w_files:
            context["synb0_t1w_source"] = "acquired_t1w"
            return t1w_files[0]

        candidates = list(context.get("anatomical_files") or [])
        if not candidates:
            candidates = list(context.get("t2w_files") or [])
        if not candidates:
            return None

        preference = str(self.synb0_cfg.get("anatomical_input", "auto")).lower()
        if preference != "auto":
            matches = [
                image
                for image in candidates
                if str(image.entities.get("suffix", "")).lower() == preference
            ]
            if not matches:
                raise ProcessingError(
                    f"Synb0 anatomical_input={preference!r} did not match an "
                    "available anatomical scan."
                )
        else:
            first_suffix = str(candidates[0].entities.get("suffix", "")).lower()
            matches = [
                image
                for image in candidates
                if str(image.entities.get("suffix", "")).lower() == first_suffix
            ]

        anatomical = self._prepare_anatomical_series(
            matches,
            output_dir,
            force=force,
        )

        ss_dir = output_dir / "supersynth_from_anatomical"
        from ..anat.super_synth import (
            expected_supersynth_output,
            find_supersynth_outputs,
        )

        ss_outputs = find_supersynth_outputs(ss_dir)
        synth_path = ss_outputs.get(
            "synth_t1w", expected_supersynth_output(ss_dir, "synth_t1w")
        )
        if not synth_path.exists() or force:
            self.logger.info(
                "Generating the Synb0 T1w input with SuperSynth from %s",
                anatomical.img.name,
            )
            freesurfer.mri_super_synth(
                in_file=anatomical.img,
                out_dir=ss_dir,
                mode=self.synb0_cfg.get(
                    "supersynth_mode",
                    self.config.get("anat.super_synth.mode", "invivo"),
                ),
                threads=getattr(self.config, "n_cpus", -1),
                device=self.synb0_cfg.get(
                    "supersynth_device",
                    self.config.get("anat.super_synth.device"),
                ),
                sharpen_synths=bool(
                    self.synb0_cfg.get(
                        "supersynth_sharpen_synths",
                        self.config.get("anat.super_synth.sharpen_synths", False),
                    )
                ),
                overwrite=force,
            )
            ss_outputs = find_supersynth_outputs(ss_dir)
            synth_path = ss_outputs.get("synth_t1w", synth_path)

        _validate_nifti(synth_path, self.logger, "Anatomical SuperSynth T1w")
        context["synb0_anatomical_input"] = anatomical
        context["synb0_t1w_source"] = "supersynth_anatomical"
        return ImageFile(
            entities={
                **anatomical.entities,
                "desc": "synthT1w",
                "suffix": "T1w",
            },
            img=synth_path,
            json=None,
        )

    def _prepare_supersynth_registration_reference(
        self,
        context: dict,
        output_dir: Path,
        *,
        input_dwi: DWIFile | None = None,
        b0_path: Path | None = None,
        force: bool = False,
    ) -> Path | None:
        """
        Generate a DWI-derived T1-like image used only for T1w-to-DWI registration.

        The returned image must never replace the supplied T1w as the anatomical
        input to the Synb0 model.
        """
        enabled = self._uses_supersynth_registration()
        if not enabled:
            return None

        supersynth_b0_path = output_dir / "real_b0_desc-supersynthInput.nii.gz"
        if input_dwi is not None:
            supersynth_b0_path = self._extract_mean_b0(
                input_dwi,
                supersynth_b0_path,
                force=force,
                as_4d=False,
            )
        elif b0_path is not None and Path(b0_path).exists():
            supersynth_b0_path = Path(b0_path)
        else:
            raise ProcessingError(
                "SuperSynth-assisted Synb0 registration requires an extracted DWI b0."
            )

        synth_path = self._run_supersynth_registration_proxy(
            supersynth_b0_path,
            output_dir / "supersynth_from_dwi",
            force=force,
            label="DWI-derived",
        )
        context["synb0_registration_reference"] = synth_path
        context["synb0_registration_method"] = "supersynth"
        return synth_path

    def _uses_supersynth_registration(self) -> bool:
        """Return whether contrast-matched SuperSynth registration is enabled."""
        registration_method = str(
            self.synb0_cfg.get(
                "registration",
                self.synb0_cfg.get("registration_method", "direct"),
            )
        ).lower()
        source = str(self.synb0_cfg.get("t1w_source", "raw")).lower()
        preference = str(self.synb0_cfg.get("supersynth_input", "auto")).lower()
        return (
            registration_method in {"supersynth", "super_synth"}
            or bool(self.synb0_cfg.get("use_supersynth_registration", False))
            # Backward compatibility for configurations written before
            # SuperSynth was restricted to registration assistance.
            or source in {"supersynth", "prefer_supersynth"}
            or self._is_dwi_supersynth_source(source, preference)
        )

    def _run_supersynth_registration_proxy(
        self,
        input_path: Path,
        ss_dir: Path,
        *,
        force: bool,
        label: str,
    ) -> Path:
        """Generate one T1-like image used only for transform estimation."""
        from ..anat.super_synth import (
            expected_supersynth_output,
            find_supersynth_outputs,
        )

        ss_outputs = find_supersynth_outputs(ss_dir)
        synth_path = ss_outputs.get(
            "synth_t1w", expected_supersynth_output(ss_dir, "synth_t1w")
        )
        if not synth_path.exists() or force:
            self.logger.info(
                "Generating a %s SuperSynth T1w registration proxy",
                label,
            )
            freesurfer.mri_super_synth(
                in_file=input_path,
                out_dir=ss_dir,
                mode=self.synb0_cfg.get(
                    "supersynth_mode",
                    self.config.get("anat.super_synth.mode", "invivo"),
                ),
                threads=getattr(self.config, "n_cpus", -1),
                device=self.synb0_cfg.get(
                    "supersynth_device",
                    self.config.get("anat.super_synth.device"),
                ),
                sharpen_synths=bool(
                    self.synb0_cfg.get(
                        "supersynth_sharpen_synths",
                        self.config.get("anat.super_synth.sharpen_synths", False),
                    )
                ),
                overwrite=force,
            )
            ss_outputs = find_supersynth_outputs(ss_dir)
            synth_path = ss_outputs.get("synth_t1w", synth_path)

        _validate_nifti(synth_path, self.logger, f"{label} SuperSynth T1w")
        return synth_path

    def _prepare_supersynth_registration_moving(
        self,
        context: dict,
        output_dir: Path,
        *,
        t1w_path: Path,
        force: bool = False,
    ) -> Path | None:
        """Create a T1-like moving proxy to match the fixed SuperSynth contrast."""
        if not self._uses_supersynth_registration():
            return None

        synth_path = self._run_supersynth_registration_proxy(
            t1w_path,
            output_dir / "supersynth_from_t1w_registration",
            force=force,
            label="anatomical-derived",
        )
        context["synb0_registration_moving"] = synth_path
        return synth_path

    def validate_inputs(self, first_arg, output_dir: Path, **kwargs) -> None:
        context, _ = self.unpack_input(first_arg)
        if context is None:
             raise ValidationError("Synb0EstimationStep requires pipeline context.")
        self._registration_backend()

        has_anatomical = bool(
            context.get("t1w_files")
            or context.get("anatomical_files")
            or context.get("t2w_files")
        )
        if not has_anatomical:
            raise ValidationError(
                "Synb0 estimation requires an undistorted anatomical image. "
                "A non-T1w anatomical scan will be converted to T1w with SuperSynth."
            )

        dwi_files = context.get("dwi_files", [])
        if not dwi_files:
            raise ValidationError("No DWI files found for Synb0 estimation.")

    def run(self, first_arg, output_dir: Path, **kwargs) -> dict:
        """
        Run Synb0 estimation.
        """
        context, _ = self.unpack_input(first_arg)
        if context is None:
            raise ProcessingError("Synb0EstimationStep must run in pipeline context mode.")
        dwi_files: list[DWIFile] = context.get("dwi_files", [])
        output_dir = self.get_step_output_dir(output_dir)
        force = bool(kwargs.get("force", False))

        # We need to generate a synthetic b0 for each distinct acquisition group?
        # Or usually just one per session if they share geometry?
        # Let's assume we do it for the first DWI file and assume others share distortion if valid.
        # Ideally, we should check for different PE directions.

        # For simplicity, pick the first valid DWI as the "forward" b0 source.
        input_dwi = None
        for candidate in dwi_files:
            try:
                _validate_nifti(candidate.img, self.logger, "Input DWI")
                _ = nib.load(str(candidate.img))
            except Exception as e:
                self.logger.warning(f"Skipping invalid DWI for Synb0: {candidate.img} ({e})")
                continue
            input_dwi = candidate
            break

        if input_dwi is None:
            raise ProcessingError("No valid DWI files found for Synb0 estimation.")

        real_json = input_dwi.json
        real_pe = infer_fsl_phase_encoding_direction(input_dwi)
        if real_pe is None and _load_json_field(real_json, "PhaseEncodingAxis"):
            raise ValidationError(
                f"Synb0 cannot resolve phase-encoding polarity for {input_dwi.img}. "
                "Set PhaseEncodingDirection in the DWI JSON or use a matching dir-* label."
            )

        should_skip = False
        # 1. Check if outputs exist
        syn_b0_path = output_dir / "syn_b0_desc-synthetic.nii.gz"
        syn_b0_native_path = output_dir / "syn_b0_native.nii.gz"
        syn_b0_structural_path = output_dir / "syn_b0_desc-undistortedStructural.nii.gz"
        syn_json_path = syn_b0_path.with_suffix(".json")
        b0_path = output_dir / "real_b0.nii.gz"
        first_only = bool(context.get("b0_first"))
        if first_only:
            # TOPUP must start from the volume Eddy uses as its reference.
            b0_path = output_dir / "real_b0_desc-first.nii.gz"
        dummy_bval_path = output_dir / "b0.bval"
        dummy_bvec_path = output_dir / "b0.bvec"

        self._extract_mean_b0(input_dwi, b0_path, force=force, first_only=first_only)

        t1w_ref = self._prepare_anatomical_t1w(
            context,
            output_dir,
            force=force,
        )
        if t1w_ref is None:
             raise ProcessingError("Synb0 estimation requires an anatomical image.")

        t1w_path = t1w_ref.img
        registration_ref_path = self._prepare_supersynth_registration_reference(
            context,
            output_dir,
            input_dwi=input_dwi,
            b0_path=b0_path,
            force=force,
        ) or b0_path

        if syn_b0_path.exists() and b0_path.exists() and syn_b0_native_path.exists() and syn_json_path.exists() and dummy_bval_path.exists() and not kwargs.get('force', False):
            # Check timestamps
            out_mtime = syn_b0_path.stat().st_mtime
            t1_mtime = t1w_path.stat().st_mtime
            dwi_mtime = input_dwi.img.stat().st_mtime
            registration_ref_mtime = registration_ref_path.stat().st_mtime
            missing_matched_moving = False
            if self._uses_supersynth_registration():
                from ..anat.super_synth import find_supersynth_outputs

                moving_outputs = find_supersynth_outputs(
                    output_dir / "supersynth_from_t1w_registration"
                )
                missing_matched_moving = "synth_t1w" not in moving_outputs

            if (
                t1_mtime > out_mtime
                or dwi_mtime > out_mtime
                or registration_ref_mtime > out_mtime
                or missing_matched_moving
                or not _spatial_grids_match(syn_b0_native_path, b0_path)
            ):
                 self.logger.info(
                     "Synb0 inputs or registration proxies changed. Re-running."
                 )
            else:
                 self.logger.info(f"Skipping Synb0 estimation (outputs exist and are up-to-date): {syn_b0_path}")
                 should_skip = True

        if not should_skip:
            # The inference wrapper intentionally reuses an existing output.
            # Remove stale products here so a changed/reoriented DWI actually
            # triggers inference and native-grid resampling instead of silently
            # retaining the previous geometry.
            syn_b0_path.unlink(missing_ok=True)
            syn_b0_native_path.unlink(missing_ok=True)

            #Preprocess T1w
            #Normalize T1w
            t1w_mgz = output_dir / "t1w.mgz"
            freesurfer.mri_convert(in_file=t1w_path, out_file=t1w_mgz)

            t1w_n3 = self._bias_correct_t1(t1w_mgz, output_dir)

            t1w_norm = self._normalize_t1(t1w_n3, output_dir)

            t1w_norm_nii = output_dir / "t1w_norm.nii.gz"
            freesurfer.mri_convert(in_file=t1w_norm, out_file=t1w_norm_nii)

            #Skull-strip T1w
            t1w_brain, t1w_mask = mask_brain(
                input_image=t1w_norm_nii,
                output_dir=output_dir,
                method="synthstrip",
                return_mask=True,
                use_gpu=getattr(self.config, 'use_gpu', False)
            )

            # Get paths
            t1w_brain_path = t1w_brain.img
            # t1w_mask_path = t1w_mask.img

            # With SuperSynth-assisted registration, synthesize the same T1-like
            # contrast from both sides of the registration pair. These images
            # are used only to estimate the transform.
            registration_moving_path = (
                self._prepare_supersynth_registration_moving(
                    context,
                    output_dir,
                    t1w_path=t1w_norm_nii,
                    force=force,
                )
                or (
                    t1w_norm_nii
                    if self._skull_strip_registration_enabled()
                    else t1w_brain_path
                )
            )

            # Register the anatomical image to DWI space using direct images or
            # matched SuperSynth proxies. The resulting transform is applied to
            # the original normalized T1w, never to the inference input itself.
            t1w_2_dwi, dwi_2_t1w = self._register_t1w_to_dwi(
                registration_moving_path,
                registration_ref_path,
                output_dir,
                moving_apply_path=t1w_norm_nii,
            )

            #REGISTER T1 to Atlas
            mni_atlas_img = Path(__file__).parent / "data" / "mni_icbm152_t1_tal_nlin_asym_09c_2_5.nii.gz"
            t1w_2_mni, mni_2_t1w = self._register_t1w_to_mni(
                t1w_norm_nii,
                t1w_brain_path,
                mni_atlas_img,
                output_dir,
            )


            #Apply linear registration to normalized T1w to get into Atlas space
            t1w_norm_atlas = output_dir / "t1w_norm_mni.nii.gz"
            b0_in_mni = output_dir / "b0_in_mni.nii.gz"

            ants.apply_transforms(fixed_file=mni_atlas_img,
                                  moving_file=t1w_norm_nii,
                                  out_file=t1w_norm_atlas,
                                  transforms=[t1w_2_mni.path],
                                  invert_transforms=[t1w_2_mni.invert],
                                  interpolator="bSpline")

            #Apply series of registrations to dwi
            # Chain: DWI -> T1w -> MNI
            ants.apply_transforms(fixed_file=mni_atlas_img,
                                  moving_file=b0_path,
                                  out_file=b0_in_mni,
                                  transforms=[t1w_2_mni.path, dwi_2_t1w.path],
                                  invert_transforms=[t1w_2_mni.invert, dwi_2_t1w.invert],
                                  interpolator="bSpline")


            # 2. Run Synb0 Estimation (Real b0 + T1w -> Synthetic Reverse b0)
            try:
                # Prepare arguments
                synb0_device = str(self.synb0_cfg.get("device", "cpu")).lower()
                gpu_ids = self.synb0_cfg.get("gpu_ids", self.config.gpu_ids)

                self.logger.info("Launching Synb0 estimation in a separate process to manage GPU memory...")

                # Launch process
                p = multiprocessing.Process(
                    target=_run_synb0_worker,
                    kwargs={
                        'in_file': b0_in_mni,
                        't1_file': t1w_norm_atlas,
                        'out_file': syn_b0_path,
                        'gpu_ids': gpu_ids,
                        'device': synb0_device,
                    }
                )
                p.start()
                p.join()

                if p.exitcode != 0:
                    raise ProcessingError(f"Synb0 estimation subprocess failed with exit code {p.exitcode}")

            except Exception as e:
                 raise ProcessingError(f"Synb0 estimation execution failed: {e}") from e

            #Now inverse warp the synthetic to native b0 space
            # Chain: Synthetic -> T1w -> DWI
            # syn_b0_native_path declared above
            ants.apply_transforms(fixed_file=b0_path,
                                  moving_file=syn_b0_path,
                                  out_file=syn_b0_native_path,
                                  transforms=[t1w_2_dwi.path, mni_2_t1w.path],
                                  invert_transforms=[t1w_2_dwi.invert, mni_2_t1w.invert],
                                  interpolator="bSpline")

            if not _spatial_grids_match(syn_b0_native_path, b0_path):
                native_shape = nib.load(str(syn_b0_native_path)).shape[:3]
                expected_shape = nib.load(str(b0_path)).shape[:3]
                raise ProcessingError(
                    "Synb0 native-space output does not match the current DWI "
                    f"grid: got {native_shape}, expected {expected_shape}"
                )

            #Warp T1w mask to DWI space
            t1w_mask_2_dwi = output_dir / "t1w_mask_2_dwi.nii.gz"
            ants.apply_transforms(fixed_file=b0_path,
                                  moving_file=t1w_mask,
                                  out_file=t1w_mask_2_dwi,
                                  transforms=[t1w_2_dwi.path],
                                  invert_transforms=[t1w_2_dwi.invert],
                                  interpolator="nearestNeighbor")




            #Force 4D for syn_b0_native
            img_syn = nib.load(str(syn_b0_native_path))
            if img_syn.ndim == 3:
                 nib.Nifti1Image(img_syn.get_fdata()[..., np.newaxis], img_syn.affine, img_syn.header).to_filename(syn_b0_native_path)

            #Force 4D for b0_path (real b0)
            img_b0 = nib.load(str(b0_path))
            if img_b0.ndim == 3:
                 nib.Nifti1Image(img_b0.get_fdata()[..., np.newaxis], img_b0.affine, img_b0.header).to_filename(b0_path)

        # TORTOISE uses Synb0 as an undistorted structural target, never as
        # reverse-PE down_data.  Keep a dedicated 3D image for that interface;
        # the singleton-4D copy below remains available for Topup workflows.
        if (
            force
            or not syn_b0_structural_path.exists()
            or syn_b0_native_path.stat().st_mtime > syn_b0_structural_path.stat().st_mtime
        ):
            syn_native = nib.load(str(syn_b0_native_path))
            syn_structural_data = np.asanyarray(syn_native.dataobj)
            if syn_structural_data.ndim == 4:
                syn_structural_data = syn_structural_data[..., 0]
            nib.save(
                nib.Nifti1Image(
                    syn_structural_data,
                    syn_native.affine,
                    syn_native.header.copy(),
                ),
                syn_b0_structural_path,
            )
        context["synb0_undistorted_reference"] = syn_b0_structural_path

        # Always refresh the cheap sidecars, including for cached Synb0 images
        # created before synthetic gradients and reverse-PE metadata were fixed.
        syn_meta = {
            # Synb0-DISCO's Topup convention preserves the acquired PE
            # direction and assigns zero readout (infinite bandwidth).
            "PhaseEncodingDirection": self._synb0_phase_encoding(real_pe or "j-"),
            "TotalReadoutTime": 0.0,
            "Synthesized": True,
            "Undistorted": True,
        }
        # Write only on change: these sidecars are TOPUP inputs, and a fresh
        # mtime makes TopupStep (and everything after it) re-run.
        _write_text_if_changed(syn_json_path, json.dumps(syn_meta, indent=2) + "\n")
        _write_text_if_changed(dummy_bval_path, "0\n")
        _write_text_if_changed(dummy_bvec_path, "0\n0\n0\n")

        syn_dwi_file = DWIFile(
            entities={**input_dwi.entities, "desc": "synthetic"},
            img=syn_b0_native_path,
            json=syn_json_path,
            bval=dummy_bval_path,
            bvec=dummy_bvec_path,
        )

        # 4. Create a Topup Group
        # [Real b0, Synthetic b0]
        # We need to represent the real b0 as a DWIFile too if we want to add it to the group?
        # The input_dwi is the whole 4D file. We extracted real_b0.
        # Let's wrap real_b0 as well to be clean.
        real_b0_obj = DWIFile(
            entities={**input_dwi.entities, "desc": "realb0"},
            img=b0_path,
            json=input_dwi.json, # Shares metadata
            bval=dummy_bval_path,
            bvec=None
        )

        new_group = {
            "inputs": [real_b0_obj, syn_dwi_file],
            "targets": dwi_files,
            "synthetic_reference": True,
        }

        # Add to context
        # Check if 'topup_groups' exists.
        topup_groups = context.get("topup_groups", [])
        topup_groups.append(new_group)
        context["topup_groups"] = topup_groups

        # Also need to ensure the main DWI is mapped to this group for applying corrections?
        # TopupStep usually handles mapping based on matching acquisition params.
        # We might need to manually update topup_map in TopupStep or ensure parameters match.
        # If we copy TotalReadoutTime, it should match.

        self.logger.info(
            "Synb0 undistorted reference generated; it is available as a structural "
            "target and was also added to Topup groups."
        )
        return context
