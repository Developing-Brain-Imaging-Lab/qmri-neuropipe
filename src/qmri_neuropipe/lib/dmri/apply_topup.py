"""Apply an FSL topup field after motion/eddy correction.

``ApplyTopupStep`` serves the post-TORTOISEV4 Synb0 workflow.
``PostMotionTopupStep`` serves motion/eddy methods that, unlike FSL Eddy, do
not apply the TOPUP field themselves (ANTs, NiFreeze, SHORELine, SHARD).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.caching import outputs_current
from ...core.types import DWIFile
from ...core.utils import get_nifti_stem
from ...interfaces import fsl
from ...io.bids import build_bids_name
from ...io.dmri.bids import build_acqp_index
from ..common.json_metadata import copy_json_with_metadata


class ApplyTopupStep(BaseProcessingStep):
    """Unwarp a single post-TORTOISE DWI with a Synb0-derived topup field."""

    def __init__(self, config, logger=None, provenance=None, *, method: str = "jac"):
        super().__init__(config, logger, provenance)
        self.method = str(method or "jac").lower()
        if self.method != "jac":
            raise ValidationError(
                "Post-TORTOISE ApplyTopupStep currently requires method 'jac'; "
                "least-squares restoration requires multiple PE input streams"
            )

    def validate_inputs(self, first_arg, **kwargs) -> None:
        context, current = self.unpack_input(first_arg)
        if context is None:
            raise ValidationError("ApplyTopupStep requires pipeline context mode")
        dwis = list(context.get("dwi_files") or ([current] if current else []))
        if len(dwis) != 1 or not isinstance(dwis[0], DWIFile):
            raise ValidationError(
                "Post-TORTOISE applytopup currently requires exactly one DWI stream"
            )

    def validate_outputs(self, result) -> None:
        context, current = self.unpack_input(result)
        output = current if context is not None else result
        if not isinstance(output, DWIFile):
            raise ProcessingError("ApplyTopupStep did not return a DWIFile")
        for path in (output.img, output.bval, output.bvec):
            if path is None or not Path(path).exists():
                raise ProcessingError(f"Missing post-TORTOISE applytopup output: {path}")
        if len(nib.load(str(output.img)).shape) != 4:
            raise ProcessingError("Post-TORTOISE applytopup output must be a 4D DWI")

    @staticmethod
    def _topup_base(context: dict, dwi: DWIFile) -> Path:
        mapping = context.get("topup_map", {})
        value = mapping.get(dwi.img) or mapping.get(str(dwi.img)) or context.get("topup_base")
        if not value:
            raise ProcessingError(
                "No topup result was mapped to the post-TORTOISE DWI"
            )
        return Path(value)

    def run(self, first_arg, output_dir: Path, **kwargs):
        context, current = self.unpack_input(first_arg)
        if context is None:
            raise ProcessingError("ApplyTopupStep requires pipeline context mode")
        dwi = list(context.get("dwi_files") or [current])[0]
        topup_base = self._topup_base(context, dwi)
        datain = topup_base.with_name(topup_base.name + "_topup_datain.txt")

        step_dir = self.get_step_output_dir(output_dir)
        entities = {**dwi.entities, "desc": "tortoisev4topupcorrected"}
        out_img = step_dir / build_bids_name(entities)
        stem = get_nifti_stem(out_img)
        out_bval = step_dir / f"{stem}.bval"
        out_bvec = step_dir / f"{stem}.bvec"
        out_json = step_dir / f"{stem}.json"

        fsl.applytopup(
            dwi,
            out_img,
            topup_base=topup_base,
            datain=datain,
            in_index=1,
            method=self.method,
            force=bool(kwargs.get("force", False)),
        )
        if dwi.bval:
            shutil.copy2(dwi.bval, out_bval)
        if dwi.bvec:
            shutil.copy2(dwi.bvec, out_bvec)

        copy_json_with_metadata(dwi.json, out_json)
        try:
            payload = json.loads(out_json.read_text()) if out_json.exists() else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
        payload.update({
            "SusceptibilityDistortionCorrection": "FSL TOPUP (post-TORTOISEV4, Synb0)",
            "TopupApplicationMethod": self.method,
            "TopupReferenceRow": 1,
        })
        out_json.write_text(json.dumps(payload, indent=2) + "\n")

        result = DWIFile(
            entities=entities,
            img=out_img,
            json=out_json,
            bval=out_bval,
            bvec=out_bvec,
            Delta=getattr(dwi, "Delta", None),
            delta=getattr(dwi, "delta", None),
        )
        result.spatial_transform = {
            "type": "susceptibility_distortion_correction",
            "method": "topup",
            "topup_base": str(topup_base),
            "usable_for_gnl_mapping": False,
        }
        context["current_image"] = result
        context["dwi_files"] = [result]
        context["post_tortoise_topup"] = str(topup_base)
        context["spatial_transform"] = result.spatial_transform
        return context


def _read_rows(path: Path) -> np.ndarray:
    rows = np.loadtxt(path, ndmin=2)
    if rows.ndim != 2 or rows.shape[1] != 4:
        raise ProcessingError(f"{path} is not an FSL acquisition-parameter file")
    return rows


def _match_row(row: np.ndarray, datain: np.ndarray) -> int | None:
    """One-based row of ``datain`` with the same PE vector and readout time."""
    for number, candidate in enumerate(datain, start=1):
        if np.allclose(candidate[:3], row[:3]) and np.isclose(candidate[3], row[3], rtol=1e-3, atol=1e-6):
            return number
    return None


def _synb0_acquired_row(datain: np.ndarray) -> int | None:
    """Row of the acquired b0 in a Synb0 TOPUP pair (the zero-readout row is synthetic)."""
    unique = np.unique(datain, axis=0)
    if len(unique) != 2 or not np.allclose(unique[0, :3], unique[1, :3]):
        return None
    acquired = [row for row in unique if row[3] > 0]
    if len(acquired) != 1 or np.count_nonzero(unique[:, 3] == 0) != 1:
        return None
    return _match_row(acquired[0], datain)


class PostMotionTopupStep(BaseProcessingStep):
    """Unwarp a motion/eddy-corrected DWI with the TOPUP field.

    FSL Eddy applies the TOPUP field itself.  ANTs, NiFreeze, SHORELine and
    SHARD do not, so this step applies it to their output with ``applytopup``.
    Each volume uses the TOPUP acquisition row of its own phase encoding:
    from the merged series' ``acqp``/``index`` files when the series mixes
    phase-encoding directions, otherwise from the DWI's BIDS sidecar.
    Volumes are unwarped once per row and written back in acquisition order;
    b-values and (already rotated) b-vectors are unchanged.
    """

    def __init__(self, config, logger=None, provenance=None, *, method: str = "jac"):
        super().__init__(config, logger, provenance)
        self.method = str(method or "jac").lower()
        if self.method != "jac":
            raise ValidationError(
                "Applying TOPUP after motion correction requires distcorr.apply_method 'jac'; "
                "least-squares restoration needs paired blip-up/blip-down volumes"
            )

    def validate_inputs(self, first_arg, **kwargs) -> None:
        _, dwi = self.unpack_input(first_arg)
        if not isinstance(dwi, DWIFile):
            raise ValidationError("PostMotionTopupStep requires a DWIFile")
        for path in (dwi.img, dwi.bval, dwi.bvec):
            if path is None or not Path(path).exists():
                raise ValidationError(f"Missing TOPUP application input: {path}")

    def validate_outputs(self, result) -> None:
        context, current = self.unpack_input(result)
        output = current if context is not None else result
        if not isinstance(output, DWIFile):
            raise ProcessingError("PostMotionTopupStep did not return a DWIFile")
        for path in (output.img, output.bval, output.bvec):
            if path is None or not Path(path).exists():
                raise ProcessingError(f"Missing TOPUP application output: {path}")

    @staticmethod
    def _topup_base(context: dict, dwi: DWIFile) -> Path:
        mapping = context.get("topup_map") or {}
        native = getattr(context.get("native_dwi_for_gnl"), "img", None)
        for key in (dwi.img, str(dwi.img), native, str(native) if native else None):
            if key is not None and mapping.get(key):
                return Path(mapping[key])
        if context.get("topup_base"):
            return Path(context["topup_base"])
        values = {str(value) for value in mapping.values() if value}
        if len(values) == 1:
            return Path(values.pop())
        raise ProcessingError(
            f"No TOPUP result was mapped to {Path(dwi.img).name}; cannot apply the field "
            "after motion correction"
        )

    def _volume_rows(self, context: dict, dwi: DWIFile, n_volumes: int, support_dir: Path) -> np.ndarray:
        """Acquisition row (dx dy dz readout) of every volume."""
        acqp, index = context.get("acqp"), context.get("index")
        if acqp and index and Path(acqp).exists() and Path(index).exists():
            rows = _read_rows(Path(acqp))
            numbers = np.loadtxt(index, dtype=int, ndmin=1).ravel()
            if numbers.size == n_volumes and numbers.min() >= 1 and numbers.max() <= len(rows):
                return rows[numbers - 1]
        for source in (dwi, context.get("native_dwi_for_gnl")):
            json_path = getattr(source, "json", None)
            if json_path is None and not getattr(source, "entities", None):
                continue
            acqp_path, _ = build_acqp_index(
                Path(json_path) if json_path else None, Path(source.img),
                entities=getattr(source, "entities", None), support_dir=support_dir,
            )
            if acqp_path:
                return np.repeat(_read_rows(acqp_path)[:1], n_volumes, axis=0)
        raise ProcessingError(
            f"Cannot determine the phase encoding of {Path(dwi.img).name} to apply TOPUP"
        )

    def run(self, first_arg, output_dir: Path, **kwargs):
        context, dwi = self.unpack_input(first_arg)
        context = context or {}
        topup_base = self._topup_base(context, dwi)
        datain_path = topup_base.with_name(topup_base.name + "_topup_datain.txt")
        if not datain_path.exists():
            raise ProcessingError(f"TOPUP acquisition parameters not found: {datain_path}")
        fieldcoef = topup_base.with_name(topup_base.name + "_fieldcoef.nii.gz")

        step_dir = self.get_step_output_dir(output_dir)
        entities = {**dwi.entities, "desc": "topupcorrected"}
        out_img = step_dir / build_bids_name(entities)
        stem = get_nifti_stem(out_img)
        out_bval, out_bvec, out_json = (step_dir / f"{stem}{ext}" for ext in (".bval", ".bvec", ".json"))
        force = bool(kwargs.get("force", False))

        source = nib.load(str(dwi.img))
        n_volumes = source.shape[3] if len(source.shape) == 4 else 1
        datain = _read_rows(datain_path)
        rows = self._volume_rows(context, dwi, n_volumes, step_dir / "support")
        numbers = []
        for row in rows:
            number = _match_row(row, datain) or _synb0_acquired_row(datain)
            if number is None:
                raise ProcessingError(
                    f"Acquisition row {' '.join(f'{v:g}' for v in row)} of {Path(dwi.img).name} "
                    f"is not in {datain_path.name}"
                )
            numbers.append(number)
        numbers = np.asarray(numbers, dtype=int)

        if force or not outputs_current(
            (out_img, out_bval, out_bvec), (dwi.img, dwi.bval, dwi.bvec, datain_path, fieldcoef)
        ):
            self._apply(dwi, source, numbers, out_img, topup_base, datain_path, step_dir)
            shutil.copy2(dwi.bval, out_bval)
            shutil.copy2(dwi.bvec, out_bvec)
        else:
            self.logger.info("Reusing TOPUP application output %s", out_img.name)

        copy_json_with_metadata(dwi.json, out_json)
        try:
            payload = json.loads(out_json.read_text()) if out_json.exists() else {}
        except (OSError, json.JSONDecodeError):
            payload = {}
        payload.update({
            "SusceptibilityDistortionCorrection": "FSL TOPUP field applied after motion/eddy correction",
            "TopupApplicationMethod": self.method,
            "TopupReferenceRows": sorted({int(n) for n in numbers}),
        })
        out_json.write_text(json.dumps(payload, indent=2) + "\n")

        result = DWIFile(
            entities=entities,
            img=out_img,
            json=out_json,
            bval=out_bval,
            bvec=out_bvec,
            Delta=getattr(dwi, "Delta", None),
            delta=getattr(dwi, "delta", None),
        )
        result.spatial_transform = {
            "type": "susceptibility_distortion_correction",
            "method": "topup",
            "topup_base": str(topup_base),
            "usable_for_gnl_mapping": False,
        }
        context["current_image"] = result
        context["spatial_transform"] = result.spatial_transform
        return context

    def _apply(self, dwi, source, numbers, out_img, topup_base, datain, step_dir) -> None:
        unique = sorted(set(numbers.tolist()))
        if len(unique) == 1:
            fsl.applytopup(dwi, out_img, topup_base=topup_base, datain=datain,
                           in_index=unique[0], method=self.method, force=True)
            return
        data = np.asarray(source.dataobj)
        corrected = None
        work = step_dir / "per_row"
        work.mkdir(parents=True, exist_ok=True)
        for number in unique:
            volumes = np.flatnonzero(numbers == number)
            part_in = work / f"row{number}_in.nii.gz"
            part_out = work / f"row{number}_out.nii.gz"
            nib.save(nib.Nifti1Image(data[..., volumes], source.affine, source.header), str(part_in))
            fsl.applytopup(part_in, part_out, topup_base=topup_base, datain=datain,
                           in_index=number, method=self.method, force=True)
            part = nib.load(str(part_out))
            part_data = np.asarray(part.dataobj, dtype=np.float32)
            if part_data.ndim == 3:
                part_data = part_data[..., None]
            if corrected is None:
                corrected = np.zeros(data.shape, dtype=np.float32)
                header = part.header.copy()
            corrected[..., volumes] = part_data
        header.set_data_dtype(np.float32)
        nib.save(nib.Nifti1Image(corrected, source.affine, header), str(out_img))


__all__ = ["ApplyTopupStep", "PostMotionTopupStep"]
