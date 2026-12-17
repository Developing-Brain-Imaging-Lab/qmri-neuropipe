"""Model-based diffusion motion correction: NiFreeze, SHORELine and SHARD.

``motion_correction.method`` values handled here:

- ``nifreeze`` (alias ``niifreeze``): NiFreeze leave-one-volume-out
  prediction with a DIPY model (``auto`` picks DTI, DKI or GQI from the
  shelling scheme) and ANTs registration to the prediction.
- ``shoreline``: the same engine with a 3D-SHORE predictor, as in QSIPrep's
  SHORELine; suited to any q-space sampling, including DSI.
- ``shard``: SHARD slice-to-volume reconstruction (MRtrix3 shard-recon).

NiFreeze and SHORELine keep the acquired series: *b=0* volumes are realigned
to the robust *b=0* reference, diffusion-weighted volumes are realigned by the
model chain, and the corrected volumes are written back in acquisition order
with rotated b-vectors. Each volume is resampled once.
"""

from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from ...core import BaseProcessingStep, ProcessingError, ValidationError
from ...core.caching import outputs_current
from ...core.types import DWIFile
from ...io.bids import build_bids_name
from .ants_motion import _write_sidecar, closest_rotation, normalize_bvec_table
from .b0_reference import load_bvals, select_optimal_b0

NIFREEZE_METHODS = {"nifreeze", "niifreeze"}
SHORELINE_METHODS = {"shoreline"}
SHARD_METHODS = {"shard"}
MODEL_BASED_METHODS = NIFREEZE_METHODS | SHORELINE_METHODS | SHARD_METHODS

FD_HEAD_RADIUS_MM = 50.0


# --------------------------------------------------------------------------
# Pure helpers (unit-tested without NiFreeze or ANTs)
# --------------------------------------------------------------------------
def fsl_flip(affine: np.ndarray) -> np.ndarray:
    """FSL b-vectors flip the first voxel axis when the image determinant is positive."""
    linear = np.asarray(affine, dtype=float)[:3, :3]
    return np.diag([-1.0, 1.0, 1.0]) if np.linalg.det(linear) > 0 else np.eye(3)


def world_rotation_to_fsl(rotation_ras: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Express a RAS (world) rotation in the image's FSL b-vector frame."""
    linear = np.asarray(affine, dtype=float)[:3, :3]
    scales = np.linalg.norm(linear, axis=0)
    if np.any(scales <= 0):
        raise ValidationError("NIfTI affine has a degenerate spatial axis")
    # Orthonormal voxel-to-RAS axes; keep the reflection of LAS-stored images.
    left, _, right_t = np.linalg.svd(linear / scales)
    voxel_to_ras = left @ right_t
    flip = fsl_flip(affine)
    to_fsl = flip @ voxel_to_ras.T
    return closest_rotation(to_fsl @ np.asarray(rotation_ras, dtype=float) @ to_fsl.T)


def gradient_rotation(motion_affine: np.ndarray, image_affine: np.ndarray) -> np.ndarray:
    """FSL-frame rotation that carries a b-vector from the acquired to the corrected volume.

    ``motion_affine`` maps corrected (reference) RAS coordinates to the acquired
    volume, as NiFreeze stores it, so the gradient follows its inverse. Shear and
    scale (eddy-current terms of an affine fit) are removed by polar decomposition.
    """
    linear = np.linalg.inv(np.asarray(motion_affine, dtype=float))[:3, :3]
    return world_rotation_to_fsl(closest_rotation(linear), image_affine)


def rotate_fsl_bvecs(bvecs: np.ndarray, rotations: dict[int, np.ndarray]) -> np.ndarray:
    """Rotate selected columns of a 3xN FSL table; zero and other columns are kept."""
    table, _ = normalize_bvec_table(bvecs)
    result = np.array(table, dtype=float)
    for index, rotation in rotations.items():
        vector = np.asarray(rotation, dtype=float) @ table[:, index]
        norm = np.linalg.norm(vector)
        result[:, index] = vector / norm if norm > 1e-8 else table[:, index]
    return result


def motion_parameters(affines: np.ndarray) -> np.ndarray:
    """Translations (mm) and XYZ Euler rotations (rad) of 4x4 rigid/affine matrices."""
    params = np.zeros((len(affines), 6), dtype=float)
    for index, matrix in enumerate(np.asarray(affines, dtype=float)):
        rotation = closest_rotation(matrix[:3, :3])
        params[index, :3] = matrix[:3, 3]
        params[index, 3] = np.arctan2(rotation[2, 1], rotation[2, 2])
        params[index, 4] = np.arcsin(np.clip(-rotation[2, 0], -1.0, 1.0))
        params[index, 5] = np.arctan2(rotation[1, 0], rotation[0, 0])
    return params


def framewise_displacement(params: np.ndarray, radius: float = FD_HEAD_RADIUS_MM) -> np.ndarray:
    """Power et al. (2012) framewise displacement in acquisition order."""
    params = np.asarray(params, dtype=float)
    if len(params) == 0:
        return np.zeros(0)
    delta = np.abs(np.diff(params, axis=0))
    fd = delta[:, :3].sum(axis=1) + radius * delta[:, 3:].sum(axis=1)
    return np.concatenate([[0.0], fd])


def b0_split(bvals: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Indices of *b=0* and diffusion-weighted volumes."""
    from ...interfaces.nifreeze import NIFREEZE_LOWB_THRESHOLD

    effective = max(float(threshold), NIFREEZE_LOWB_THRESHOLD)
    bvals = np.asarray(bvals, dtype=float).reshape(-1)
    return np.flatnonzero(bvals <= effective), np.flatnonzero(bvals > effective)


def _as_model_list(value) -> list[str]:
    if value is None:
        return ["auto"]
    if isinstance(value, str):
        return [part.strip() for part in value.replace("+", ",").split(",") if part.strip()]
    return [str(part) for part in value]


# --------------------------------------------------------------------------
# NiFreeze / SHORELine step
# --------------------------------------------------------------------------
class NiFreezeMotionCorrectionStep(BaseProcessingStep):
    """Motion and eddy-current correction with NiFreeze (``nifreeze`` or ``shoreline``)."""

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance=None,
        *,
        method: str = "nifreeze",
        options: dict | None = None,
        reference_selection: dict | None = None,
    ):
        super().__init__(config, logger, provenance)
        method = str(method).lower()
        if method not in NIFREEZE_METHODS | SHORELINE_METHODS:
            raise ValueError(f"Unsupported NiFreeze method {method!r}")
        self.method = "shoreline" if method in SHORELINE_METHODS else "nifreeze"
        options = dict(options or {})
        self.reference_selection = dict(reference_selection or {})
        self.b0_threshold = float(
            options.pop("b0_threshold", self.reference_selection.get("b0_threshold", 50.0))
        )
        self.b0_alignment = bool(options.pop("b0_alignment", True))
        self.b0_init = bool(options.pop("b0_init", True))
        self.transform = str(options.pop("transform", "affine")).lower()
        self.strategy = str(options.pop("strategy", "random")).lower()
        self.seed = options.pop("seed", 2021)
        self.interpolation_order = int(options.pop("interpolation_order", 3))
        self.n_jobs = options.pop("n_jobs", None)
        self.mask_mode = str(options.pop("mask", "auto")).lower()
        self.debug = bool(options.pop("debug", False))
        if self.method == "shoreline":
            iterations = int(options.pop("iterations", 2))
            if iterations < 1:
                raise ValueError("shoreline.iterations must be >= 1")
            shore = {
                key: options.pop(key)
                for key in ("radial_order", "zeta", "lambda_n", "lambda_l", "tau")
                if key in options
            }
            self.models = ["shoreline"] * iterations
            self.model_options = {"shoreline": shore}
        else:
            self.models = _as_model_list(options.pop("models", options.pop("model", "auto")))
            self.model_options = dict(options.pop("model_options", {}) or {})
        if options:
            raise ValueError(f"Unknown {self.method} option(s): {sorted(options)}")
        if self.transform not in {"affine", "rigid"}:
            raise ValueError(f"{self.method}.transform must be 'affine' or 'rigid'")
        if self.strategy not in {"random", "linear", "centralsym"}:
            raise ValueError(f"{self.method}.strategy must be random, linear or centralsym")

    @property
    def descriptor(self) -> str:
        return self.method

    def get_step_output_dir(self, output_dir: Path) -> Path:
        path = Path(output_dir) / self.method
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_inputs(self, first_arg, output_dir: Path, **kwargs) -> None:
        _, image = self.unpack_input(first_arg)
        _validate_dwi(image, self.method)

    def validate_outputs(self, result) -> None:
        _validate_result(result, self.method)

    def run(self, first_arg, output_dir: Path, **kwargs):
        from ...interfaces import nifreeze as nf

        context, input_dwi = self.unpack_input(first_arg)
        step_dir = self.get_step_output_dir(output_dir)
        entities = {**input_dwi.entities, "desc": self.descriptor}
        paths = _output_paths(step_dir, entities)
        force = bool(kwargs.get("force", False))
        if not force and outputs_current(
            (paths["img"], paths["bval"], paths["bvec"], paths["motion"]),
            (input_dwi.img, input_dwi.bval, input_dwi.bvec),
        ):
            self.logger.info("Reusing %s output %s", self.method, paths["img"].name)
            return self._return_result(context, _dwi_result(input_dwi, entities, paths), None)

        version = nf.require_nifreeze()
        source = nib.load(str(input_dwi.img))
        data = np.asarray(source.dataobj, dtype=np.float32)
        bvals = load_bvals(Path(input_dwi.bval))
        bvecs, _ = normalize_bvec_table(np.loadtxt(input_dwi.bvec))
        if bvals.size != data.shape[3] or bvecs.shape[1] != data.shape[3]:
            raise ValidationError(
                f"{input_dwi.img.name}: {data.shape[3]} volumes, {bvals.size} b-values, "
                f"{bvecs.shape[1]} b-vectors"
            )
        b0_index, dw_index = b0_split(bvals, self.b0_threshold)
        if dw_index.size < 6:
            raise ValidationError(f"{self.method} needs at least 6 diffusion-weighted volumes")
        models = [nf.auto_model(bvals) if m == "auto" else nf.normalize_model_name(m) for m in self.models]
        nthreads = int(kwargs.get("nthreads", getattr(self.config, "n_cpus", 1)) or 1)
        debug_dir = step_dir / "debug" if self.debug else None

        selection = None
        reference = None
        if b0_index.size:
            selection = select_optimal_b0(
                input_dwi,
                step_dir / "b0_reference",
                threshold=max(self.b0_threshold, nf.NIFREEZE_LOWB_THRESHOLD),
                local_radius=int(self.reference_selection.get("local_radius", 3)),
                preferred_index=self.reference_selection.get("index"),
                force=force,
            )
            reference = np.asarray(nib.load(str(selection.pair_average_image)).dataobj, dtype=np.float32)

        mask = self._mask(context, reference if reference is not None else data[..., dw_index].mean(-1),
                          source.affine, step_dir)
        header = source.header.copy()
        header.set_data_dtype(np.float32)

        corrected = np.empty(data.shape, dtype=np.float32)
        affines = np.repeat(np.eye(4)[None], data.shape[3], axis=0)
        bzero = None
        if b0_index.size:
            b0_volumes = np.moveaxis(data[..., b0_index], -1, 0)
            if self.b0_alignment:
                self.logger.info("Realigning %d b=0 volume(s) to the b=0 reference", b0_index.size)
                b0_result = nf.realign_b0_volumes(
                    b0_volumes, reference, source.affine,
                    header=header, mask=mask, nthreads=nthreads, seed=self.seed,
                    order=self.interpolation_order,
                    debug_dir=None if debug_dir is None else debug_dir / "b0",
                )
                b0_volumes = b0_result.volumes
                affines[b0_index] = b0_result.affines
            corrected[..., b0_index] = np.moveaxis(b0_volumes, 0, -1)
            bzero = np.median(b0_volumes, axis=0) if b0_index.size > 1 else b0_volumes[0]

        self.logger.info(
            "Running %s on %d diffusion-weighted volumes (models: %s, %s registration)",
            self.method, dw_index.size, " -> ".join(models), self.transform,
        )
        dw_result = nf.realign_dwi_volumes(
            np.moveaxis(data[..., dw_index], -1, 0),
            bvecs[:, dw_index].T,
            bvals[dw_index],
            bzero,
            source.affine,
            models=models,
            model_options=self.model_options,
            header=header,
            mask=mask,
            b0_init=self.b0_init,
            transform=self.transform,
            strategy=self.strategy,
            nthreads=nthreads,
            n_jobs=self.n_jobs,
            seed=self.seed,
            order=self.interpolation_order,
            debug_dir=None if debug_dir is None else debug_dir / "dwi",
        )
        corrected[..., dw_index] = np.moveaxis(dw_result.volumes, 0, -1)
        affines[dw_index] = dw_result.affines

        rotations = {
            int(index): gradient_rotation(affines[index], source.affine) for index in dw_index
        }
        rotated = rotate_fsl_bvecs(bvecs, rotations)
        nib.save(nib.Nifti1Image(corrected, source.affine, header), paths["img"])
        np.savetxt(paths["bvec"], rotated, fmt="%.10f")
        paths["bval"].write_text(Path(input_dwi.bval).read_text())
        np.save(paths["affines"], affines)
        summary = _write_motion_table(paths["motion"], affines, bvals)

        result = _dwi_result(input_dwi, entities, paths, json_path=None)
        label = "SHORELine (3D-SHORE LOVO prediction)" if self.method == "shoreline" else "NiFreeze"
        result.json = _write_sidecar(
            input_dwi,
            result,
            {
                "MotionCorrection": f"{label}, NiFreeze {version}",
                "MotionCorrectionModels": (["b0"] if self.b0_init and bzero is not None else []) + models,
                "EddyCurrentCorrection": (
                    "NiFreeze affine registration (linear eddy-current terms)"
                    if self.transform == "affine" else False
                ),
                "SliceToVolumeCorrection": False,
                "B0VolumesRealigned": bool(b0_index.size and self.b0_alignment),
                "MotionCorrectionReferenceVolume": None if selection is None else selection.index,
                "MotionCorrectionReferenceImage": None if selection is None else str(selection.pair_average_image),
                "DiffusionGradientRotation": "polar decomposition of the inverse volume affine",
                "MotionParametersFile": paths["motion"].name,
                "MotionAffinesFile": paths["affines"].name,
                **summary,
            },
        )
        return self._return_result(context, result, selection)

    def _mask(self, context, reference: np.ndarray, affine: np.ndarray, step_dir: Path):
        if self.mask_mode == "none":
            return None
        if context is not None:
            current = context.get("current_mask")
            path = getattr(current, "img", current)
            if path and Path(path).exists():
                mask = np.asarray(nib.load(str(path)).dataobj) > 0
                if mask.shape == reference.shape:
                    return mask
        from dipy.segment.mask import median_otsu

        _, mask = median_otsu(np.asarray(reference, dtype=np.float32), median_radius=2, numpass=1, dilate=2)
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), step_dir / "motion_mask.nii.gz")
        return mask.astype(bool)

    def _return_result(self, context, result: DWIFile, selection=None):
        return _update_context(context, result, selection, method=self.method, slice_to_volume=False)


# --------------------------------------------------------------------------
# SHARD step
# --------------------------------------------------------------------------
class ShardMotionCorrectionStep(BaseProcessingStep):
    """Slice-to-volume motion correction with SHARD (MRtrix3 shard-recon)."""

    def __init__(
        self,
        config,
        logger: logging.Logger | None = None,
        provenance=None,
        *,
        options: dict | None = None,
    ):
        super().__init__(config, logger, provenance)
        self.options = dict(options or {})
        self.mask_mode = str(self.options.pop("mask", "auto")).lower()
        known = {"mb", "slice_order", "lmax", "rlmax", "reg", "zreg", "ssp_width",
                 "drift_filter", "setup", "nonnegative"}
        unknown = set(self.options) - known
        if unknown:
            raise ValueError(f"Unknown shard option(s): {sorted(unknown)}")

    def get_step_output_dir(self, output_dir: Path) -> Path:
        path = Path(output_dir) / "shard"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def validate_inputs(self, first_arg, output_dir: Path, **kwargs) -> None:
        _, image = self.unpack_input(first_arg)
        _validate_dwi(image, "shard")

    def validate_outputs(self, result) -> None:
        _validate_result(result, "shard")

    def run(self, first_arg, output_dir: Path, **kwargs):
        from ...interfaces import shard

        context, input_dwi = self.unpack_input(first_arg)
        step_dir = self.get_step_output_dir(output_dir)
        entities = {**input_dwi.entities, "desc": "shard"}
        paths = _output_paths(step_dir, entities)
        stem = paths["img"].name.split(".nii", 1)[0]
        force = bool(kwargs.get("force", False))
        if not force and outputs_current(
            (paths["img"], paths["bval"], paths["bvec"]),
            (input_dwi.img, input_dwi.bval, input_dwi.bvec),
        ):
            self.logger.info("Reusing SHARD output %s", paths["img"].name)
            return _update_context(
                context, _dwi_result(input_dwi, entities, paths), None,
                method="shard", slice_to_volume=True,
            )

        mask = None
        if self.mask_mode != "none" and context is not None:
            current = context.get("current_mask")
            candidate = getattr(current, "img", current)
            mask = Path(candidate) if candidate and Path(candidate).exists() else None
        sidecar = shard.load_sidecar(input_dwi.json)
        nthreads = int(kwargs.get("nthreads", getattr(self.config, "n_cpus", 1)) or 1)
        outputs = shard.run_shard(
            Path(input_dwi.img), Path(input_dwi.bval), Path(input_dwi.bvec),
            step_dir, stem,
            sidecar=sidecar, mask=mask, options=self.options, nthreads=nthreads,
        )
        result = _dwi_result(input_dwi, entities, paths, json_path=None)
        result.img, result.bval, result.bvec = outputs.dwi, outputs.bval, outputs.bvec
        result.json = _write_sidecar(
            input_dwi,
            result,
            {
                "MotionCorrection": "SHARD slice-to-volume reconstruction (MRtrix3 shard-recon)",
                "SliceToVolumeCorrection": True,
                "EddyCurrentCorrection": False,
                "SHARDCoefficientsFile": outputs.sh_coefficients.name,
                "SHARDMotionFile": outputs.motion.name,
                "SHARDSliceWeightsFile": outputs.slice_weights.name,
                "DiffusionGradientRotation": "not needed; signal resampled on the acquired scheme",
            },
        )
        return _update_context(context, result, None, method="shard", slice_to_volume=True)


# --------------------------------------------------------------------------
# Shared plumbing
# --------------------------------------------------------------------------
def _validate_dwi(image, label: str) -> None:
    if not isinstance(image, DWIFile):
        raise ValidationError(f"{label} motion correction requires a DWIFile")
    for path in (image.img, image.bval, image.bvec):
        if not path or not Path(path).exists():
            raise ValidationError(f"Missing {label} motion correction input: {path}")
    shape = nib.load(str(image.img)).shape
    if len(shape) != 4:
        raise ValidationError(f"{label} motion correction requires 4D data, got {shape}")


def _validate_result(result, label: str) -> None:
    image = result.get("current_image") if isinstance(result, dict) else result
    if not isinstance(image, DWIFile):
        raise ProcessingError(f"{label} motion correction did not return a DWIFile")
    for path in (image.img, image.bval, image.bvec):
        if not path or not Path(path).exists():
            raise ProcessingError(f"Missing {label} motion correction output: {path}")


def _output_paths(step_dir: Path, entities: dict) -> dict[str, Path]:
    img = step_dir / build_bids_name(entities)
    base = Path(str(img).split(".nii", 1)[0])
    return {
        "img": img,
        "bval": Path(f"{base}.bval"),
        "bvec": Path(f"{base}.bvec"),
        "json": Path(f"{base}.json"),
        "motion": Path(f"{base}_motion.tsv"),
        "affines": Path(f"{base}_motion-affines.npy"),
    }


def _dwi_result(input_dwi: DWIFile, entities: dict, paths: dict, json_path=...) -> DWIFile:
    if json_path is ...:
        json_path = paths["json"] if paths["json"].exists() else input_dwi.json
    return DWIFile(
        entities=entities,
        img=paths["img"],
        json=json_path,
        bval=paths["bval"],
        bvec=paths["bvec"],
        Delta=getattr(input_dwi, "Delta", None),
        delta=getattr(input_dwi, "delta", None),
    )


def _write_motion_table(path: Path, affines: np.ndarray, bvals: np.ndarray) -> dict:
    params = motion_parameters(affines)
    fd = framewise_displacement(params)
    header = "volume\tbval\ttrans_x\ttrans_y\ttrans_z\trot_x\trot_y\trot_z\tframewise_displacement"
    rows = [header]
    for index, (row, value) in enumerate(zip(params, fd, strict=True)):
        rows.append("\t".join([str(index), f"{bvals[index]:g}", *(f"{v:.6f}" for v in row), f"{value:.6f}"]))
    Path(path).write_text("\n".join(rows) + "\n")
    displacement = np.abs(params[:, :3]).sum(axis=1) + FD_HEAD_RADIUS_MM * np.abs(params[:, 3:]).sum(axis=1)
    return {
        "MeanFramewiseDisplacement": float(fd[1:].mean()) if fd.size > 1 else 0.0,
        "MaxFramewiseDisplacement": float(fd.max()) if fd.size else 0.0,
        "MeanAbsoluteDisplacement": float(displacement.mean()) if displacement.size else 0.0,
    }


def _update_context(context, result: DWIFile, selection, *, method: str, slice_to_volume: bool):
    if context is None:
        return result
    context["current_image"] = result
    context.setdefault("preprocessed_dwis", []).append(result)
    if selection is not None:
        context["b0_reference_selection"] = selection
        context["motion_reference"] = selection.pair_average_image
    context["spatial_transform"] = {
        "type": "motion_eddy_correction",
        "method": method,
        "slice_to_volume": slice_to_volume,
        "usable_for_gnl_mapping": False,
    }
    return context


# Backward-compatible name used by older imports.
NiiFreezeStep = NiFreezeMotionCorrectionStep

__all__ = [
    "MODEL_BASED_METHODS",
    "NIFREEZE_METHODS",
    "NiFreezeMotionCorrectionStep",
    "NiiFreezeStep",
    "SHARD_METHODS",
    "SHORELINE_METHODS",
    "ShardMotionCorrectionStep",
    "b0_split",
    "framewise_displacement",
    "gradient_rotation",
    "motion_parameters",
    "rotate_fsl_bvecs",
    "world_rotation_to_fsl",
]
