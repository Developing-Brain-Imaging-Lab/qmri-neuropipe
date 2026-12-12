"""Choose the images FSL TOPUP estimates the susceptibility field from.

``dmri.preprocessing.distcorr.topup_inputs`` selects one of four modes. They
only change a group that has a target DWI *and* dedicated reverse-PE images
(``fmap/*_epi`` files, or a DWI series linked as a field source). Any other
group runs as ``all``.

``all`` (default)
    Every b=0 volume in the group: the target DWI b=0s first, then the
    dedicated images. This is the original behaviour.
``fmap_only``
    Only the dedicated images, same-PE volumes first. Matches MRtrix3
    ``dwifslpreproc -rpe_pair``. The field is in the space of the first
    fieldmap volume, so head motion between the fieldmap and DWI scans is not
    corrected.
``fmap_align_b0``
    The dedicated images with the first DWI b=0 put first, so the field lines
    up with the DWI. When the fieldmap volumes are balanced across
    phase-encoding directions, the DWI b=0 replaces the first fieldmap volume
    that shares its phase encoding; otherwise it is added in front. Matches
    MRtrix3 ``dwifslpreproc -align_seepi``.
``fmap_register``
    The dedicated images only, rigidly aligned to the DWI. The first fieldmap
    volume with the DWI's phase encoding is registered (FLIRT, 6 DOF) to the
    first DWI b=0. The same transform is applied to every fieldmap volume,
    resampling it onto the DWI grid. TOPUP runs on the aligned volumes with
    the registered volume first, so the field is in DWI space and Eddy uses
    ``--topup`` unchanged.

"First DWI b=0" is the first b=0 of the first target DWI, the same volume that
leads the TOPUP input in ``all`` mode.
"""

from __future__ import annotations

import json
import logging
import math
import shlex
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from ...core.types import DWIFile
from ...core.utils import get_nifti_stem
from ...interfaces import fsl
from ...io.dmri.bids import (
    infer_fsl_phase_encoding_direction,
    phase_encoding_direction_to_vector,
)

TOPUP_INPUT_MODES = ("all", "fmap_only", "fmap_align_b0", "fmap_register")
"""Accepted values of ``dmri.preprocessing.distcorr.topup_inputs``."""

B0_THRESHOLD = 50
"""b-value below which a volume counts as b=0 (same as ``fsl.topup``)."""

DEFAULT_FMAP_REGISTRATION = {"cost": "corratio", "interp": "spline"}
"""Defaults for ``dmri.preprocessing.distcorr.fmap_registration``."""

_CONTRAST_KEYS = ("EchoTime", "RepetitionTime", "FlipAngle")
_LINK_KEYS = ("IntendedFor", "B0FieldIdentifier", "B0FieldSource")

logger = logging.getLogger(__name__)


def resolve_topup_input_mode(distcorr_cfg: Mapping[str, Any] | None) -> str:
    """Return the validated ``topup_inputs`` mode (``all`` when unset)."""
    value = (distcorr_cfg or {}).get("topup_inputs")
    mode = "all" if value is None else str(value).strip().lower()
    if mode not in TOPUP_INPUT_MODES:
        raise ValueError(
            "dmri.preprocessing.distcorr.topup_inputs must be one of "
            f"{', '.join(TOPUP_INPUT_MODES)}; got {value!r}."
        )
    return mode


def prepare_topup_inputs(
    inputs: Iterable[DWIFile],
    corrected: Iterable[Any],
    mode: str,
    work_dir: Path,
    *,
    registration: Mapping[str, Any] | None = None,
    log: logging.Logger | None = None,
) -> list[DWIFile]:
    """Build the TOPUP input list for one group.

    Args:
        inputs: The group's ``inputs`` (target DWI first, then field sources).
        corrected: Images corrected with this field: the group's targets plus
            any DWI merged into them (``DWIFile`` objects or paths).
        mode: A value from :data:`TOPUP_INPUT_MODES`.
        work_dir: Directory for the extracted and aligned b=0 volumes.
        registration: ``fmap_registration`` options (``cost``, ``interp``).
        log: Logger for warnings and the input summary.

    Returns:
        The images to pass to :func:`qmri_neuropipe.interfaces.fsl.topup`.
        ``inputs`` unchanged for ``all`` and for groups the mode cannot apply to.
    """
    log = log or logger
    inputs = list(inputs)
    if mode == "all":
        return inputs
    if mode not in TOPUP_INPUT_MODES:
        raise ValueError(f"Unknown topup_inputs mode: {mode!r}")

    corrected_paths = {_image_path(item) for item in corrected}
    reference = next((item for item in inputs if Path(item.img) in corrected_paths), None)
    dedicated = [item for item in inputs if Path(item.img) not in corrected_paths]
    if reference is None or not dedicated:
        log.info(
            "topup_inputs=%s applies only to a target DWI with dedicated reverse-PE "
            "images; using all inputs for this group.", mode,
        )
        return inputs

    dwi_ped = infer_fsl_phase_encoding_direction(reference)
    if dwi_ped is None:
        raise ValueError(
            f"Cannot resolve the phase-encoding direction of {Path(reference.img).name}. "
            "Add PhaseEncodingDirection to its JSON sidecar."
        )

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    volumes = [
        volume
        for index, item in enumerate(dedicated)
        for volume in _b0_volumes(item, work_dir, f"fmap{index}", log)
    ]
    if not volumes:
        raise ValueError(
            f"topup_inputs={mode}: the dedicated reverse-PE images contain no b=0 volumes."
        )
    peds = [infer_fsl_phase_encoding_direction(volume) for volume in volumes]
    # Same phase encoding as the DWI first; otherwise keep acquisition order.
    order = sorted(range(len(volumes)), key=lambda index: peds[index] != dwi_ped)
    volumes = [volumes[index] for index in order]
    peds = [peds[index] for index in order]

    if mode == "fmap_only":
        log.warning(
            "topup_inputs=fmap_only: TOPUP uses only the dedicated fieldmap images. "
            "Head motion between the fieldmap and DWI scans is not corrected; "
            "fmap_align_b0 or fmap_register keep the field aligned to the DWI."
        )
        result = volumes
    else:
        first_b0 = _first_b0(reference, work_dir)
        _warn_on_contrast_mismatch(reference, dedicated, log)
        if mode == "fmap_align_b0":
            result = _align_with_dwi_b0(volumes, peds, first_b0, log)
        else:
            if peds[0] != dwi_ped:
                raise ValueError(
                    "topup_inputs=fmap_register needs a fieldmap volume with the DWI's "
                    f"phase encoding ({dwi_ped}); found only {sorted(set(peds))}. "
                    "Use topup_inputs: fmap_align_b0 instead."
                )
            result = _register_to_dwi_b0(volumes, first_b0, work_dir, registration, log)

    _require_opposite_phase_encoding(result, dwi_ped, mode)
    log.info(
        "TOPUP inputs (topup_inputs=%s): %s",
        mode, ", ".join(Path(item.img).name for item in result),
    )
    return result


def _image_path(item: Any) -> Path:
    return Path(item.img) if hasattr(item, "img") else Path(item)


def _read_metadata(sidecar: Path | None) -> dict[str, Any]:
    if not sidecar or not Path(sidecar).is_file():
        return {}
    try:
        data = json.loads(Path(sidecar).read_text())
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _load_bvals(item: DWIFile) -> np.ndarray | None:
    bval = getattr(item, "bval", None)
    if not bval or not Path(bval).is_file():
        return None
    try:
        return np.atleast_1d(np.loadtxt(bval))
    except (OSError, ValueError):
        return None


def _b0_indices(item: DWIFile, n_volumes: int) -> np.ndarray | None:
    """b=0 volume indices, or None when the image has no usable b-values."""
    bvals = _load_bvals(item)
    if bvals is None:
        if item.entities.get("suffix") == "epi":
            return np.arange(n_volumes)
        return None
    if bvals.size != n_volumes:
        raise ValueError(
            f"{Path(item.img).name} has {n_volumes} volumes but {bvals.size} b-values."
        )
    return np.where(bvals < B0_THRESHOLD)[0]


def _derived_sidecar(source: DWIFile, source_shape: tuple[int, ...], destination: Path) -> Path:
    """Copy the source sidecar, fixing PhaseEncodingDirection and TotalReadoutTime.

    The readout time is written explicitly so it does not change when a volume
    is resampled onto a grid with a different matrix size.
    """
    metadata = _read_metadata(source.json)
    ped = infer_fsl_phase_encoding_direction(source)
    if ped is None:
        raise ValueError(
            f"Cannot resolve the phase-encoding direction of {Path(source.img).name}. "
            "Add PhaseEncodingDirection to its JSON sidecar."
        )
    metadata["PhaseEncodingDirection"] = ped
    if metadata.get("TotalReadoutTime") is None and metadata.get("EffectiveEchoSpacing") is not None:
        axis = "ijk".index(ped[0])
        metadata["TotalReadoutTime"] = float(metadata["EffectiveEchoSpacing"]) * (source_shape[axis] - 1)
    for key in _LINK_KEYS:
        metadata.pop(key, None)
    sidecar = destination.parent / f"{get_nifti_stem(destination)}.json"
    sidecar.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return sidecar


def _save_volume(volume: np.ndarray, image: nib.Nifti1Image, destination: Path) -> None:
    header = image.header.copy()
    header.set_data_dtype(np.float32)
    nib.save(nib.Nifti1Image(np.asarray(volume, dtype=np.float32), image.affine, header), str(destination))


def _b0_volumes(item: DWIFile, work_dir: Path, label: str, log: logging.Logger) -> list[DWIFile]:
    """Write each b=0 volume of a field-source image as a 3D ``epi`` image."""
    image = nib.load(str(item.img))
    n_volumes = image.shape[3] if image.ndim == 4 else 1
    indices = _b0_indices(item, n_volumes)
    if indices is None:
        log.warning("Skipping %s for TOPUP: it has no b-values.", Path(item.img).name)
        return []
    stem = get_nifti_stem(Path(item.img))
    entities = {**item.entities, "suffix": "epi"}
    volumes = []
    for index in indices:
        data = np.asanyarray(image.dataobj[..., int(index)] if image.ndim == 4 else image.dataobj)
        destination = work_dir / f"{label}_{stem}_vol-{int(index):03d}.nii.gz"
        _save_volume(data, image, destination)
        sidecar = _derived_sidecar(item, image.shape, destination)
        volumes.append(DWIFile(entities=dict(entities), img=destination, json=sidecar))
    return volumes


def _first_b0(reference: DWIFile, work_dir: Path) -> DWIFile:
    """Write the first b=0 volume of the target DWI as a 3D ``epi`` image."""
    image = nib.load(str(reference.img))
    n_volumes = image.shape[3] if image.ndim == 4 else 1
    indices = _b0_indices(reference, n_volumes)
    if indices is None or not len(indices):
        raise ValueError(
            f"{Path(reference.img).name} has no b=0 volume to align the TOPUP field to."
        )
    index = int(indices[0])
    data = np.asanyarray(image.dataobj[..., index] if image.ndim == 4 else image.dataobj)
    destination = work_dir / f"dwi_{get_nifti_stem(Path(reference.img))}_vol-{index:03d}.nii.gz"
    _save_volume(data, image, destination)
    sidecar = _derived_sidecar(reference, image.shape, destination)
    return DWIFile(entities={**reference.entities, "suffix": "epi"}, img=destination, json=sidecar)


def _warn_on_contrast_mismatch(reference: DWIFile, dedicated: list[DWIFile], log: logging.Logger) -> None:
    dwi_meta = _read_metadata(reference.json)
    for item in dedicated:
        meta = _read_metadata(item.json)
        for key in _CONTRAST_KEYS:
            a, b = dwi_meta.get(key), meta.get(key)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not math.isclose(
                float(a), float(b), rel_tol=1e-3, abs_tol=1e-6
            ):
                log.warning(
                    "%s differs between %s (%s) and %s (%s); the DWI b=0 and the fieldmap "
                    "may not have the same contrast.",
                    key, Path(reference.img).name, a, Path(item.img).name, b,
                )


def _align_with_dwi_b0(
    volumes: list[DWIFile], peds: list[str], first_b0: DWIFile, log: logging.Logger,
) -> list[DWIFile]:
    """MRtrix3 ``-align_seepi``: replace the first same-PE volume, or prepend."""
    total = np.sum([phase_encoding_direction_to_vector(ped) for ped in peds], axis=0)
    dwi_ped = infer_fsl_phase_encoding_direction(first_b0)
    if np.allclose(total, 0) and peds[0] == dwi_ped:
        log.info(
            "topup_inputs=fmap_align_b0: the first DWI b=0 replaces %s.",
            Path(volumes[0].img).name,
        )
        return [first_b0, *volumes[1:]]
    result = [first_b0, *volumes]
    total = total + phase_encoding_direction_to_vector(dwi_ped)
    if np.allclose(total, 0):
        log.info("topup_inputs=fmap_align_b0: the first DWI b=0 is added in front of the fieldmap.")
    else:
        log.warning(
            "topup_inputs=fmap_align_b0: the first DWI b=0 is added in front of the fieldmap, "
            "and the TOPUP inputs are not balanced across phase-encoding directions."
        )
    return result


def _clamp_nonnegative(path: Path) -> None:
    image = nib.load(str(path))
    data = np.asanyarray(image.dataobj, dtype=np.float32)
    if np.any(data < 0):
        _save_volume(np.clip(data, 0, None), image, path)


def _register_to_dwi_b0(
    volumes: list[DWIFile],
    first_b0: DWIFile,
    work_dir: Path,
    registration: Mapping[str, Any] | None,
    log: logging.Logger,
) -> list[DWIFile]:
    """Rigidly align the fieldmap volumes to the first DWI b=0, on the DWI grid."""
    options = {**DEFAULT_FMAP_REGISTRATION, **(registration or {})}
    matrix = work_dir / "fmap_to_dwi_b0.mat"
    log.info(
        "topup_inputs=fmap_register: registering %s to the first DWI b=0 (FLIRT, 6 DOF, cost=%s).",
        Path(volumes[0].img).name, options["cost"],
    )
    fsl.flirt(
        volumes[0], first_b0, work_dir / "fmap_to_dwi_b0_check.nii.gz",
        omat=matrix, dof=6, cost=str(options["cost"]), force=True,
    )
    apply_args = f"-applyxfm -init {shlex.quote(str(matrix))} -interp {shlex.quote(str(options['interp']))}"
    aligned = []
    for volume in volumes:
        destination = work_dir / f"{get_nifti_stem(Path(volume.img))}_space-dwi.nii.gz"
        fsl.flirt(volume, first_b0, destination, extra_args=apply_args, force=True)
        _clamp_nonnegative(destination)
        sidecar = destination.parent / f"{get_nifti_stem(destination)}.json"
        sidecar.write_text(Path(volume.json).read_text(encoding="utf-8"), encoding="utf-8")
        aligned.append(DWIFile(entities=dict(volume.entities), img=destination, json=sidecar))
    return aligned


def _require_opposite_phase_encoding(volumes: list[DWIFile], dwi_ped: str, mode: str) -> None:
    peds = {infer_fsl_phase_encoding_direction(volume) for volume in volumes}
    axis = dwi_ped[0]
    if not {axis, f"{axis}-"} <= peds:
        raise ValueError(
            f"topup_inputs={mode}: TOPUP needs b=0 volumes with opposite phase encoding "
            f"along {axis}; the selected inputs have {sorted(peds)}."
        )
