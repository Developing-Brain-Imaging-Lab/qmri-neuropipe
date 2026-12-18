"""SHARD slice-to-volume motion correction (MRtrix3 ``shard-recon`` module).

SHARD (Christiaens et al., 2021, *NeuroImage* 225:117437) reconstructs a
motion-free multi-shell spherical-harmonic representation from scattered
slices, estimating rigid motion per slice (or multiband excitation) and
down-weighting outlier slices. ``dwimotioncorrect`` writes that representation;
``mssh2amp`` samples it back on the acquired gradient table, which yields a
corrected series that keeps the acquired b-vectors.

Requires the ``shard-recon`` module built against MRtrix 3.0.5
(https://github.com/dchristiaens/shard-recon) with its ``bin`` on ``PATH``.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mrtrix import _run_mrtrix

logger = logging.getLogger(__name__)

SHARD_COMMANDS = ("dwimotioncorrect", "mssh2amp", "mrconvert", "mrinfo")


@dataclass(frozen=True)
class ShardOutputs:
    dwi: Path
    bval: Path
    bvec: Path
    sh_coefficients: Path
    motion: Path
    slice_weights: Path


def missing_shard_commands() -> list[str]:
    """Commands SHARD needs that are not on ``PATH``."""
    return [name for name in SHARD_COMMANDS if shutil.which(name) is None]


def multiband_factor(sidecar: dict | None, n_slices: int) -> int:
    """Multiband factor from BIDS metadata (1 when it cannot be derived)."""
    sidecar = sidecar or {}
    factor = sidecar.get("MultibandAccelerationFactor")
    if factor:
        return max(int(factor), 1)
    timing = sidecar.get("SliceTiming")
    if timing and len(timing) == n_slices:
        unique_times = np.unique(np.round(np.asarray(timing, dtype=float), 4)).size
        if unique_times and n_slices % unique_times == 0:
            return max(n_slices // unique_times, 1)
    return 1


def check_slice_axis(sidecar: dict | None) -> None:
    """SHARD assumes slices along the third voxel axis."""
    direction = str((sidecar or {}).get("SliceEncodingDirection", "k")).rstrip("-")
    if direction != "k":
        raise ValueError(
            f"SHARD needs slices along the third image axis; SliceEncodingDirection is "
            f"{direction!r}. Disable reorientation before motion correction or use another method."
        )


def build_dwimotioncorrect_command(
    input_mif: Path,
    output_mif: Path,
    *,
    mask: Path | None = None,
    multiband: int = 1,
    slice_order: str | None = None,
    lmax: str | None = None,
    rlmax: str | None = None,
    reg: float | None = None,
    zreg: float | None = None,
    ssp_width: float | None = None,
    drift_filter: bool = False,
    setup: Path | None = None,
    export_motion: Path | None = None,
    export_weights: Path | None = None,
    scratch: Path | None = None,
    nthreads: int = 1,
) -> list[str]:
    """``dwimotioncorrect`` argument list (gradient table embedded in ``input_mif``)."""
    parts: list[str] = ["dwimotioncorrect", str(input_mif), str(output_mif)]
    if mask is not None:
        parts += ["-mask", str(mask)]
    parts += ["-mb", str(int(multiband))]
    optional = {
        "-sorder": slice_order,
        "-lmax": lmax,
        "-rlmax": rlmax,
        "-reg": reg,
        "-zreg": zreg,
        "-sspwidth": ssp_width,
        "-setup": setup,
        "-export_motion": export_motion,
        "-export_weights": export_weights,
        "-scratch": scratch,
    }
    for flag, value in optional.items():
        if value is not None:
            parts += [flag, _csv(value) if flag in {"-lmax", "-rlmax", "-sorder"} else str(value)]
    if drift_filter:
        parts.append("-driftfilter")
    parts += ["-nthreads", str(int(nthreads)), "-force"]
    return parts


def _csv(value) -> str:
    if isinstance(value, (list, tuple)):
        return ",".join(str(int(item)) for item in value)
    return str(value)


def run_shard(
    dwi: Path,
    bval: Path,
    bvec: Path,
    out_dir: Path,
    out_stem: str,
    *,
    sidecar: dict | None = None,
    mask: Path | None = None,
    options: dict | None = None,
    nthreads: int = 1,
) -> ShardOutputs:
    """Run SHARD and return a corrected NIfTI series with FSL gradients.

    ``options`` keys: ``mb`` (``auto`` or int), ``slice_order``, ``lmax``,
    ``rlmax``, ``reg``, ``zreg``, ``ssp_width``, ``drift_filter``, ``setup``,
    ``nonnegative`` (default true).
    """
    missing = missing_shard_commands()
    if missing:
        raise RuntimeError(
            "SHARD requires the MRtrix3 shard-recon module on PATH; missing: "
            + ", ".join(missing)
            + ". See https://github.com/dchristiaens/shard-recon"
        )
    options = dict(options or {})
    check_slice_axis(sidecar)
    out_dir = Path(out_dir)
    work = out_dir / "work"
    work.mkdir(parents=True, exist_ok=True)

    import nibabel as nib

    n_slices = int(nib.load(str(dwi)).shape[2])
    mb_option = options.get("mb", "auto")
    multiband = (
        multiband_factor(sidecar, n_slices) if mb_option in (None, "auto") else int(mb_option)
    )

    input_mif = work / "in.mif"
    _run_mrtrix(
        ["mrconvert", str(dwi), str(input_mif), "-fslgrad", str(bvec), str(bval), "-force"],
        label="SHARD: import DWI",
        n_threads=nthreads,
    )
    mask_mif = None
    if mask is not None:
        mask_mif = work / "mask.mif"
        _run_mrtrix(
            ["mrconvert", str(mask), str(mask_mif), "-datatype", "bit", "-force"],
            label="SHARD: import mask",
        )

    coefficients = out_dir / f"{out_stem}_shard-sh.mif"
    motion = out_dir / f"{out_stem}_shard-motion.txt"
    weights = out_dir / f"{out_stem}_shard-sliceweights.txt"
    command = build_dwimotioncorrect_command(
        input_mif,
        coefficients,
        mask=mask_mif,
        multiband=multiband,
        slice_order=options.get("slice_order"),
        lmax=options.get("lmax"),
        rlmax=options.get("rlmax"),
        reg=options.get("reg"),
        zreg=options.get("zreg"),
        ssp_width=options.get("ssp_width"),
        drift_filter=bool(options.get("drift_filter", False)),
        setup=Path(options["setup"]) if options.get("setup") else None,
        export_motion=motion,
        export_weights=weights,
        scratch=work / "scratch",
        nthreads=nthreads,
    )
    _run_mrtrix(command, label="SHARD: dwimotioncorrect", script=True, n_threads=nthreads)

    grad_table = work / "grad.b"
    _run_mrtrix(
        ["mrinfo", str(input_mif), "-export_grad_mrtrix", str(grad_table), "-force"],
        label="SHARD: export gradients",
    )
    amplitudes = work / "amplitudes.mif"
    sample = ["mssh2amp", str(coefficients), str(grad_table), str(amplitudes)]
    if options.get("nonnegative", True):
        sample.append("-nonnegative")
    _run_mrtrix([*sample, "-force"], label="SHARD: sample corrected series", n_threads=nthreads)

    out_dwi = out_dir / f"{out_stem}.nii.gz"
    _run_mrtrix(
        [
            "mrconvert", str(amplitudes), str(out_dwi),
            "-strides", str(input_mif), "-datatype", "float32", "-force",
        ],
        label="SHARD: export NIfTI",
    )
    # The series is reconstructed in the image frame and sampled on the
    # acquired scheme, so the acquired FSL gradients stay valid.
    out_bval = out_dir / f"{out_stem}.bval"
    out_bvec = out_dir / f"{out_stem}.bvec"
    shutil.copyfile(bval, out_bval)
    shutil.copyfile(bvec, out_bvec)
    return ShardOutputs(out_dwi, out_bval, out_bvec, coefficients, motion, weights)


def load_sidecar(path: Path | None) -> dict:
    if not path or not Path(path).exists():
        return {}
    try:
        return json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return {}


__all__ = [
    "SHARD_COMMANDS",
    "ShardOutputs",
    "build_dwimotioncorrect_command",
    "check_slice_axis",
    "load_sidecar",
    "missing_shard_commands",
    "multiband_factor",
    "run_shard",
]
