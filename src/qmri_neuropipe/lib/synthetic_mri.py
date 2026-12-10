"""Synthetic MR images from quantitative maps, as NIfTI volumes.

The signal equations live in :mod:`qmri_neuropipe.lib.synthetic`. This
module loads the maps, checks they share one grid, applies a sequence with
its timing parameters, and returns an image on the maps' grid (same affine)
so it opens in the Workbench viewer like any other volume.

Times (TR, TE, TI) are in the same unit as the T1/T2 maps (normally ms);
flip angles in degrees; b in s/mm² with ADC in mm²/s.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import nibabel as nib
import numpy as np

from .synthetic import (
    synthetic_dwi,
    synthetic_flair,
    synthetic_ir,
    synthetic_mprage,
    synthetic_se,
    synthetic_spgr,
    synthetic_ssfp,
)

# Signal intensity used where no M0 (proton density) map is given.
DEFAULT_M0 = 1000.0
MAP_NAMES = ("t1", "t2", "m0", "adc")
PARAMETER_NAMES = ("tr", "te", "ti", "fa", "bval")
DEFAULT_PARAMETERS = {"tr": 1000.0, "te": 10.0, "ti": 400.0, "fa": 90.0, "bval": 1000.0}


@dataclass(frozen=True)
class Sequence:
    label: str
    maps: tuple[str, ...]        # required maps (M0 is always optional)
    parameters: tuple[str, ...]  # timing parameters the equation uses


SEQUENCES = {
    "se": Sequence("Spin echo (SE)", ("t1", "t2"), ("tr", "te")),
    "spgr": Sequence("Spoiled gradient echo (SPGR / FLASH)", ("t1",), ("tr", "fa")),
    "ir": Sequence("Inversion recovery (IR)", ("t1", "t2"), ("tr", "te", "ti")),
    "flair": Sequence("FLAIR", ("t1", "t2"), ("tr", "te", "ti")),
    "bssfp": Sequence("Balanced SSFP (bSSFP)", ("t1", "t2"), ("tr", "fa")),
    "mprage": Sequence("MPRAGE", ("t1",), ("tr", "ti", "fa")),
    "dwi": Sequence("Diffusion-weighted (DWI)", ("adc",), ("bval",)),
}


def _load(path) -> nib.spatialimages.SpatialImage:
    image = nib.load(str(Path(path).expanduser()))
    if len(image.shape) != 3 and not (len(image.shape) == 4 and image.shape[3] == 1):
        raise ValueError(f"{Path(path).name} must be a 3D map.")
    return image


def synthesize(sequence: str, maps: Mapping[str, Optional[str]], parameters: Mapping[str, float]):
    """Return a float32 NIfTI of ``sequence`` computed from ``maps``.

    ``maps`` holds paths for ``t1``, ``t2``, ``m0`` and ``adc`` (unused ones
    may be empty). Raises ``ValueError`` for an unknown sequence, a missing
    required map, maps on different grids, or a missing parameter.
    """
    if sequence not in SEQUENCES:
        raise ValueError(f"Choose a sequence: {', '.join(SEQUENCES)}.")
    spec = SEQUENCES[sequence]
    missing = [name.upper() for name in spec.maps if not maps.get(name)]
    if missing:
        raise ValueError(f"{spec.label} needs a {' and '.join(missing)} map.")
    values = {}
    for name in spec.parameters:
        value = parameters.get(name)
        if value is None or value == "":
            raise ValueError(f"Enter {name.upper()} for {spec.label}.")
        values[name] = float(value)

    used = [name for name in (*spec.maps, "m0") if maps.get(name)]
    images = {name: _load(maps[name]) for name in used}
    reference = images[spec.maps[0]]
    for name, image in images.items():
        if image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine, atol=1e-3):
            raise ValueError(f"The {name.upper()} map is not on the same grid as the {spec.maps[0].upper()} map.")
    data = {name: np.asanyarray(image.dataobj, dtype=np.float64).reshape(reference.shape[:3])
            for name, image in images.items()}
    m0 = data.get("m0", np.full(reference.shape[:3], DEFAULT_M0))

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if sequence == "se":
            signal = synthetic_se(data["t1"], data["t2"], m0, values["tr"], values["te"])
        elif sequence == "spgr":
            signal = synthetic_spgr(data["t1"], m0, values["tr"], values["fa"])
        elif sequence == "ir":
            signal = synthetic_ir(data["t1"], data["t2"], m0, values["tr"], values["te"], values["ti"])
        elif sequence == "flair":
            signal = synthetic_flair(data["t1"], data["t2"], m0, values["tr"], values["te"], values["ti"])
        elif sequence == "bssfp":
            signal = synthetic_ssfp(data["t1"], data["t2"], m0, values["tr"], values["fa"])
        elif sequence == "mprage":
            signal = synthetic_mprage(data["t1"], m0, values["tr"], values["ti"], values["fa"])
        else:
            signal = synthetic_dwi(data["adc"], m0, values["bval"])
    signal = np.nan_to_num(np.asarray(signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    header = reference.header.copy()
    header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(signal, reference.affine, header=header if isinstance(reference, nib.Nifti1Image) else None)
    image.header["descrip"] = f"qneuro synthetic {sequence}".encode()[:80]
    return image


def output_name(sequence: str, parameters: Mapping[str, float]) -> str:
    """File name such as ``synthetic_se_tr1000_te10.nii.gz``."""
    parts = [f"{name}{float(parameters[name]):g}" for name in SEQUENCES[sequence].parameters]
    return "_".join(["synthetic", sequence, *parts]).replace(".", "p") + ".nii.gz"
