"""Synthetic MR images from quantitative maps, as NIfTI volumes.

The signal equations live in :mod:`qmri_neuropipe.lib.synthetic`. This
module loads the maps, checks they share one grid, applies a sequence with
its timing parameters, and returns an image on the maps' grid (same affine)
so it opens in the Workbench viewer like any other volume.

Times (TR, TE, TI, echo spacing) are in ms; flip angles in degrees; b in
s/mm². T1/T2 maps may be in ms or s and ADC maps in mm²/s or 10⁻³ mm²/s
(µm²/ms): ``units="auto"`` picks from the map values, and the result says
which it used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

import nibabel as nib
import numpy as np

from .viewer_cache import budget_cache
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
PARAMETER_NAMES = ("tr", "te", "ti", "fa", "esp", "nread", "bval")


@dataclass(frozen=True)
class Sequence:
    label: str
    maps: tuple[str, ...]             # required maps
    parameters: tuple[str, ...]       # timing parameters the equation uses
    defaults: dict                    # typical 3 T values, filled in when the sequence is chosen
    optional: tuple[str, ...] = ()    # used when given (M0 is always optional)


SEQUENCES = {
    "se": Sequence("Spin echo (SE)", ("t1", "t2"), ("tr", "te"), {"tr": 500, "te": 15}),
    "spgr": Sequence("Spoiled gradient echo (SPGR / FLASH)", ("t1",), ("tr", "fa"), {"tr": 20, "fa": 25}),
    "ir": Sequence("Inversion recovery (IR)", ("t1",), ("tr", "te", "ti"), {"tr": 5000, "te": 10, "ti": 700},
                   optional=("t2",)),
    "flair": Sequence("FLAIR", ("t1", "t2"), ("tr", "te", "ti"), {"tr": 9000, "te": 100, "ti": 2500}),
    "bssfp": Sequence("Balanced SSFP (bSSFP)", ("t1", "t2"), ("tr", "fa"), {"tr": 5, "fa": 50}),
    "mprage": Sequence("MPRAGE", ("t1",), ("tr", "ti", "fa", "esp", "nread"),
                       {"tr": 2300, "ti": 900, "fa": 9, "esp": 7, "nread": 176}),
    "dwi": Sequence("Diffusion-weighted (DWI)", ("adc",), ("bval",), {"bval": 1000}),
}
# Values shown before any sequence-specific defaults apply.
DEFAULT_PARAMETERS = {"tr": 500.0, "te": 15.0, "ti": 900.0, "fa": 9.0, "esp": 7.0, "nread": 176, "bval": 1000.0}
UNITS = ("auto", "ms", "s")


def _time_scale(values, units):
    """Factor converting T1/T2 values to ms, and the unit used."""
    if units == "ms":
        return 1.0, "ms"
    if units == "s":
        return 1000.0, "s"
    positive = values[np.isfinite(values) & (values > 0)]
    # Brain T1/T2 are tens to thousands of ms, or well under 20 s.
    if positive.size and float(np.median(positive)) < 20:
        return 1000.0, "s"
    return 1.0, "ms"


def _adc_scale(values):
    """Factor converting ADC to mm²/s: maps in 10⁻³ mm²/s (e.g. 0.8) are rescaled."""
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size and float(np.median(positive)) > 0.05:
        return 1e-3, "10⁻³ mm²/s"
    return 1.0, "mm²/s"


def _load(path) -> nib.spatialimages.SpatialImage:
    image = nib.load(str(Path(path).expanduser()))
    if len(image.shape) != 3 and not (len(image.shape) == 4 and image.shape[3] == 1):
        raise ValueError(f"{Path(path).name} must be a 3D map.")
    return image


@dataclass(frozen=True)
class LoadedMaps:
    """Maps on one grid, scaled to ms (T1/T2) and mm²/s (ADC)."""

    data: dict            # name -> float64 array (3D)
    reference: object     # nibabel image whose grid the maps share
    notes: tuple          # sentences on the units used

    @property
    def shape(self):
        return self.reference.shape[:3]


def _check_request(sequence, maps, parameters, units):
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
    if units not in UNITS:
        raise ValueError(f"Map time unit must be one of {', '.join(UNITS)}.")
    return spec, values


def _file_key(path):
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return str(resolved), stat.st_mtime_ns, stat.st_size


@budget_cache(maxsize=4)
def _load_maps_cached(entries, first, units):
    images = {name: _load(key[0]) for name, key in entries}
    reference = images[first]
    for name, image in images.items():
        if image.shape[:3] != reference.shape[:3] or not np.allclose(image.affine, reference.affine, atol=1e-3):
            raise ValueError(f"The {name.upper()} map is not on the same grid as the {first.upper()} map.")
    data = {name: np.asanyarray(image.dataobj, dtype=np.float64).reshape(reference.shape[:3])
            for name, image in images.items()}
    notes = []
    times = [name for name in ("t1", "t2") if name in data]
    if times:
        scale, unit = _time_scale(data[times[0]], units)
        for name in times:
            data[name] = data[name] * scale
        notes.append(f"T1/T2 read in {unit}" + (" (converted to ms)." if scale != 1 else "."))
    if "adc" in data:
        scale, unit = _adc_scale(data["adc"])
        data["adc"] = data["adc"] * scale
        notes.append(f"ADC read in {unit}" + (" (converted to mm²/s)." if scale != 1 else "."))
    # Returned as a tuple so the memory-capped cache can count the arrays.
    return tuple(data.items()), reference, tuple(notes)


def load_maps(sequence: str, maps: Mapping[str, Optional[str]], units: str = "auto") -> LoadedMaps:
    """Load the maps ``sequence`` uses (required, optional given ones, and M0 if given).

    Loads are cached by file path, modification time and size.
    """
    spec = SEQUENCES[sequence]
    used = [name for name in (*spec.maps, *spec.optional, "m0") if maps.get(name)]
    entries = tuple((name, _file_key(maps[name])) for name in used)
    items, reference, notes = _load_maps_cached(entries, spec.maps[0], units)
    return LoadedMaps(dict(items), reference, notes)


def compute_signal(sequence: str, data: Mapping[str, np.ndarray], values: Mapping[str, float]) -> np.ndarray:
    """Apply the signal equation to map arrays of any (matching) shape."""
    shape = next(iter(data.values())).shape
    m0 = data.get("m0")
    if m0 is None:
        m0 = np.full(shape, DEFAULT_M0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if sequence == "se":
            signal = synthetic_se(data["t1"], data["t2"], m0, values["tr"], values["te"])
        elif sequence == "spgr":
            signal = synthetic_spgr(data["t1"], m0, values["tr"], values["fa"])
        elif sequence == "ir":
            signal = synthetic_ir(data["t1"], data.get("t2"), m0, values["tr"], values["te"], values["ti"])
        elif sequence == "flair":
            signal = synthetic_flair(data["t1"], data["t2"], m0, values["tr"], values["te"], values["ti"])
        elif sequence == "bssfp":
            signal = synthetic_ssfp(data["t1"], data["t2"], m0, values["tr"], values["fa"])
        elif sequence == "mprage":
            signal = synthetic_mprage(data["t1"], m0, values["tr"], values["ti"], values["fa"],
                                      echo_spacing=values["esp"], n_readout=int(values["nread"]))
        else:
            signal = synthetic_dwi(data["adc"], m0, values["bval"])
    return np.nan_to_num(np.asarray(signal, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def synthesize(sequence: str, maps: Mapping[str, Optional[str]], parameters: Mapping[str, float],
               units: str = "auto", notes: Optional[list] = None):
    """Return a float32 NIfTI of ``sequence`` computed from ``maps``.

    ``maps`` holds paths for ``t1``, ``t2``, ``m0`` and ``adc`` (unused ones
    may be empty). ``units`` is the T1/T2 time unit: "ms", "s" or "auto".
    When ``notes`` is a list, sentences on the units used are appended.
    Raises ``ValueError`` for an unknown sequence, a missing required map,
    maps on different grids, a missing parameter, or impossible timing.
    """
    _spec, values = _check_request(sequence, maps, parameters, units)
    loaded = load_maps(sequence, maps, units)
    if notes is not None:
        notes.extend(loaded.notes)
    signal = compute_signal(sequence, loaded.data, values)
    reference = loaded.reference
    header = reference.header.copy() if isinstance(reference, nib.Nifti1Image) else None
    if header is not None:
        header.set_data_dtype(np.float32)
    image = nib.Nifti1Image(signal, reference.affine, header=header)
    image.header["descrip"] = f"qneuro synthetic {sequence}".encode()[:80]
    return image


@dataclass(frozen=True)
class PreviewSlice:
    axis: int            # 0 sagittal, 1 coronal, 2 axial (display RAS axes)
    index: int
    image: np.ndarray    # transposed slice: rows = second in-plane axis
    count: int


@dataclass(frozen=True)
class Preview:
    slices: tuple        # PreviewSlice per requested plane
    indices: tuple       # voxel position on each display axis
    spacings: tuple      # voxel size on each display axis (mm)
    aligned: bool        # False for oblique grids: orientation letters are not shown
    notes: tuple
    shape: tuple = ()    # volume size on each display axis (voxels)


def preview_slices(sequence: str, maps: Mapping[str, Optional[str]], parameters: Mapping[str, float],
                   units: str = "auto", positions=(0.5, 0.5, 0.5), planes=(0, 1, 2)) -> Preview:
    """The synthetic image on a few slices only, for a fast live preview.

    Maps are put in the Viewer's display orientation (closest to RAS, from
    :func:`volume_geometry`), so slices, orientation letters and voxel sizes
    match the Viewer. ``positions`` (0–1 per display axis) picks the slice
    on each axis; ``planes`` lists the axes to compute.
    """
    from .viewer_volumes import volume_geometry

    _spec, values = _check_request(sequence, maps, parameters, units)
    loaded = load_maps(sequence, maps, units)
    geometry = volume_geometry(loaded.reference)
    display = {name: nib.orientations.apply_orientation(array, geometry.orientation)
               for name, array in loaded.data.items()}
    shape = next(iter(display.values())).shape
    indices = tuple(int(round(min(max(float(pos), 0.0), 1.0) * (size - 1)))
                    for pos, size in zip(positions, shape, strict=True))
    slices = []
    for axis in planes:
        selector = [slice(None)] * 3
        selector[axis] = indices[axis]
        sliced = {name: array[tuple(selector)] for name, array in display.items()}  # views, no copy
        slices.append(PreviewSlice(axis, indices[axis], compute_signal(sequence, sliced, values).T, shape[axis]))
    spacings = tuple(float(size) for size in nib.affines.voxel_sizes(geometry.display_affine))
    aligned = bool(np.all(nib.affines.obliquity(geometry.display_affine) <= 1e-3))
    return Preview(tuple(slices), indices, spacings, aligned, loaded.notes, tuple(int(size) for size in shape))


def output_name(sequence: str, parameters: Mapping[str, float]) -> str:
    """File name such as ``synthetic_se_tr1000_te10.nii.gz``."""
    parts = [f"{name}{float(parameters[name]):g}" for name in SEQUENCES[sequence].parameters]
    return "_".join(["synthetic", sequence, *parts]).replace(".", "p") + ".nii.gz"
