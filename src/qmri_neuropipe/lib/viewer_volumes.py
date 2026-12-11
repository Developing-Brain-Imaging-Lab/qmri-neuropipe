"""Open volume formats through a shared image loader for the viewer."""

from dataclasses import dataclass
from functools import lru_cache
from gzip import open as gzip_open
from itertools import product
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory
from threading import Lock
from weakref import finalize

import nibabel as nib
import numpy as np

VOLUME_SUFFIXES = (".nii.gz", ".nii", ".mgh", ".mgz", ".mif.gz", ".mif")
_MIF_CONVERSION_LOCK = Lock()
_MAX_MIF_HEADER = 16 * 1024 * 1024


def is_viewer_image(path):
    return path.name.lower().endswith(VOLUME_SUFFIXES)


def _check_embedded_mif(path):
    """Allow single-file MIF volumes whose header points to embedded image data."""
    opener = gzip_open if path.name.lower().endswith(".gz") else open
    try:
        with opener(path, "rb") as stream:
            header = stream.read(_MAX_MIF_HEADER)
    except EOFError as exc:
        raise ValueError(f"Truncated compressed MRtrix volume: {path.name}.") from exc
    end = header.find(b"\nEND\n")
    if not header.startswith(b"mrtrix image\n") or end < 0:
        raise ValueError(f"Missing or invalid MRtrix header in {path.name}.")
    files = [line.split(b":", 1)[1].split() for line in header[:end].splitlines()
             if line.partition(b":")[0].strip().lower() == b"file"]
    if len(files) != 1 or len(files[0]) != 2 or files[0][0] != b".":
        raise ValueError("Select a self-contained .mif or .mif.gz volume with embedded image data.")
    offset = files[0][1]
    if not offset.isdigit() or int(offset) < end + len(b"\nEND\n"):
        raise ValueError(f"Invalid embedded data offset in {path.name}.")


@lru_cache(maxsize=8)
def _converted_mif(path, signature):
    from ..interfaces.mrtrix import mrconvert

    if which("mrconvert") is None:
        raise ValueError("Opening .mif volumes requires MRtrix3 mrconvert on PATH.")
    _check_embedded_mif(path)
    directory = TemporaryDirectory(prefix="qneuro-mif-")
    converted = Path(directory.name) / "volume.nii"
    try:
        mrconvert(path, converted)
        image = nib.load(converted, mmap=False)
    except (OSError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
        directory.cleanup()
        raise ValueError(f"Could not open {path.name} with MRtrix3. {exc}") from exc
    # A cached image or a callback may still need the file after another
    # callback has entered the cache. Keep the temporary volume with the image.
    finalize(image, directory.cleanup)
    return image


def open_volume(path):
    path = Path(path).expanduser().resolve()
    if not path.name.lower().endswith((".mif", ".mif.gz")):
        return nib.load(path)
    stat = path.stat()
    with _MIF_CONVERSION_LOCK:
        return _converted_mif(path, (stat.st_mtime_ns, stat.st_size))


@dataclass(frozen=True)
class VolumeGeometry:
    """Native and displayed voxel grids in a common RAS millimetre space."""

    native_affine: np.ndarray
    display_affine: np.ndarray
    display_shape: tuple[int, int, int]
    orientation: np.ndarray
    display_to_native: np.ndarray
    source: str
    notes: tuple[str, ...]


def same_voxel_grid(shape, affine, other_shape, other_affine, *, tolerance=.0001):
    if tuple(shape) != tuple(other_shape):
        return False
    # A tiny difference in one affine column can accumulate across the FOV.
    corners = np.asarray(list(product(*((0, max(1, size - 1)) for size in shape))))
    displacement = nib.affines.apply_affine(affine - other_affine, corners)
    return bool(np.all(np.linalg.norm(displacement, axis=1) <= tolerance))


def volume_geometry(image):
    shape = image.shape[:3]
    if len(shape) != 3 or not all(shape):
        raise ValueError("Choose a volume with three nonempty spatial axes.")
    header = image.header
    affine = np.array(image.affine, dtype=np.float64, copy=True)
    units = header.get_xyzt_units()[0] if hasattr(header, "get_xyzt_units") else "mm"
    scale = {"meter": 1000.0, "micron": .001}.get(units, 1.0)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], (0, 0, 0, 1), atol=1e-12, rtol=0)):
        raise ValueError("The voxel-to-world affine is invalid.")
    affine[:3] *= scale
    if np.linalg.matrix_rank(affine[:3, :3]) != 3:
        raise ValueError("The voxel-to-world affine is singular.")

    source = "Image affine"
    notes = []
    if hasattr(header, "get_sform"):
        sform, s_code = header.get_sform(coded=True)
        q_code = int(header["qform_code"])
        source = "sform" if s_code else "qform" if q_code else "header fallback"
        if not (s_code or q_code):
            notes.append("No coded sform or qform. Using the fallback grid.")
        if s_code and q_code:
            try:
                qform = header.get_qform()
                sform[:3] *= scale
                qform[:3] *= scale
                if not same_voxel_grid(shape, sform, shape, qform, tolerance=.01):
                    notes.append("Coded sform and qform differ. Using sform.")
            except (ValueError, nib.spatialimages.HeaderDataError):
                notes.append("Coded qform is invalid. Using sform.")
    if units == "unknown":
        notes.append("Spatial units unspecified. Assuming mm.")

    orientation = nib.io_orientation(affine)
    transform = nib.orientations.inv_ornt_aff(orientation, shape)
    display_shape = tuple(shape[index] for index in np.argsort(orientation[:, 0]))
    display_affine = affine @ transform
    basis = display_affine[:3, :3] / nib.affines.voxel_sizes(display_affine)
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-5, rtol=0):
        notes.append("Sheared grid. Slice display uses voxel-axis spacing.")
    return VolumeGeometry(affine, display_affine, display_shape, orientation, transform, source, tuple(notes))


def volume_signature(path):
    resolved = Path(path).expanduser().resolve()
    stat = resolved.stat()
    return str(resolved), (stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=32)
def _file_geometry(path, version):
    return volume_geometry(open_volume(path))


def file_geometry(path):
    return _file_geometry(*volume_signature(path))
