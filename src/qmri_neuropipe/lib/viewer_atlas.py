"""Atlas lookup for the Workbench viewer (FSLeyes atlas panel).

Supports FSL atlas descriptions (``$FSLDIR/data/atlases/*.xml``, probabilistic
and label) and any label image with an FSLeyes, FreeSurfer or BIDS lookup
table. Lookups use world (RAS mm) coordinates, so they are meaningful only
when the base image is in the atlas space (for example MNI152).
"""

import os
import tempfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from xml.etree import ElementTree

import nibabel as nib
import numpy as np

from .viewer_labels import read_label_table
from .viewer_volumes import VOLUME_SUFFIXES, open_volume

_EXPORT_DIR = Path(tempfile.mkdtemp(prefix="qneuro-atlas-"))
_EXPORT_LOCK = Lock()


@dataclass(frozen=True)
class AtlasRegion:
    value: int  # Voxel value in the label (or summary) image.
    index: int  # Volume index in a probabilistic image; equal to value for label atlases.
    name: str
    voxel: tuple[float, float, float] | None = None  # Reference location in atlas voxels, if given.


@dataclass(frozen=True)
class Atlas:
    key: str
    name: str
    kind: str  # "probabilistic" or "label"
    image: str
    summary: str | None
    regions: tuple[AtlasRegion, ...]
    space: str = ""


def _image_path(root, stem):
    stem = stem.lstrip("/")
    for suffix in ("", *VOLUME_SUFFIXES):
        candidate = root / f"{stem}{suffix}"
        if candidate.is_file():
            return str(candidate.resolve())
    raise ValueError(f"Atlas image {stem} is missing next to the description.")


@lru_cache(maxsize=64)
def read_fsl_atlas(xml_path, _version=None):
    """Parse an FSL atlas XML. The lowest-resolution image is used for fast lookups."""
    path = Path(xml_path).expanduser().resolve()
    try:
        root = ElementTree.parse(path).getroot()
    except (OSError, ElementTree.ParseError) as exc:
        raise ValueError(f"Could not read the atlas description {path.name}. {exc}") from exc
    header = root.find("header")
    if header is None or header.findtext("name") is None:
        raise ValueError(f"{path.name} is not an FSL atlas description.")
    kind = (header.findtext("type") or "label").strip().lower()
    kind = "probabilistic" if kind.startswith("prob") else "label"
    images = header.findall("images")
    if not images:
        raise ValueError(f"{path.name} lists no atlas images.")

    def voxel_size(entry):
        try:
            return float(np.prod(nib.affines.voxel_sizes(open_volume(_image_path(path.parent,
                                                                                entry.findtext("imagefile"))).affine)))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError):
            return 0.0

    chosen = max(images, key=voxel_size)
    image = _image_path(path.parent, chosen.findtext("imagefile"))
    summary_stem = chosen.findtext("summaryimagefile")
    summary = _image_path(path.parent, summary_stem) if summary_stem else None
    regions = []
    for label in root.iter("label"):
        index = int(label.get("index"))
        voxel = tuple(float(label.get(axis)) for axis in "xyz") if all(label.get(a) for a in "xyz") else None
        # FSL: probabilistic summary images store index + 1; label images store the index itself.
        regions.append(AtlasRegion(index + 1 if kind == "probabilistic" else index, index,
                                   (label.text or "").strip(), voxel))
    return Atlas(str(path), header.findtext("name").strip(), kind, image, summary, tuple(regions),
                 (header.findtext("space") or "").strip())


@lru_cache(maxsize=32)
def read_label_atlas(image_path, lut_path):
    table = read_label_table(lut_path)
    image = str(Path(image_path).expanduser().resolve())
    name = Path(image).name
    for suffix in VOLUME_SUFFIXES:
        name = name[:-len(suffix)] if name.lower().endswith(suffix) else name
    return Atlas(f"{image}|{Path(lut_path).expanduser().resolve()}", name, "label", image, None,
                 tuple(AtlasRegion(value, value, category.name) for value, category in sorted(table.items())))


def open_atlas(location, lut=None):
    """An FSL atlas XML, or a label image together with a lookup table."""
    location = Path(str(location).strip()).expanduser()
    if location.suffix.lower() == ".xml":
        stat = location.stat()
        return read_fsl_atlas(str(location.resolve()), (stat.st_mtime_ns, stat.st_size))
    if not lut:
        raise ValueError("Choose an FSL atlas .xml, or a label image together with its lookup table.")
    return read_label_atlas(str(location), str(Path(lut).expanduser()))


def discover_atlases(directories=None):
    """FSL atlases from ``$FSLDIR/data/atlases`` and ``$QNEURO_ATLAS_PATH`` (path-separated)."""
    if directories is None:
        directories = [Path(os.environ["FSLDIR"]) / "data" / "atlases"] if os.environ.get("FSLDIR") else []
        directories += [Path(entry) for entry in os.environ.get("QNEURO_ATLAS_PATH", "").split(os.pathsep) if entry]
    atlases = []
    for directory in directories:
        for xml in sorted(Path(directory).expanduser().glob("*.xml")):
            try:
                atlases.append(open_atlas(xml))
            except (OSError, ValueError):
                continue
    return atlases


@lru_cache(maxsize=4)
def _atlas_data(path, version):
    image = open_volume(path)
    return np.asanyarray(image.dataobj), image.affine


def _load(path):
    stat = Path(path).stat()
    return _atlas_data(path, (stat.st_mtime_ns, stat.st_size))


def atlas_lookup(atlas, world, *, top=4):
    """Regions at a world coordinate: ``[(name, probability or None), ...]``, most likely first."""
    data, affine = _load(atlas.image)
    voxel = tuple(int(i) for i in np.rint(nib.affines.apply_affine(np.linalg.inv(affine), world)))
    if not all(0 <= i < size for i, size in zip(voxel, data.shape[:3], strict=True)):
        return []
    names = {region.index: region.name for region in atlas.regions} if atlas.kind == "probabilistic" else \
        {region.value: region.name for region in atlas.regions}
    if atlas.kind == "probabilistic" and data.ndim == 4:
        values = np.asarray(data[voxel], dtype=float)
        order = [int(i) for i in np.argsort(values)[::-1][:top] if values[i] > 0]
        return [(names.get(i, f"Region {i}"), float(values[i])) for i in order]
    value = data[voxel]
    if not np.isfinite(value) or value == 0 and 0 not in names:
        return []
    return [(names.get(int(value), f"Label {int(value)}"), None)]


def describe_lookup(atlas, world):
    hits = atlas_lookup(atlas, world)
    if not hits:
        return "No label"
    return ", ".join(f"{probability:.0f}% {name}" if probability is not None else name for name, probability in hits)


def region_location(atlas, value):
    """World coordinate of a region: its reference point, or the centroid of its voxels."""
    region = next((entry for entry in atlas.regions if entry.value == value), None)
    if region is None:
        raise ValueError("Choose a region of the selected atlas.")
    data, affine = _load(atlas.image)
    if region.voxel is not None:
        return nib.affines.apply_affine(affine, region.voxel)
    if atlas.kind == "probabilistic" and data.ndim == 4:
        mask = np.asarray(data[..., region.index]) > 0
    else:
        mask = np.asarray(data) == region.value
    if not mask.any():
        raise ValueError(f"{region.name} has no voxels in this atlas image.")
    return nib.affines.apply_affine(affine, np.argwhere(mask).mean(axis=0))


def export_label_overlay(atlas):
    """A ``*_dseg`` image and matching ``*_dseg.tsv`` the viewer opens as a labelled overlay.

    Probabilistic atlases export their maximum-probability summary image.
    """
    source = atlas.summary if atlas.kind == "probabilistic" else atlas.image
    if not source:
        raise ValueError(f"{atlas.name} has no summary image to display.")
    suffix = next((s for s in VOLUME_SUFFIXES if source.lower().endswith(s)), ".nii.gz")
    stem = "".join(character if character.isalnum() else "-" for character in atlas.name).strip("-") or "atlas"
    target = _EXPORT_DIR / f"atlas-{stem}_dseg{suffix}"
    table = target.with_name(f"atlas-{stem}_dseg.tsv")
    with _EXPORT_LOCK:
        if not target.exists():
            target.symlink_to(source)
        rows = ["index\tname"] + [f"{region.value}\t{region.name}" for region in atlas.regions if region.value]
        table.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return str(target)
