"""Orient tractometry streamlines with explicit anatomical endpoint masks."""

from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.streamlines.tractogram import TractogramItem

from ...core.exceptions import ValidationError
from ...core.utils import staged_output


def orient_profile_bundle(source, destination, endpoints, reference=None):
    """Keep streamlines with unambiguous endpoints and store them in start-to-end order."""
    items = [endpoints.get(name) for name in ("start", "end")] if isinstance(endpoints, dict) else []
    if (len(items) != 2 or not all(isinstance(item, dict) and item.get("mask") and isinstance(item.get("label"), str) and item["label"].strip() for item in items)
            or items[0]["label"].strip() == items[1]["label"].strip()):
        raise ValidationError("Set distinct profile endpoint labels and masks for start and end.")
    paths = [Path(item["mask"]).expanduser().resolve() for item in items]
    images = [nib.load(path) for path in paths]
    grid = nib.load(reference) if reference else images[0]
    if any(len(image.shape) != 3 or image.shape != grid.shape[:3]
           or not np.allclose(image.affine, grid.affine, rtol=0, atol=1e-4) for image in images):
        raise ValidationError("Profile endpoint masks must be 3D and match the diffusion grid.")
    masks = [np.asanyarray(image.dataobj) > 0 for image in images]
    if not all(mask.any() for mask in masks) or np.any(masks[0] & masks[1]):
        raise ValidationError("Profile endpoint masks must be nonempty and disjoint.")
    transform = np.linalg.inv(grid.affine)
    shape = np.asarray(grid.shape[:3])
    counts = dict(forward=0, reversed=0, excluded=0)

    def streamlines():
        # LazyTractogram probes the first item before streaming the full result.
        for key in counts:
            counts[key] = 0
        tractogram = nib.streamlines.load(str(source), lazy_load=True).tractogram.to_world(lazy=True)
        for points in tractogram.streamlines:
            if len(points) < 2 or not np.isfinite(points[[0, -1]]).all():
                counts["excluded"] += 1
                continue
            voxels = np.rint(nib.affines.apply_affine(transform, points[[0, -1]])).astype(int)
            if np.any(voxels < 0) or np.any(voxels >= shape):
                counts["excluded"] += 1
                continue
            first, last = map(tuple, voxels)
            start, end = masks
            if start[first] and end[last]:
                counts["forward"] += 1
                yield TractogramItem(points, {}, {})
            elif end[first] and start[last]:
                counts["reversed"] += 1
                yield TractogramItem(points[::-1], {}, {})
            else:
                counts["excluded"] += 1

    tractogram = nib.streamlines.LazyTractogram.from_data_func(streamlines)
    tractogram.affine_to_rasmm = np.eye(4)
    with staged_output(destination) as stage:
        nib.streamlines.save(tractogram, str(stage))
        if counts["forward"] + counts["reversed"] == 0:
            raise ValidationError("No streamlines connected the requested start and end masks.")
    return {"start": items[0]["label"].strip(), "end": items[1]["label"].strip(),
            "endpoint_masks": [str(path) for path in paths], **counts}
