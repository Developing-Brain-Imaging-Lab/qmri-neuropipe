"""GPU slice canvas for the Workbench viewer.

The canvas is NiiVue (WebGL2, BSD-2-Clause, vendored in ``assets/``). Python
keeps ownership of every display decision: this module turns the resolved
viewer state (the same ``Sheet`` the classic Plotly canvas and figure export
use) into a JSON spec. ``assets/qneuro_canvas.js`` applies the spec in the
browser, so slice changes, window/level drags and 3D rotation never round-trip
through the server.
"""

import json
from hashlib import sha1
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock
from urllib.parse import quote

import nibabel as nib
import numpy as np

from ..core.utils import staged_output
from .viewer_meshes import mesh_spec
from .viewer_panels import intensity_limits, palette_colors
from .viewer_volumes import file_geometry, is_viewer_image, open_volume

NODES = 256
PLANE_LETTERS = "SCA"
SLICE_TYPES = {0: 2, 1: 1, 2: 0}  # display axis -> NiiVue SLICE_TYPE (sagittal, coronal, axial)
MULTIPLANAR_LAYOUTS = {"column": 1, "grid": 2, "row": 3}
# Left-drag gesture for each pointer tool. Right-drag is always window/level
# (FSLeyes/MRview), middle-drag pans and the wheel steps slices.
PRIMARY_DRAG = {"cursor": "crosshair", "pan": "pan", "zoom": "slicer3D", "measure": "measurement"}
HERO_TYPES = {0: 2, 1: 1, 2: 0, 3: 4}  # Sagittal, coronal, axial, 3D render -> NiiVue SLICE_TYPE.
LIGHTBOX_COLUMNS = {8: 4, 9: 5, 12: 4, 16: 4, 20: 5, 30: 6, 42: 7}
BACKGROUNDS = {"dark": [0.063, 0.078, 0.106, 1], "black": [0, 0, 0, 1], "white": [1, 1, 1, 1]}
CURSOR_COLORS = {"teal": [0.44, 0.85, 0.79, 0.9], "green": [0.2, 0.9, 0.3, 0.9], "red": [1, 0.25, 0.25, 0.9],
                 "yellow": [1, 0.9, 0.2, 0.9], "white": [1, 1, 1, 0.9]}


def served_file(path):
    """The file the browser reads: the volume itself, its NIfTI conversion for MRtrix .mif, or a mesh file."""
    if not is_viewer_image(Path(path)):
        return Path(path)  # Surfaces, streamlines and surface overlays are read by the canvas as they are.
    filename = open_volume(path).get_filename()
    return Path(filename) if filename else Path(path)


class VolumeRegistry:
    """Map opaque URL tokens to volumes the viewer has opened, so the route never takes a raw path."""

    def __init__(self):
        self._lock = Lock()
        self._tokens = {}
        self._paths = {}

    def url(self, path):
        path = str(Path(path).expanduser().resolve())
        with self._lock:
            token = self._tokens.get(path)
            if token is None:
                token = token_urlsafe(12)
                self._tokens[path], self._paths[token] = token, path
        return f"viewer/volume/{token}/{quote(served_file(path).name)}"

    def path(self, token):
        with self._lock:
            return self._paths.get(token)


def save_roi(data, target, base, *, overwrite=False):
    """Write an ROI drawn on the canvas as a mask on the base image's grid.

    The canvas returns the drawing as an uncompressed NIfTI in the base image's
    stored orientation; it is checked against the base grid and saved with the
    base affine (sform and qform), compressed when the name ends in .gz.
    """
    target = Path(target).expanduser()
    if not target.name.lower().endswith((".nii", ".nii.gz")):
        raise ValueError("Save the ROI as .nii or .nii.gz.")
    if not target.parent.is_dir():
        raise ValueError(f"The folder {target.parent} does not exist.")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target.name} exists. Tick Overwrite to replace it.")
    drawing = nib.Nifti1Image.from_bytes(bytes(data))
    reference = open_volume(base)
    mask = np.asanyarray(drawing.dataobj).astype(np.uint8)
    if mask.shape[:3] != tuple(reference.shape[:3]):
        raise ValueError("The ROI grid does not match the base image.")
    mask = mask.reshape(reference.shape[:3])
    image = nib.Nifti1Image(mask, reference.affine)
    image.set_qform(reference.affine, code=1)
    image.set_sform(reference.affine, code=1)
    image.header.set_xyzt_units("mm")
    # Write beside the target and rename, so a failed save never leaves a
    # half-written mask in place of an existing ROI.
    with staged_output(target) as staged:
        nib.save(image, staged)
    return str(target.resolve()), int(np.count_nonzero(mask))


def register_canvas_routes(app, registry):
    from urllib.parse import unquote

    from flask import abort, request, send_file

    @app.server.post("/viewer/save-roi")
    def save_drawing():
        try:
            path, voxels = save_roi(request.get_data(), unquote(request.headers.get("X-Qneuro-Path", "")),
                                    unquote(request.headers.get("X-Qneuro-Base", "")),
                                    overwrite=request.headers.get("X-Qneuro-Overwrite") == "1")
        except FileExistsError as exc:
            return {"error": str(exc)}, 409
        except (OSError, ValueError, nib.filebasedimages.ImageFileError, nib.spatialimages.HeaderDataError) as exc:
            return {"error": str(exc)}, 400
        return {"path": path, "voxels": voxels}

    @app.server.get("/viewer/volume/<token>/<path:_name>")
    def serve_volume(token, _name):
        path = registry.path(token)
        if path is None:
            abort(404)
        try:
            served = served_file(path)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError):
            abort(404)
        return send_file(served, mimetype="application/octet-stream", conditional=True, max_age=0)


def _rgb(color):
    return tuple(int(color[index:index + 2], 16) for index in (1, 3, 5))


def colormap_nodes(palette=None, *, color=None, lo=0.0, hi=1.0, visible=None, invert=False):
    """A NiiVue colormap from the Matplotlib palette used by the classic canvas and export.

    ``visible`` maps node values in [lo, hi] to booleans; hidden nodes get zero alpha.
    """
    colors = (color,) * NODES if color else palette_colors(palette, NODES)
    colors = colors[::-1] if invert else colors
    rgb = np.array([_rgb(value) for value in colors], dtype=int)
    alpha = np.full(NODES, 255) if visible is None else np.where(visible(np.linspace(lo, hi, NODES)), 255, 0)
    return {"R": rgb[:, 0].tolist(), "G": rgb[:, 1].tolist(), "B": rgb[:, 2].tolist(),
            "A": alpha.astype(int).tolist(), "I": list(range(NODES))}


def _register(colormaps, nodes):
    key = "qn-" + sha1(json.dumps(nodes, sort_keys=True).encode()).hexdigest()[:12]
    colormaps[key] = nodes
    return key


def _visibility(lo, hi, *, show_zero=False, threshold=None, clip_above=None):
    """Node visibility matching the classic canvas: zero, threshold and upper clipping hide voxels."""
    step = (hi - lo) / (NODES - 1)

    def visible(values):
        keep = np.ones(values.shape, dtype=bool)
        if not show_zero:
            # Zeros fall on the node nearest zero, or on node 0 when the range starts above zero.
            keep &= np.abs(values) > step / 2 if lo <= 0 else np.arange(values.size) > 0
        if threshold is not None:
            keep &= values >= threshold
        if clip_above is not None:
            keep &= values <= clip_above
        return keep

    return visible


def _label_colormap(categories, data):
    """Label table for the visible categories.

    NiiVue clamps values outside the table to its end colors, so transparent
    entries are added at the data minimum and maximum; IDs between entries
    that are absent from the table stay transparent.
    """
    entries = {category.value: (*_rgb(category.color), 255, category.name) for category in categories}
    finite = data[np.isfinite(data)]
    for bound in ((int(finite.min()), int(finite.max())) if finite.size else ()):
        entries.setdefault(bound, (0, 0, 0, 0, ""))
    ids = sorted(entries)
    return {"R": [entries[i][0] for i in ids], "G": [entries[i][1] for i in ids], "B": [entries[i][2] for i in ids],
            "A": [entries[i][3] for i in ids], "I": ids, "labels": [entries[i][4] for i in ids]}


def _mosaic(geometry, plane, count, coverage, columns, reverse):
    shape, affine = geometry.display_shape, geometry.display_affine
    start, stop = (round((shape[plane] - 1) * percent / 100) for percent in coverage)
    total = min(stop - start + 1, max(1, int(count or 9)))
    indices = np.linspace(start, stop, total).round().astype(int)
    if reverse:
        indices = indices[::-1]
    columns = min(columns or LIGHTBOX_COLUMNS.get(total, 3), total)
    center = (np.asarray(shape, dtype=float) - 1) / 2
    positions = []
    for index in indices:
        voxel = center.copy()
        voxel[plane] = index
        positions.append(nib.affines.apply_affine(affine, voxel)[plane])
    rows = [positions[row:row + columns] for row in range(0, len(positions), columns)]
    letter = PLANE_LETTERS[plane]
    return " ; ".join(f"{letter} " + " ".join(f"{value:.2f}" for value in row) for row in rows)


def canvas_spec(registry, *, base, base_frame, sheet, overlay_paths, settings, view, base_colorbar=False,
                meshes=(), mesh_settings=None):
    """Describe the GPU canvas for the resolved viewer state.

    ``sheet`` comes from the same review used by the classic canvas, so display
    ranges, palettes, label tables and grid checks stay identical. Vector
    (V1) layers are GPU-only and are read from ``settings`` directly.
    """
    geometry = file_geometry(base)
    colormaps = {}
    base_key = _register(colormaps, colormap_nodes(sheet.base_palette))
    volumes = [{"url": registry.url(base), "name": served_file(base).name, "colormap": base_key,
                "cal_min": float(sheet.limits[0]), "cal_max": float(sheet.limits[1]), "opacity": 1.0,
                "frame4D": int(base_frame or 0), "colorbar": bool(base_colorbar)}]
    resolved = {layer.source: layer for layer in sheet.overlays}
    outline = False
    linked_only = []  # Layers the main view rejects (other grid or space) still get a linked panel.
    for path in overlay_paths or ():
        layer_settings = (settings or {}).get(path, {})
        if path == base or not layer_settings.get("visible", True):
            continue
        entry = {"url": registry.url(path), "name": served_file(path).name,
                 "frame4D": int(layer_settings.get("volume", 0) or 0)}
        if layer_settings.get("display") == "vector":
            modulate = layer_settings.get("modulate")
            volumes.append({**entry, "vector": True, "opacity": layer_settings.get("opacity", 60) / 100,
                            "lines": "lines" in (layer_settings.get("vector_flags") or ()),
                            "modulate": registry.url(modulate) if modulate else "", "colorbar": False})
            continue
        layer = resolved.get(path)
        if layer is None:
            # Rejected by the review (grid or space mismatch); its warning is in the readout. A linked
            # panel shows it on its own grid, with NiiVue's automatic range.
            palette = layer_settings.get("palette") or "Gray"
            linked_only.append({**entry, "opacity": 1.0, "colorbar": False,
                                "colormap": _register(colormaps, colormap_nodes(palette))})
            continue
        entry.update(opacity=.6 if layer.opacity is None else float(layer.opacity), colorbar=bool(layer.colorbar))
        if layer.categories and not layer.mask:
            entry.update(labels=_label_colormap(layer.categories, layer.data), colorbar=False)
            outline = outline or layer.outline
        elif layer.mask:
            finite = layer.data[np.isfinite(layer.data)]
            lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0.0, 1.0)
            hi = hi if hi > lo else lo + 1.0
            visible = _visibility(lo, hi, show_zero=False, threshold=layer.threshold, clip_above=layer.clip_above)
            entry.update(colormap=_register(colormaps, colormap_nodes(color=layer.categories[0].color, lo=lo, hi=hi,
                                                                      visible=visible)),
                         cal_min=lo, cal_max=hi)
        else:
            lo, hi = map(float, layer.limits)
            negative = layer_settings.get("negative")
            if negative:
                # Symmetric statistical display: one range for |value|, mirrored for negatives.
                lo, hi = intensity_limits(np.abs(layer.data), exclude_zero=True,
                                          lower=layer_settings.get("lower"), upper=layer_settings.get("upper"))
            visible = _visibility(lo, hi, show_zero=layer.show_zero, threshold=layer.threshold,
                                  clip_above=layer.clip_above)
            invert = bool(layer_settings.get("invert"))
            if negative:
                # NiiVue mirrors the range for negatives, so the same |value| thresholds apply.
                entry["negative"] = _register(colormaps, colormap_nodes(negative, lo=lo, hi=hi, visible=visible,
                                                                        invert=invert))
            entry.update(colormap=_register(colormaps, colormap_nodes(layer.colormap, lo=lo, hi=hi, visible=visible,
                                                                      invert=invert)),
                         cal_min=lo, cal_max=hi)
        volumes.append(entry)

    mode = view.get("mode") or "ortho"
    plane = int(view.get("plane") if view.get("plane") is not None else 2)
    planes = sorted(view.get("ortho_planes") or (0, 1, 2))
    canvas_view = {"mode": mode, "sliceType": SLICE_TYPES[plane], "layout": MULTIPLANAR_LAYOUTS.get(view.get("ortho_layout"), 3),
                   "planes": planes, "mosaic": "", "crosshairs": bool(view.get("crosshairs", True)),
                   "orientation": bool(view.get("orientation", True)), "nearest": view.get("interpolation") != "linear",
                   "outline": outline, "primary": PRIMARY_DRAG.get(view.get("tool"), "crosshair"),
                   "tool": view.get("tool") or "cursor",
                   "radiological": bool(view.get("radiological")), "renderTile": bool(view.get("render_tile")),
                   "background": BACKGROUNDS.get(view.get("background"), BACKGROUNDS["dark"]),
                   "crosshairColor": CURSOR_COLORS.get(view.get("crosshair_color"), CURSOR_COLORS["teal"]),
                   "clip": bool(view.get("clip")), "clipDepth": float(view.get("clip_depth") or 0),
                   "shading": float(.4 if view.get("shading") is None else view["shading"]),
                   "gamma": float(view.get("gamma") or 1),
                   # Freeview "1 & 3": one large view and three small ones.
                   "hero": view.get("ortho_layout") == "hero",
                   "heroType": HERO_TYPES.get(view.get("hero"), 0),
                   # One panel per volume beside the main view, cursors linked (qneuro_canvas.js).
                   "linked": bool(view.get("linked"))}
    if mode == "lightbox":
        canvas_view["mosaic"] = _mosaic(geometry, plane, view.get("count"), view.get("coverage") or (15, 85),
                                        view.get("columns"), view.get("reverse"))
    canvas_view["meshSlab"] = float(view.get("mesh_slab") if view.get("mesh_slab") is not None else 1.5)
    surface_items = mesh_spec(registry, meshes, mesh_settings,
                              lambda palette: _register(colormaps, colormap_nodes(palette)))
    affine = geometry.display_affine
    return {"volumes": volumes, "colormaps": colormaps, "view": canvas_view, "meshes": surface_items,
            "linkedOnly": linked_only,
            "grid": {"base": str(base), "frame": int(base_frame or 0), "shape": list(geometry.display_shape),
                     "affine": affine.tolist(), "inverse": np.linalg.inv(affine).tolist()}}
