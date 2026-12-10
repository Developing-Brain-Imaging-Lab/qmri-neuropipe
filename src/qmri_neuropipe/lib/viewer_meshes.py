"""Surfaces and streamlines for the GPU canvas (Freeview/MRview/FSLeyes mesh and tract layers).

Files are served unmodified; NiiVue reads GIfTI, FreeSurfer surfaces, MZ3,
OBJ, PLY, STL, VTK, OFF and the MRtrix/TrackVis/TRX streamline formats.
Coordinates are world (RAS mm), as written by FreeSurfer, MRtrix, DIPY and FSL.
"""

from pathlib import Path

TRACT_SUFFIXES = (".tck", ".trk", ".trk.gz", ".trx", ".tt", ".tt.gz")
SURFACE_SUFFIXES = (".surf.gii", ".gii", ".mz3", ".obj", ".ply", ".stl", ".vtk", ".off", ".srf", ".x3d")
FREESURFER_SURFACES = ("pial", "white", "inflated", "sphere", "smoothwm", "orig", "midthickness", "sphere.reg")
MESH_SHADERS = ("Phong", "Matte", "Harmonic", "Hemispheric", "Crevice", "Edge", "Diffuse", "Outline", "Specular",
                "Toon", "Flat", "Matcap", "Rim", "Silhouette", "Crosscut")
FIBER_COLORS = {"Local": "Local direction", "Global": "Mean direction", "Fixed": "Fixed colour",
                "DPV0": "Per-point scalar", "DPS0": "Per-streamline scalar"}
MESH_COLORS = ("#e8e2d6", "#ff9f6b", "#7fd3ff", "#b9f27c", "#f7a8ff", "#ffe17a")


def mesh_kind(path):
    """``"tract"``, ``"surface"`` or ``None`` for files the canvas cannot draw."""
    name = Path(path).name.lower()
    if name.endswith(TRACT_SUFFIXES):
        return "tract"
    if name.endswith(SURFACE_SUFFIXES):
        return "surface"
    hemisphere, _, surface = name.partition(".")
    if hemisphere in {"lh", "rh"} and surface in FREESURFER_SURFACES:
        return "surface"
    return None


def open_meshes(paths):
    entries = paths.splitlines() if isinstance(paths, str) else paths or ()
    opened = []
    for entry in entries:
        if not entry.strip():
            continue
        path = Path(entry.strip()).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"No such file: {path}")
        if mesh_kind(path) is None:
            raise ValueError(f"Choose a surface (GIfTI, FreeSurfer, MZ3, OBJ, PLY, STL, VTK) or streamlines "
                             f"(TCK, TRK, TRX): {path.name}")
        opened.append(str(path))
    if not opened:
        raise ValueError("Enter at least one surface or streamline file.")
    return list(dict.fromkeys(opened))


def mesh_defaults(path, index):
    tract = mesh_kind(path) == "tract"
    return {"visible": True, "opacity": 100, "color": MESH_COLORS[index % len(MESH_COLORS)], "shader": "Phong",
            "fiber_color": "Local" if tract else None, "fiber_radius": 0.0, "fiber_length": 0, "decimation": 1,
            "layer": None, "layer_palette": "Hot", "layer_opacity": 100}


def _rgba(color, opacity):
    color = (color or "#ffffff").lstrip("#")
    return [int(color[index:index + 2], 16) for index in (0, 2, 4)] + [255]


def mesh_spec(registry, paths, settings, layer_colormap):
    """Canvas entries for the visible-or-hidden meshes, in list order.

    ``layer_colormap(palette)`` registers a palette and returns its canvas name.
    """
    meshes = []
    for index, path in enumerate(paths or ()):
        mesh = {**mesh_defaults(path, index), **(settings or {}).get(path, {})}
        entry = {"url": registry.url(path), "name": Path(path).name, "kind": mesh_kind(path),
                 "visible": bool(mesh["visible"]), "opacity": mesh["opacity"] / 100,
                 "rgba255": _rgba(mesh["color"], mesh["opacity"]), "shader": mesh["shader"] or "Phong", "layers": []}
        if entry["kind"] == "tract":
            entry.update(fiberColor=mesh["fiber_color"] or "Local", fiberRadius=float(mesh["fiber_radius"] or 0),
                         fiberLength=float(mesh["fiber_length"] or 0),
                         fiberDecimationStride=max(1, int(mesh["decimation"] or 1)))
        elif mesh.get("layer"):
            entry["layers"] = [{"url": registry.url(mesh["layer"]), "name": Path(mesh["layer"]).name,
                                "colormap": layer_colormap(mesh["layer_palette"] or "Hot"),
                                "opacity": (mesh["layer_opacity"] or 100) / 100, "useNegativeCmap": False}]
        meshes.append(entry)
    return meshes
