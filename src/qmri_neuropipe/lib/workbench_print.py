"""Interactive preview of NeuroPipe's printable STL and OBJ outputs."""

from array import array
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from struct import unpack

import numpy as np

_FORMATS = {".stl", ".obj"}
_CAMERAS = {
    "isometric": (1.45, 1.45, 1.25),
    "top": (0, 0, 2.15),
    "front": (0, -2.15, 0),
    "side": (2.15, 0, 0),
}
_DETAIL = {30_000: "Fast", 100_000: "Standard", 240_000: "High"}


@dataclass
class MeshPreview:
    triangles: np.ndarray
    face_count: int
    bounds: np.ndarray


def _ascii_stl(stream):
    pending = []
    for line in stream:
        words = line.split()
        if words and words[0].lower() == "vertex":
            if len(words) != 4:
                raise ValueError("An STL vertex must have three coordinates.")
            pending.append(tuple(map(float, words[1:])))
            if len(pending) == 3:
                yield pending
                pending = []
    if pending:
        raise ValueError("The STL ends partway through a triangle.")


def _obj_triangles(stream):
    vertices = array("d")
    for line in stream:
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if words[0] == "v":
            if len(words) < 4:
                raise ValueError("An OBJ vertex must have three coordinates.")
            vertices.extend(map(float, words[1:4]))
        elif words[0] == "f":
            if len(words) < 4:
                raise ValueError("An OBJ face must have at least three vertices.")
            count = len(vertices) // 3
            face = []
            for word in words[1:]:
                index = int(word.split("/", 1)[0])
                offset = index - 1 if index > 0 else count + index
                if index == 0 or not 0 <= offset < count:
                    raise ValueError("An OBJ face references a missing vertex.")
                face.append(vertices[offset * 3:offset * 3 + 3])
            for position in range(1, len(face) - 1):
                yield (face[0], face[position], face[position + 1])


def _text_blocks(path, reader):
    batch = []
    with path.open(encoding="utf-8-sig") as stream:
        for triangle in reader(stream):
            batch.append(triangle)
            if len(batch) == 8192:
                yield np.asarray(batch, dtype=np.float64)
                batch.clear()
    if batch:
        yield np.asarray(batch, dtype=np.float64)


def _stl_blocks(path, size):
    with path.open("rb") as stream:
        header = stream.read(84)
        if len(header) == 84:
            count = unpack("<I", header[80:84])[0]
            if size == 84 + count * 50:
                dtype = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attrs", "<u2")])
                while count:
                    size = min(8192, count)
                    batch = np.fromfile(stream, dtype=dtype, count=size)
                    if len(batch) != size:
                        raise ValueError("The binary STL ends partway through a triangle.")
                    yield batch["vertices"]
                    count -= size
                return
    yield from _text_blocks(path, _ascii_stl)


@lru_cache(maxsize=2)
def _load_preview(path, size, _mtime, budget):
    path = Path(path)
    blocks = _stl_blocks(path, size) if path.suffix.lower() == ".stl" else _text_blocks(path, _obj_triangles)
    retained = []
    stride, total = 1, 0
    lower, upper = np.full(3, np.inf), np.full(3, -np.inf)
    for batch in blocks:
        if not np.isfinite(batch).all():
            raise ValueError("The mesh contains non-finite coordinates.")
        lower = np.minimum(lower, batch.min(axis=(0, 1)))
        upper = np.maximum(upper, batch.max(axis=(0, 1)))
        start, total = total, total + len(batch)
        while (total + stride - 1) // stride > budget:
            stride *= 2
            if retained:
                retained = [np.concatenate(retained)[::2].copy()]
        sampled = batch[(-start) % stride::stride]
        if sampled.size:
            retained.append(sampled.copy())
    if not retained:
        raise ValueError("The file contains no mesh faces.")
    return MeshPreview(np.concatenate(retained), total, np.vstack((lower, upper)))


def load_preview(filename, budget):
    path = Path(filename).expanduser().resolve()
    if path.suffix.lower() not in _FORMATS:
        raise ValueError("Choose an STL or OBJ mesh exported by NeuroPipe.")
    if not path.is_file():
        raise ValueError("The selected mesh file does not exist.")
    if budget not in _DETAIL:
        raise ValueError("Choose a preview detail level.")
    stat = path.stat()
    return _load_preview(str(path), stat.st_size, stat.st_mtime_ns, budget)


def print_layout(paths=()):
    from dash import dcc, html

    first = paths[0] if paths else None
    return [
        html.Aside([
            html.H2("3D Print"),
            html.Label("Meshes for selected session", htmlFor="print-mesh"),
            dcc.Dropdown(id="print-mesh", value=first,
                         options=[{"label": Path(path).name, "value": path} for path in paths],
                         placeholder="Choose a printable mesh"),
            html.Label("Or enter an STL or OBJ path", htmlFor="print-path"),
            dcc.Input(id="print-path", placeholder="/path/to/model.stl", debounce=True),
            html.Button("Open mesh", id="print-load", className="primary"),
            dcc.Store(id="print-opened", data={"path": first, "request": 0} if first else None),
            html.Div(Path(first).name if first else "", id="print-load-status", role="status", className="note"),
            html.Label("Preview detail", htmlFor="print-detail"),
            dcc.Dropdown([{"value": n, "label": name} for n, name in _DETAIL.items()],
                         100_000, id="print-detail", clearable=False),
            html.Label("View angle", htmlFor="print-camera"),
            dcc.Dropdown({key: key.title() for key in _CAMERAS}, "isometric", id="print-camera", clearable=False),
            html.Button("Reset view", id="print-reset"),
            dcc.Checklist({"bounds": "Show coordinate grid"}, [], id="print-grid", className="choices"),
        ]),
        html.Section([
            html.H2("Mesh preview"),
            html.P("Drag to rotate and scroll to zoom. Use a slicer for print preparation."),
            dcc.Loading(dcc.Graph(
                id="print-figure", responsive=True, style={"height": "570px"},
                config={"displaylogo": False, "scrollZoom": True,
                        "toImageButtonOptions": {"format": "png", "filename": "qneuro-mesh-preview", "scale": 2}},
            )),
            html.Div(id="print-info", role="status", className="note"),
        ]),
    ]


def register_print_view(app, parse_selection, paths=()):
    from dash import Input, Output, State
    from plotly import graph_objects as go

    @app.callback(Output("print-mesh", "options"), Input("selection", "value"),
                  Input("output", "value"), Input("models", "value"), Input("work", "value"),
                  Input("status", "children"))
    def discover(selection, output, models, work, _status):
        entries = {path: Path(path).name for path in paths}
        try:
            if selection:
                subject, session = parse_selection(selection)
                for label, root in (("Derivatives", output), ("Models", models), ("Work", work)):
                    if not root:
                        continue
                    directory = Path(root).expanduser() / f"sub-{subject}"
                    if session:
                        directory /= f"ses-{session}"
                    for path in sorted(directory.rglob("*")):
                        if path.suffix.lower() in _FORMATS and path.is_file():
                            entries.setdefault(str(path.resolve()), f"{label} · {path.relative_to(directory)}")
        except (OSError, ValueError):
            pass
        return [{"label": name, "value": path} for path, name in entries.items()]

    @app.callback(Output("print-opened", "data"), Output("print-load-status", "children"),
                  Input("print-load", "n_clicks"), State("print-path", "value"),
                  State("print-mesh", "value"), prevent_initial_call=True)
    def open_mesh(clicks, manual, selected):
        if not (manual or selected):
            return None, "Choose a mesh or enter its local path."
        path = Path(manual or selected).expanduser()
        return {"path": str(path), "request": clicks}, path.name

    @app.callback(Output("print-figure", "figure"), Output("print-info", "children"),
                  Input("print-opened", "data"), Input("print-detail", "value"),
                  Input("print-camera", "value"), Input("print-grid", "value"),
                  Input("print-reset", "n_clicks"))
    def render(opened, detail, camera, grid, reset):
        figure = go.Figure()
        figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", height=570,
                             margin={"l": 0, "r": 0, "t": 0, "b": 0})
        if not opened:
            return figure, "Open an STL or OBJ file to inspect its surface."
        try:
            preview = load_preview(opened["path"], detail)
        except (OSError, ValueError) as exc:
            return figure, str(exc)
        vertices, inverse = np.unique(preview.triangles.reshape((-1, 3)), axis=0, return_inverse=True)
        faces = inverse.reshape((-1, 3))
        figure.add_mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                          i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], color="#83ddcd",
                          lighting=dict(ambient=.46, diffuse=.78, specular=.18), hoverinfo="skip")
        eye = dict(zip(("x", "y", "z"), _CAMERAS.get(camera, _CAMERAS["isometric"])))
        up = {"x": 0, "y": 1, "z": 0} if camera == "top" else {"x": 0, "y": 0, "z": 1}
        axes = {}
        for index, axis in enumerate("xyz"):
            lo, hi = preview.bounds[:, index]
            padding = (hi - lo) * .04 or .5
            axes[f"{axis}axis"] = dict(visible="bounds" in (grid or ()), range=[lo - padding, hi + padding])
        figure.update_layout(scene=dict(aspectmode="data", dragmode="orbit", camera=dict(eye=eye, up=up), **axes),
                             uirevision=f"{opened['path']}:{opened['request']}:{camera}:{reset}")
        dims = " × ".join(f"{length:.2f}" for length in np.diff(preview.bounds, axis=0)[0])
        info = f"{preview.face_count:,} triangles · {dims} model units (X × Y × Z)"
        if len(faces) < preview.face_count:
            info += f" · Preview shows {len(faces):,} triangles. Sampling can leave visible gaps."
        return figure, info
