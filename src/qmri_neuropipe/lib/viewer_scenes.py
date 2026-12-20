"""Save and reopen a viewer scene (FSLeyes "Save/Load layout", Freeview command files, MRview scenes).

A scene is a small JSON file holding the images, their layer settings, the
cursor, the frame and every view option. File paths are stored absolute and
relative to the scene file, so a scene saved inside a study folder still opens
after the folder moves.

Loading writes ``viewer-scene``. The callbacks that own the base image, overlay
list, frame, cursor, base display and layer settings read it (see
``workbench.py`` and ``workbench_viewer.py``); the plain view options are set
here directly.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from time import time_ns

from ..core.utils import staged_output

FORMAT = "qneuro-viewer-scene"
VERSION = 1
SUFFIX = ".qneuro-scene.json"

# View options restored as they are: component id -> value.
VIEW_FIELDS = (
    "view-mode", "view-plane", "view-count", "view-toggles", "viewer-annotations", "view-coverage",
    "colorbar-position", "colorbar-ticks", "base-colorbar-label", "ortho-layout", "lightbox-columns", "ortho-planes",
    "viewer-readouts", "viewer-comparison", "viewer-swipe", "lightbox-order", "view-radiological", "ortho-render",
    "canvas-background", "crosshair-color", "render-clip", "render-clip-depth", "render-shading", "base-gamma",
    "ortho-hero", "mesh-slab", "viewer-engine", "viewer-linked",
)
BASE_DISPLAY_FIELDS = ("base-range", "base-min", "base-max", "base-palette", "base-brightness", "base-window",
                       "base-interpolation")
# Layer settings that name a file.
_PATH_SETTINGS = ("lut", "modulate", "layer")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def scene_document(state, scene_path):
    """The JSON document for ``state`` (a dict of the viewer's current values)."""
    folder = Path(scene_path).expanduser().resolve().parent
    files = {}

    def remember(path):
        if path:
            resolved = str(Path(path).expanduser().resolve())
            files[resolved] = os.path.relpath(resolved, folder)
            return resolved
        return path

    def settings_paths(settings):
        return {remember(path): {key: remember(value) if key in _PATH_SETTINGS and value else value
                                 for key, value in (layer or {}).items()}
                for path, layer in (settings or {}).items()}

    base = remember(state.get("base"))
    if not base:
        raise ValueError("Open a base image before saving a scene.")
    overlays = [remember(path) for path in state.get("overlay") or []]
    meshes = [remember(path) for path in state.get("mesh-layers") or []]
    return {
        "format": FORMAT, "version": VERSION, "saved_at": _now(),
        "base": base, "overlays": overlays, "meshes": meshes,
        "overlay_settings": settings_paths({path: layer for path, layer in (state.get("overlay-settings") or {}).items()
                                            if path in (state.get("overlay") or [])}),
        "mesh_settings": settings_paths({path: layer for path, layer in (state.get("mesh-settings") or {}).items()
                                         if path in (state.get("mesh-layers") or [])}),
        "focus": remember(state.get("overlay-focus")),
        "frame": int(state.get("volume") or 0),
        "cursor": [float(state.get(f"slice-{axis}") if state.get(f"slice-{axis}") is not None else 50) for axis in "xyz"],
        "base_display": {key: state.get(key) for key in BASE_DISPLAY_FIELDS},
        "view": {key: state.get(key) for key in VIEW_FIELDS},
        "files": files,
    }


def save_scene(path, state, *, overwrite=False):
    target = Path(path or "").expanduser()
    if not target.name:
        raise ValueError("Enter a file name for the scene.")
    if not target.name.lower().endswith(".json"):
        target = target.with_name(target.name + SUFFIX)
    if not target.parent.is_dir():
        raise ValueError(f"The folder {target.parent} does not exist.")
    if target.exists() and not overwrite:
        raise FileExistsError(f"{target.name} exists. Tick Overwrite to replace it.")
    document = scene_document(state, target)
    with staged_output(target) as staged:
        Path(staged).write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    return str(target.resolve())


def load_scene(path):
    """Read a scene and resolve its files. Returns ``(scene, missing)``; missing files are left out."""
    source = Path(path or "").expanduser()
    if not source.is_file():
        raise ValueError("Choose an existing scene file.")
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read the scene: {exc}") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ValueError("That file is not a qNeuro viewer scene.")
    if int(document.get("version") or 0) > VERSION:
        raise ValueError("The scene was saved by a newer qNeuro. Update qmri-neuropipe to open it.")
    folder = source.resolve().parent
    relative = document.get("files") or {}
    missing = []

    def resolve(path):
        if not path:
            return path
        if Path(path).is_file():
            return path
        moved = relative.get(path)
        if moved and (folder / moved).is_file():
            return str((folder / moved).resolve())
        missing.append(path)
        return None

    def settings_paths(settings):
        resolved = {}
        for path, layer in (settings or {}).items():
            new = resolve(path)
            if new:
                resolved[new] = {key: (resolve(value) if key in _PATH_SETTINGS and value else value)
                                 for key, value in (layer or {}).items()}
        return resolved

    base = resolve(document.get("base"))
    if not base:
        raise ValueError(f"The scene's base image is missing: {document.get('base')}")
    cursor = document.get("cursor") or [50, 50, 50]
    if len(cursor) != 3 or not all(isinstance(value, (int, float)) and 0 <= value <= 100 for value in cursor):
        cursor = [50, 50, 50]
    scene = {
        "base": base,
        "overlays": [path for path in map(resolve, document.get("overlays") or []) if path and path != base],
        "meshes": [path for path in map(resolve, document.get("meshes") or []) if path],
        "overlay_settings": settings_paths(document.get("overlay_settings")),
        "mesh_settings": settings_paths(document.get("mesh_settings")),
        "frame": max(0, int(document.get("frame") or 0)),
        "cursor": [float(value) for value in cursor],
        "base_display": {key: (document.get("base_display") or {}).get(key) for key in BASE_DISPLAY_FIELDS},
        "view": {key: value for key, value in (document.get("view") or {}).items() if key in VIEW_FIELDS},
        "event": time_ns(),
    }
    focus = resolve(document.get("focus")) if document.get("focus") else None
    scene["focus"] = focus if focus in scene["overlays"] else None
    return scene, list(dict.fromkeys(missing))


def scene_menu_layout():
    from dash import dcc, html

    return html.Details([
        html.Summary("Scenes"),
        html.P("A scene keeps the images, layer settings, cursor, frame and view options in one JSON file.",
               className="note"),
        html.Label("Scene file", htmlFor="scene-path"),
        dcc.Input(id="scene-path", debounce=False, placeholder=f"/path/to/study/sub-01_view{SUFFIX}"),
        dcc.Checklist({"overwrite": "Overwrite an existing file"}, [], id="scene-flags", className="choices"),
        html.Button("Save scene", id="scene-save", type="button"),
        html.Button("Open scene", id="scene-load", type="button", className="primary"),
        html.Div(id="scene-status", role="status", className="note"),
        dcc.Store(id="viewer-scene"),
    ])


def register_scenes(app):
    from dash import Input, Output, State, no_update

    state_keys = ("base", "overlay", "overlay-focus", "volume", "slice-x", "slice-y", "slice-z",
                  *BASE_DISPLAY_FIELDS, *VIEW_FIELDS)

    @app.callback(Output("scene-status", "children"), Input("scene-save", "n_clicks"),
                  State("scene-path", "value"), State("scene-flags", "value"),
                  *(State(key, "value") for key in state_keys),
                  State("overlay-settings", "data"), State("mesh-layers", "data"), State("mesh-settings", "data"),
                  prevent_initial_call=True)
    def save(_click, path, flags, *values):
        state = dict(zip(state_keys, values[:len(state_keys)], strict=True))
        state.update(zip(("overlay-settings", "mesh-layers", "mesh-settings"), values[len(state_keys):], strict=True))
        try:
            saved = save_scene(path, state, overwrite="overwrite" in (flags or ()))
        except (OSError, ValueError) as exc:
            return str(exc)
        return f"Saved the scene to {saved}."

    @app.callback(Output("viewer-scene", "data"), Output("scene-status", "children", allow_duplicate=True),
                  Output("mesh-layers", "data", allow_duplicate=True),
                  Output("mesh-settings", "data", allow_duplicate=True),
                  *(Output(key, "value", allow_duplicate=True) for key in VIEW_FIELDS),
                  Input("scene-load", "n_clicks"), State("scene-path", "value"), prevent_initial_call=True)
    def load(_click, path):
        try:
            scene, missing = load_scene(path)
        except (OSError, ValueError, TypeError) as exc:
            return no_update, str(exc), *(no_update,) * (2 + len(VIEW_FIELDS))
        message = f"Opened the scene with {1 + len(scene['overlays'])} image(s)."
        if missing:
            message += f" Missing and left out: {', '.join(Path(item).name for item in missing)}."
        view = [scene["view"].get(key, no_update) for key in VIEW_FIELDS]
        return scene, message, scene["meshes"], scene["mesh_settings"], *view
