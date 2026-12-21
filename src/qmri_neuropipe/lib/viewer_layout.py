"""FSLeyes/Freeview-style layout for the Workbench viewer.

Regions (CSS grid, ``.fsl``):
  1. Main toolbar: File menu, view mode, ortho planes, layout menu, pointer tool, framing, zoom and annotations
     menu, export menu | panels, focus, help.
  2. Layer toolbar: the selected layer's most-used settings (base or overlay) and 4D playback.
  3. Canvas (GPU NiiVue or classic Plotly) | settings dock (Layer, View, Inspect). The Layer tab
     shows base settings when the base row is selected and overlay settings otherwise.
  4. Bottom strip: overlay list | location panel (coordinates and per-layer values).

Component IDs are the Workbench's existing IDs, so callbacks and tests are unchanged.
"""

import re
from pathlib import Path

import nibabel as nib
import numpy as np

from .roi_figures import STATISTICS
from .viewer_atlas import (
    atlas_lookup,
    discover_atlases,
    export_label_overlay,
    open_atlas,
    region_location,
)
from .viewer_icons import icon, icon_options
from .viewer_meshes import (
    FIBER_COLORS,
    MESH_SHADERS,
    mesh_defaults,
    mesh_kind,
    open_meshes,
)
from .viewer_panels import BASE_PALETTES, PLANES, overlay_name, position_to_voxel
from .viewer_qc_rating import qc_rating_layout
from .viewer_roi_stats import roi_stats_layout
from .viewer_scenes import scene_menu_layout
from .viewer_timeseries import (
    SCALES,
    series_at_world,
    sidecar_bvalues,
    timeseries_figure,
)
from .viewer_tracts import tracts_layout
from .workbench_viewer import (
    image_picker_layout,
    layer_form_layout,
    layer_list_layout,
    layer_quick_controls,
    palette_options,
)

DOCK_TABS = {"layers": "Layer", "view": "View", "inspect": "Inspect", "qc": "QC"}
# Dock panels. "display" (base image settings) has no tab of its own: it replaces
# "layers" while the base row is selected (see ``dock_panels_hidden``).
DOCK_PANELS = ("layers", "display", "view", "inspect", "qc")
BOTTOM_TABS = {"location": "Location", "timeseries": "Time series", "atlas": "Atlases", "roi": "ROI stats",
               "tracts": "Tracts"}
SHORTCUTS = (("1 · 2 · 3 · 4", "Ortho · Lightbox · 3D · Single"), ("T", "3D view in ortho on/off"),
             ("D", "Draw tool on/off"), ("Ctrl/⌘ + Z", "Undo the last ROI stroke"), ("C", "Crosshairs on/off"),
             ("O", "Hide/show selected overlay"), ("R", "Reset zoom and centre the cursor"),
             ("L", "Linked views on/off"),
             ("Left click / drag", "Move the cursor"), ("Right drag", "Window/level (base image)"),
             ("Middle drag", "Pan"), ("Scroll", "Change slice"))


def _group(children, label, **kwargs):
    from dash import html
    return html.Div(children, role="group", className="fsl-group " + kwargs.pop("className", ""),
                    **{"aria-label": label}, **kwargs)


def _menu(label, children, key, title="", align=""):
    from dash import html
    return html.Details([html.Summary(label, title=title), html.Div(children, className="fsl-menu-body")],
                        id=key, className=f"fsl-menu {align}".strip())


def dock_panels_hidden(tab, kind):
    """``hidden`` for each of DOCK_PANELS: the Layer tab shows base settings for the base row."""
    tab = "layers" if tab in {None, "display", "export"} else tab  # Older saved tab values.
    shown = ("display" if kind == "base" else "layers") if tab == "layers" else tab
    return tuple(panel != shown for panel in DOCK_PANELS)


def _segment(component_id, choices, value, **kwargs):
    from dash import dcc
    return dcc.RadioItems(choices, value, id=component_id, inline=True, className="fsl-segment", **kwargs)


def _labeled(label, key, control):
    from dash import html
    return html.Div([html.Label(label, htmlFor=key), control])


def viewer_layout(options, *, standalone, field, visible):
    from dash import dcc, html

    plane_choices = [{"label": name[0], "value": index, "title": name} for index, name in enumerate(PLANES)]
    persist = {"persistence": True, "persistence_type": "session"}

    file_menu = _menu(icon("folder", "File: open images, overlays, surfaces"), [
        image_picker_layout(options[0]["value"] if options else None),
        html.Details([
            html.Summary("Open by path"),
            html.P("The first path becomes the base image. Additional paths are added as overlays.", className="note"),
            dcc.Textarea(id="viewer-paths", placeholder="One NIfTI, FreeSurfer, or MRtrix volume path per line",
                         className="yaml-source viewer-paths"),
            html.Button("Open paths", id="viewer-open"),
        ]),
        html.Details([
            html.Summary("Surfaces and streamlines"),
            html.P("GIfTI, FreeSurfer (lh.pial, rh.white …), MZ3, OBJ, PLY, STL, VTK surfaces; TCK, TRK, TRX "
                   "streamlines. Shown on the GPU canvas in world coordinates.", className="note"),
            dcc.Textarea(id="mesh-paths", placeholder="One surface or streamline path per line",
                         className="yaml-source viewer-paths"),
            html.Button("Add surfaces/streamlines", id="mesh-open"),
            html.Div(id="mesh-open-status", role="status", className="fsl-status"),
        ]),
        html.Details([
            html.Summary("Study images"),
            _labeled("Base image", "base", dcc.Dropdown(
                id="base", options=options, value=options[0]["value"] if options else None,
                placeholder="Select a raw scan or derivative")),
            _labeled("Overlays (bottom to top)", "overlay", dcc.Dropdown(
                id="overlay", options=options, multi=True, placeholder="Select overlays",
                value=[item["value"] for item in options[1:]])),
            html.Div(html.Button("Refresh images", id="refresh"), style={"display": "none"} if standalone else {}),
        ], open=False),
        scene_menu_layout(),
        dcc.Store(id="viewer-picked"), dcc.Store(id="viewer-native-picked"),
        dcc.Store(id="viewer-files", data={"paths": [item["value"] for item in options]}),
    ], "viewer-file-menu")

    layout_menu = _menu(icon("sliders", "Layout: ortho arrangement, lightbox slices and comparison"), [
        html.Div([
            html.H4("Linked views"),
            dcc.Checklist({"linked": "One panel per layer, cursors linked (L)"}, [], id="viewer-linked",
                          className="choices", **persist),
            html.P("GPU canvas. Each layer is shown on its own grid beside the main view; moving the cursor in "
                   "any panel moves it in all of them.", className="note"),
        ]),
        html.Div([
            html.H4("Ortho arrangement"),
            _segment("ortho-layout", icon_options([
                ("row", "row", "1×3 row", None), ("column", "column", "3×1 column", None),
                ("grid", "grid", "2×2 grid", None), ("hero", "hero", "1 & 3: one large view", None)]), "row",
                **persist),
            html.Div([html.Span("Large view", className="fsl-mini-label"),
                      _segment("ortho-hero", [*plane_choices, {"label": "3D", "value": 3, "title": "3D render"}], 2,
                               **persist)], id="ortho-hero-options", hidden=True, className="fsl-field"),
        ]),
        html.Div([
            html.H4("Lightbox"),
            html.Div([
                _labeled("Slices", "view-count", dcc.Dropdown([6, 9, 12, 16, 20, 30, 42], 9, id="view-count",
                                                              clearable=False)),
                _labeled("Columns", "lightbox-columns", dcc.Dropdown(
                    [{"label": "Auto", "value": 0}, *[{"label": str(n), "value": n} for n in (2, 3, 4, 5, 6, 7)]],
                    0, id="lightbox-columns", clearable=False)),
            ], className="pair"),
            html.Label("Coverage (%)", htmlFor="view-coverage"),
            dcc.RangeSlider(0, 100, 1, value=[15, 85], id="view-coverage", marks=None, allowCross=False),
            dcc.Checklist({"reverse": "Reverse order"}, [], id="lightbox-order", className="choices"),
        ], id="lightbox-range", style={"display": "none"}),
        html.Div([
            html.H4("Compare base and overlay"),
            _segment("viewer-comparison", {"stack": "Layers", "base": "Base only", "checker": "Checker",
                                           "swipe": "Swipe"}, "stack"),
            html.Div(dcc.Slider(0, 100, 1, value=50, marks=None, id="viewer-swipe", tooltip={"placement": "bottom"}),
                     id="viewer-swipe-controls", hidden=True),
            html.P("Checker and swipe use the selected overlay on the classic canvas.", className="note"),
        ], id="viewer-compare", hidden=True),
    ], "viewer-layout-menu")

    help_menu = _menu(icon("help", "Keyboard and mouse shortcuts"), [
        html.H4("Shortcuts"),
        html.Table(html.Tbody([html.Tr([html.Th(key), html.Td(action)]) for key, action in SHORTCUTS]),
                   className="fsl-table"),
    ], "viewer-help", align="fsl-menu-right")

    zoom_menu = _menu(icon("zoom", "Zoom and annotations"), [
        html.H4("Zoom"),
        html.Button(icon("zoom-out", "Zoom out", show_text=True), id="viewer-zoom-out", type="button"),
        html.Button(icon("zoom-in", "Zoom in", show_text=True), id="viewer-zoom-in", type="button"),
        html.H4("Annotations"),
        dcc.Checklist(icon_options([("cursor", "crosshair", "Crosshairs", "C"),
                                    ("orientation", "labels", "Orientation labels", None)]),
                      ["cursor", "orientation"], inline=True, id="viewer-annotations", className="fsl-segment"),
    ], "viewer-zoom-menu")

    export_menu = _menu(icon("camera", "Snapshot and figure export"), [
        html.H4("Snapshot"),
        html.Button(icon("camera", "Save the canvas as PNG", show_text=True), id="viewer-snapshot", type="button"),
        html.H4("Publication figure"),
        *field("Figure title", "figure-title", "Optional"),
        html.Div([
            _labeled("Format", "figure-format", dcc.Dropdown(["png", "svg", "pdf"], "png", id="figure-format",
                                                             clearable=False)),
            _labeled("Resolution", "figure-dpi", dcc.Dropdown(
                [{"label": f"{dpi} dpi", "value": dpi} for dpi in (300, 600)], 300, id="figure-dpi",
                clearable=False)),
        ], className="pair"),
        html.Label("Include", htmlFor="figure-content"),
        dcc.RadioItems({"slices": "MRI slices", "roi": "ROI plot", "combined": "Slices and ROI plot"}, "slices",
                       id="figure-content", className="choices"),
        html.Button("Download figure", id="save-figure", className="primary"),
        html.Div(id="export-message", role="status"), dcc.Download(id="figure-file"),
    ], "viewer-export-menu", align="fsl-menu-right")

    main_toolbar = html.Div([
        file_menu,
        _group(_segment("view-mode", icon_options([
            ("ortho", "ortho", "Ortho", "1"), ("lightbox", "lightbox", "Lightbox", "2"),
            ("single", "single", "Single slice", "4"), ("render", "cube", "3D", "3")]), "ortho", **persist), "View"),
        _group([
            dcc.Checklist(plane_choices, [0, 1, 2], inline=True, id="ortho-planes", className="fsl-segment",
                          **persist),
            dcc.Checklist(icon_options([("render", "cube-plus", "Add a 3D view", "T")]), [], id="ortho-render",
                          className="fsl-segment", **persist),
        ], "Ortho layout", id="ortho-options"),
        _group(_segment("view-plane", plane_choices, 2), "Slice plane", id="plane-options", hidden=True),
        layout_menu,
        _group([html.Button(icon("prev", "Earlier slices"), id="lightbox-prev", type="button"),
                html.Button(icon("next", "Later slices"), id="lightbox-next", type="button")],
               "Lightbox paging", id="lightbox-navigation", hidden=True),
        _group(_segment("nav-tool", icon_options([
            ("cursor", "cursor", "Cursor: click to move the crosshairs", None), ("pan", "pan", "Pan", None),
            ("zoom", "zoom", "Zoom", None), ("measure", "ruler", "Ruler", None),
            ("draw", "pencil", "Draw ROI", "D")]), "cursor"), "Pointer tool"),
        _group([
            _segment("draw-mode", icon_options([("pen", "pencil", "Pen", None), ("fill", "fill", "Fill shape", None),
                                                ("erase", "eraser", "Erase", None)]), "pen"),
            html.Div([html.Span("#", className="fsl-mini-label"),
                      dcc.Input(id="draw-value", type="number", min=1, max=255, step=1, value=1,
                                className="fsl-number fsl-tiny")], className="fsl-field", title="Label value (1–255)"),
            html.Div([html.Span("⌀", className="fsl-mini-label"),
                      dcc.Input(id="draw-size", type="number", min=1, max=50, step=1, value=1,
                                className="fsl-number fsl-tiny")], className="fsl-field", title="Brush size (voxels)"),
            html.Button(icon("undo", "Undo", shortcut="Ctrl/⌘+Z"), id="draw-undo", type="button"),
            html.Button(icon("trash", "Clear the ROI"), id="draw-clear", type="button"),
            _menu(icon("save", "Load and save ROIs"), [
                html.Button("Edit selected overlay", id="draw-load", type="button",
                            title="Load the selected overlay (same grid as the base) into the editor"),
                html.Label("Save as", htmlFor="draw-save-path"),
                dcc.Input(id="draw-save-path", debounce=False, placeholder="/path/to/sub-01_desc-roi_mask.nii.gz"),
                dcc.Checklist({"open": "Open as overlay after saving", "overwrite": "Overwrite an existing file"},
                              ["open"], id="draw-save-flags", className="choices"),
                html.Button("Save ROI", id="draw-save", type="button", className="primary"),
                html.Div(id="draw-save-status", role="status", className="note"),
                html.P("Label value and brush size are the two number boxes. The ROI is saved on the base image's "
                       "voxel grid and orientation.", className="note"),
            ], "draw-menu"),
            html.Span(id="draw-volume", className="fsl-mono fsl-status", title="ROI size"),
            dcc.Store(id="draw-settings"),
        ], "ROI editing", id="draw-options", hidden=True),
        _group([
            html.Button(icon("target", "Centre the cursor"), id="center-cursor", type="button"),
            html.Button(icon("fit", "Reset zoom and pan", shortcut="R"), id="viewer-reset-zoom", type="button"),
        ], "Framing"),
        zoom_menu,
        export_menu,
        html.Div(className="fsl-spacer"),
        _group(dcc.Checklist(icon_options([("settings", "sidebar", "Settings panel", None),
                                           ("bottom", "bottom", "Overlay list and location panel", None)]),
                             ["settings", "bottom"], inline=True, id="viewer-panels", className="fsl-segment",
                             persistence=True, persistence_type="local"), "Panels"),
        _group(dcc.Checklist(icon_options([("focus", "focus", "Focus: canvas only", None)]), [], id="viewer-focus",
                             className="fsl-segment"), "Focus view"),
        help_menu,
    ], className="fsl-toolbar fsl-main", role="toolbar", **{"aria-label": "Viewer"})

    layer_toolbar = html.Div([
        html.Span(id="layerbar-name", className="fsl-layer-name"),
        layer_quick_controls(),
        html.Div([
            html.Div(dcc.Dropdown(palette_options(BASE_PALETTES), "Gray", id="base-palette", clearable=False),
                     className="fsl-palette", title="Base colour map"),
            html.Div([html.Span("Min", className="fsl-mini-label"),
                      dcc.Input(id="base-min", type="number", placeholder="Auto", debounce=True, className="fsl-number")],
                     className="fsl-field", title="Base minimum"),
            html.Div([html.Span("Max", className="fsl-mini-label"),
                      dcc.Input(id="base-max", type="number", placeholder="Auto", debounce=True, className="fsl-number")],
                     className="fsl-field", title="Base maximum"),
            html.Div([html.Span("Brightness", className="fsl-mini-label"),
                      html.Div(dcc.Slider(-50, 50, 2, value=0, marks=None, id="base-brightness"), className="fsl-slider")],
                     className="fsl-field"),
            html.Div([html.Span("Contrast", className="fsl-mini-label"),
                      html.Div(dcc.Slider(10, 200, 5, value=100, marks=None, id="base-window"), className="fsl-slider")],
                     className="fsl-field", title="Window width (%)"),
        ], id="base-quick", className="fsl-group", hidden=True),
        html.Div(className="fsl-spacer"),
        _group([
            html.Button("◀", id="frame-prev", type="button", title="Previous volume"),
            dcc.Checklist({"play": "▶ Play"}, [], id="frame-play", className="fsl-segment"),
            html.Button("▶", id="frame-next", type="button", title="Next volume"),
            html.Div(dcc.Slider(0, 0, 1, value=0, id="volume", marks=None, updatemode="mouseup"),
                     className="fsl-slider fsl-slider-wide", title="Volume"),
            html.Span(id="frame-position", className="fsl-mono"),
            dcc.Interval(id="frame-clock", interval=1000, disabled=True),
        ], "4D volume", id="frame-controls", hidden=True),
        html.Button(icon("sliders", "All settings for the selected layer"), id="layerbar-settings", type="button"),
        dcc.Store(id="layer-kind", data="overlay"),
    ], className="fsl-toolbar fsl-layerbar", role="toolbar", **{"aria-label": "Selected layer display"})

    canvas = html.Div([
        html.Div([html.Canvas(id="nv-canvas", tabIndex="0"),
                  html.Div(id="nv-status", className="nv-status", role="status")], id="nv-stage"),
        html.Div(id="nv-linked", className="nv-linked", hidden=True),
        dcc.Graph(id="slices", responsive=True, config={"displaylogo": False, "scrollZoom": True}),
        dcc.Store(id="viewer-canvas-spec"), dcc.Store(id="viewer-canvas-applied"), dcc.Store(id="viewer-canvas-position"),
        dcc.Store(id="viewer-nav"), dcc.Store(id="viewer-display-preview"),
    ], className="viewer-canvas fsl-canvas")

    def tab(name, children):
        return html.Div(children, id=f"viewer-tab-{name}", className="viewer-tab", hidden=name != "layers")

    dock = html.Aside([
        dcc.RadioItems({key: label for key, label in DOCK_TABS.items() if not (standalone and key == "qc")}, "layers",
                       id="viewer-tabs", inline=True, className="fsl-tabs", **persist),
        tab("layers", [html.Div(layer_form_layout(item["value"] for item in options[1:]), id="volume-layer-form"),
                       mesh_form_layout()]),
        tab("display", [
            html.H3("Base image"),
            _labeled("Automatic range", "base-range", dcc.Dropdown(
                {"robust": "2nd–98th percentile", "foreground": "Foreground percentiles", "full": "Full range",
                 "first": "First-volume percentiles"}, "robust", id="base-range", clearable=False)),
            _labeled("Interpolation", "base-interpolation", dcc.Dropdown(
                {"nearest": "Nearest · show voxels", "linear": "Linear · smooth"}, "nearest", id="base-interpolation",
                clearable=False)),
            _labeled("Gamma (GPU canvas)", "base-gamma", dcc.Slider(.3, 3, .05, value=1, id="base-gamma",
                                                                     marks={.3: ".3", 1: "1", 3: "3"})),
            html.Button("Reset base display", id="base-reset"),
            dcc.Store(id="base-display-settings", data={}),
        ]),
        tab("view", [
            html.H3("Colour bars"),
            dcc.Checklist({"overlay": "Overlays", "base": "Base"}, ["overlay"], id="view-toggles", className="choices"),
            *field("Base colour bar label", "base-colorbar-label", "Base intensity"),
            html.Div([
                _labeled("Position (classic, export)", "colorbar-position", dcc.Dropdown(
                    {"right": "Right", "bottom": "Below images"}, "right", id="colorbar-position", clearable=False)),
                _labeled("Ticks", "colorbar-ticks", dcc.Dropdown([3, 5, 7], 5, id="colorbar-ticks", clearable=False)),
            ], className="pair"),
            html.H3("Canvas"),
            _labeled("Renderer", "viewer-engine", _segment(
                "viewer-engine", {"gpu": "GPU (WebGL)", "classic": "Classic"}, "gpu",
                persistence=True, persistence_type="local")),
            dcc.Checklist({"radiological": "Radiological convention (left on right)"}, [], id="view-radiological",
                          className="choices"),
            html.Div([
                _labeled("Background", "canvas-background", dcc.Dropdown(
                    {"dark": "Dark grey", "black": "Black", "white": "White"}, "dark", id="canvas-background",
                    clearable=False)),
                _labeled("Cursor colour", "crosshair-color", dcc.Dropdown(
                    {"teal": "Teal", "green": "Green", "red": "Red", "yellow": "Yellow", "white": "White"}, "teal",
                    id="crosshair-color", clearable=False)),
            ], className="pair"),
            html.H3("3D rendering"),
            dcc.Checklist({"clip": "Clip plane"}, [], id="render-clip", className="choices"),
            _labeled("Clip depth", "render-clip-depth", dcc.Slider(-1, 1, .02, value=0, id="render-clip-depth",
                                                                   marks={-1: "−1", 0: "0", 1: "1"})),
            _labeled("Shading", "render-shading", dcc.Slider(0, 1, .05, value=.4, id="render-shading",
                                                             marks={0: "flat", 1: "lit"})),
            _labeled("Meshes on 2D slices (mm either side; max = whole mesh)", "mesh-slab",
                     dcc.Slider(0, 20, .5, value=1.5, id="mesh-slab", marks={0: "off", 1.5: "1.5", 20: "all"})),
            html.H3("Location readout"),
            dcc.Checklist({"voxel": "Voxel index", "world": "World coordinates (RAS)", "values": "Voxel values"},
                          ["voxel", "world", "values"], id="viewer-readouts", className="choices"),
        ]),
        tab("inspect", [
            html.Details([
                html.Summary("Image information"),
                dcc.Dropdown({"base": "Base image", "overlay": "Selected overlay"}, "base", id="image-details-source",
                             clearable=False),
                html.Div(id="image-details", className="note", role="status"),
            ], open=True),
            html.Details([
                html.Summary("Intensity histogram"),
                dcc.Dropdown({"base": "Base image", "overlay": "Selected overlay"}, "base", id="histogram-source",
                             clearable=False),
                html.Div([
                    _labeled("Bins", "histogram-bins", dcc.Dropdown([32, 64, 128, 256], 64, id="histogram-bins",
                                                                    clearable=False)),
                    _labeled("Scale", "histogram-scale", dcc.Dropdown({"count": "Counts", "percent": "Percentage"},
                                                                      "count", id="histogram-scale", clearable=False)),
                ], className="pair"),
                dcc.Checklist({"ignore_zero": "Exclude zero values"}, ["ignore_zero"], id="histogram-flags",
                              className="choices"),
                html.Button("Plot current volume", id="plot-histogram"),
                html.Div(id="histogram-status", role="status"),
                dcc.Graph(id="volume-histogram", style={"display": "none"}, config={"displaylogo": False}),
            ]),
            html.Details([
                html.Summary("ROI plots and longitudinal trajectories"),
                *field("ROI file or directory", "roi-location", "Defaults to the Workbench derivatives directories"),
                html.Button("Load ROI data", id="load-roi"),
                dcc.Store(id="roi-tables", data=[]),
                html.Div(className="note", id="roi-load-info", role="status"),
                _labeled("Measurement", "roi-series", dcc.Dropdown(
                    id="roi-series", placeholder="Select an atlas, region, model, and metric")),
                html.Div([
                    _labeled("Plot", "roi-mode", dcc.Dropdown({"visit": "By session", "longitudinal": "Longitudinal"},
                                                              "visit", id="roi-mode", clearable=False)),
                    _labeled("Statistic", "roi-statistic", dcc.Dropdown(STATISTICS, "mean", id="roi-statistic",
                                                                        clearable=False)),
                ], className="pair"),
                html.Div(id="roi-age-settings", style={"display": "none"}, children=[
                    *field("Visit table", "roi-visit-table", "/path/to/visits.tsv"),
                    html.Div("Required columns: participant_id, session_id, age.", className="note"),
                    _labeled("Age unit", "roi-age-unit", dcc.Dropdown(["days", "weeks", "months", "years"], "months",
                                                                      id="roi-age-unit", clearable=False)),
                ]),
                *field("Measurement unit", "roi-units", "Optional label for values as stored"),
                dcc.Graph(id="roi-plot", config={"displaylogo": False}, style={"display": "none"}),
                html.Div(className="note", id="roi-info", role="status"),
            ]),
        ]),
        tab("qc", qc_rating_layout()),
    ], className="fsl-dock", **{"aria-label": "Settings"})

    goto = html.Div([
        _segment("jump-units", {"voxel": "Voxel", "world": "mm"}, "voxel"),
        *[dcc.Input(id=f"jump-{axis}", type="number", debounce=True, placeholder=axis.upper(), className="fsl-number")
          for axis in "xyz"],
        html.Button("Go", id="jump-cursor", type="button", title="Move the cursor here (or press Enter)"),
        html.Span(id="jump-cursor-status", role="status", className="fsl-status"),
    ], className="fsl-goto", title="Type a location and press Enter")
    coordinates = html.Div([
        html.Div(id="viewer-location", className="fsl-location"),
        # Cursor state (percent of the displayed grid); the canvas and the location table drive it.
        html.Div([dcc.Slider(0, 100, .1, value=50, id=f"slice-{axis}", marks=None, updatemode="drag")
                  for axis in "xyz"], hidden=True),
        dcc.Store(id="ruler-click"), dcc.Store(id="ruler-points"),
        html.Div(id="ruler-status", role="status", className="fsl-status"),
        html.Div(id="volume-origin", role="status"),
        html.Details([html.Summary("Notes"), html.Div(className="note", id="image-info", role="status")],
                     className="fsl-notes"),
    ])

    timeseries = html.Div([
        html.Div([
            _segment("timeseries-scale", SCALES, "raw", **persist),
            html.Button("Refresh", id="plot-voxel", type="button", title="Plot the voxel under the cursor"),
            html.Span(id="voxel-profile-status", role="status", className="fsl-status"),
        ], className="fsl-goto"),
        dcc.Graph(id="voxel-profile", style={"display": "none"}, className="fsl-plot",
                  config={"displaylogo": False, "displayModeBar": False}),
    ], id="bottom-timeseries", hidden=True)

    atlases = html.Div([
        html.Div(id="atlas-readout", className="fsl-atlas-readout"),
        html.Div([
            html.Div(dcc.Dropdown(id="atlas-select", placeholder="Atlas", clearable=False), className="fsl-wide"),
            html.Div(dcc.Dropdown(id="atlas-region", placeholder="Search regions and go there…"), className="fsl-wide"),
            html.Button("Show atlas", id="atlas-show", type="button", title="Add the atlas as a labelled overlay"),
        ], className="fsl-goto"),
        html.Details([
            html.Summary("Atlases to report at the cursor"),
            dcc.Checklist(id="atlas-enabled", className="choices", persistence=True, persistence_type="local"),
        ]),
        html.Details([
            html.Summary("Add an atlas"),
            dcc.Input(id="atlas-path", debounce=True, placeholder="FSL atlas .xml, or a label image"),
            dcc.Input(id="atlas-lut", debounce=True, placeholder="Lookup table for a label image (.lut, .txt, .tsv)"),
            html.Button("Add atlas", id="atlas-add", type="button"),
            html.P("FSL atlases load from $FSLDIR/data/atlases and $QNEURO_ATLAS_PATH. Lookups use world "
                   "coordinates, so the base image must be in the atlas space (e.g. MNI152).", className="note"),
        ]),
        html.Div(id="atlas-status", role="status", className="fsl-status"),
        dcc.Store(id="atlas-catalog", data=[]),
    ], id="bottom-atlas", hidden=True)

    bottom = html.Div([
        html.Section([layer_list_layout()], className="fsl-panel fsl-overlays", **{"aria-label": "Overlay list"}),
        html.Section([
            html.Div([_segment("bottom-tab", BOTTOM_TABS, "location", **persist)], className="fsl-panel-header"),
            html.Div([html.Div(goto, id="bottom-goto"), coordinates], id="bottom-location"), timeseries, atlases,
            roi_stats_layout(), tracts_layout(),
        ], className="fsl-panel fsl-location-panel",
            **{"aria-label": "Location, time series, atlases, ROI statistics and tracts"}),
        html.Div([html.Div(id="viewer-open-status", role="status"),
                  html.Div(id="viewer-snapshot-status", role="status")], className="fsl-messages"),
    ], className="fsl-bottom")

    return html.Div(id="viewer-view", className="workspace viewer-workspace fsl",
                    style={} if visible else {"display": "none"},
                    children=[main_toolbar, layer_toolbar, canvas, dock, bottom])


def _value_text(value):
    value = float(value)
    return f"{value:.5g}" if np.isfinite(value) else "—"


def location_rows(base, frame, overlays, settings, positions, load_volume, label_names):
    """FSLeyes location panel: world and voxel coordinates, and each layer's value at the cursor.

    Each overlay is sampled at the nearest voxel of its own grid, so images on
    different grids report their own values, as in FSLeyes and Freeview.
    """
    data, affine = load_volume(base, frame)
    voxel = position_to_voxel(data.shape, positions)
    world = nib.affines.apply_affine(affine, voxel)
    rows = [{"name": Path(base).name, "role": "Base", "value": _value_text(data[voxel]), "voxel": voxel, "label": ""}]
    for path in overlays or ():
        layer = (settings or {}).get(path, {})
        if path == base or not layer.get("visible", True):
            continue
        try:
            values, layer_affine = load_volume(path, layer.get("volume", 0) or 0)
            index = tuple(int(i) for i in np.rint(nib.affines.apply_affine(np.linalg.inv(layer_affine), world)))
            inside = all(0 <= i < size for i, size in zip(index, values.shape, strict=True))
            value = values[index] if inside else np.nan
            label = label_names(path, layer).get(int(value), "") if inside and layer.get("display") == "labels" \
                and np.isfinite(value) else ""
            rows.append({"name": layer.get("label") or overlay_name(path), "role": "Overlay",
                         "value": _value_text(value), "voxel": index if inside else None, "label": label})
        except (OSError, ValueError, IndexError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError):
            rows.append({"name": overlay_name(path), "role": "Overlay", "value": "—", "voxel": None, "label": ""})
    return world, voxel, rows


def register_viewer_layout(app, load_volume, label_names):
    from dash import Input, Output, State, ctx, html, no_update

    register_atlas_panel(app, load_volume)
    register_mesh_panel(app)

    @app.callback(Output("viewer-tabs", "value"), Output("layer-kind", "data"), Output("viewer-panels", "value"),
                  Input("layer-base-row", "n_clicks"), Input("layer-row-click", "data"),
                  Input("mesh-row-click", "data"),
                  Input("layerbar-settings", "n_clicks"), State("layer-kind", "data"), State("viewer-panels", "value"),
                  prevent_initial_call=True)
    def select_layer_kind(_base, _row, _mesh, _gear, kind, panels):
        """Base row -> Layer tab with base settings; overlay/mesh row -> its toolbar; gear -> open the Layer tab."""
        panels = list(panels or [])
        if ctx.triggered_id == "layer-base-row":
            return "layers", "base", no_update
        if ctx.triggered_id == "layer-row-click":
            return no_update, "overlay", no_update
        if ctx.triggered_id == "mesh-row-click":
            return "layers", "mesh", no_update
        return "layers", no_update, (
            panels if "settings" in panels else [*panels, "settings"])

    @app.callback(Output("layer-quick", "hidden"), Output("base-quick", "hidden"), Output("layerbar-name", "children"),
                  Input("layer-kind", "data"), Input("overlay-focus", "value"), Input("overlay", "value"),
                  Input("base", "value"), Input("overlay-settings", "data"), Input("mesh-focus", "data"))
    def show_layer_toolbar(kind, selected, overlays, base, settings, mesh):
        if kind == "mesh" and mesh:
            return True, True, [html.Span("◆", className="fsl-dot"), Path(mesh).name]
        if kind not in {"base", "mesh"} and selected and selected in (overlays or []):
            name = (settings or {}).get(selected, {}).get("label") or overlay_name(selected)
            return False, True, [html.Span("●", className="fsl-dot"), name]
        if base:
            return True, False, [html.Span("B", className="fsl-dot fsl-dot-base"), Path(base).name]
        return True, True, "No image loaded"

    @app.callback(Output("viewer-location", "children"), Output("jump-x", "value"), Output("jump-y", "value"),
                  Output("jump-z", "value"),
                  Input("slice-x", "value"), Input("slice-y", "value"), Input("slice-z", "value"),
                  Input("base", "value"), Input("volume", "value"), Input("overlay", "value"),
                  Input("overlay-settings", "data"), Input("jump-units", "value"),
                  Input("atlas-enabled", "value"), Input("atlas-catalog", "data"))
    def describe_location(x, y, z, base, frame, overlays, settings, units, enabled, catalog):
        if not base:
            return html.P("Open an image to see coordinates and values.", className="note"), None, None, None
        try:
            world, voxel, rows = location_rows(base, frame or 0, overlays, settings, (x, y, z), load_volume,
                                               label_names)
        except (OSError, ValueError, IndexError, nib.filebasedimages.ImageFileError) as exc:
            return html.P(str(exc), className="note"), no_update, no_update, no_update
        mono = "fsl-mono"
        header = html.Div([
            html.Span("World (mm)", className="fsl-mini-label"),
            html.Span(" ".join(f"{value:8.2f}" for value in world), className=mono),
            html.Span("Voxel", className="fsl-mini-label"),
            html.Span(" ".join(f"{value:4d}" for value in voxel), className=mono),
        ], className="fsl-coords")
        table = html.Table([
            html.Thead(html.Tr([html.Th("Layer"), html.Th("Value"), html.Th("Voxel"), html.Th("Label")])),
            html.Tbody([html.Tr([
                html.Td(row["name"], title=row["role"], className="fsl-cell-name"),
                html.Td(row["value"], className=mono),
                html.Td(" ".join(map(str, row["voxel"])) if row["voxel"] is not None else "outside", className=mono),
                html.Td(row["label"]),
            ]) for row in rows]),
        ], className="fsl-table")
        atlas_rows = [html.Tr([html.Td(name, className="fsl-cell-name", title="Atlas"),
                               html.Td(text, colSpan=3, className="fsl-atlas-cell")])
                      for name, text in atlas_report(catalog, enabled, world, top=2)]
        if atlas_rows:
            table.children.append(html.Tbody(atlas_rows, className="fsl-atlas-rows"))
        shown = [round(float(value), 2) for value in world] if units == "world" else list(voxel)
        return [header, table], *shown

    @app.callback(*(Output(f"bottom-{name}", "hidden") for name in BOTTOM_TABS), Output("bottom-goto", "hidden"),
                  Input("bottom-tab", "value"))
    def show_bottom_tab(tab):
        tab = tab if tab in BOTTOM_TABS else "location"
        return (*(name != tab for name in BOTTOM_TABS), tab != "location")

    @app.callback(Output("draw-options", "hidden"), Input("nav-tool", "value"))
    def show_draw_tools(tool):
        return tool != "draw"

    @app.callback(Output("draw-save-path", "value"), Input("base", "value"), State("draw-save-path", "value"))
    def suggest_roi_path(base, current):
        """Default to a BIDS-style mask next to the base image."""
        if current or not base:
            return no_update
        name = Path(base).name
        stem = next((name[:-len(suffix)] for suffix in (".nii.gz", ".nii", ".mgz", ".mgh", ".mif.gz", ".mif")
                     if name.lower().endswith(suffix)), name)
        return str(Path(base).with_name(f"{re.sub(r'_[A-Za-z0-9]+$', '', stem)}_desc-roi_mask.nii.gz"))

    @app.callback(Output("ortho-hero-options", "hidden"), Input("ortho-layout", "value"))
    def show_hero_view(layout):
        return layout != "hero"

    @app.callback(Output("voxel-profile", "figure"), Output("voxel-profile", "style"),
                  Output("voxel-profile-status", "children"),
                  Input("plot-voxel", "n_clicks"), Input("base", "value"),
                  Input("slice-x", "value"), Input("slice-y", "value"), Input("slice-z", "value"),
                  Input("volume", "value"), Input("overlay", "value"), Input("overlay-settings", "data"),
                  Input("timeseries-scale", "value"), Input("bottom-tab", "value"), prevent_initial_call=True)
    def plot_timeseries(_click, base, x, y, z, frame, overlays, settings, scale, tab):
        """FSLeyes time series: every 4D layer at the cursor, live while the Time series tab is open."""
        hidden = {}, {"display": "none"}
        if ctx.triggered_id != "plot-voxel" and tab != "timeseries":
            return no_update, no_update, no_update
        if not base:
            return (*hidden, "Open a 4D image to plot its time series.")
        try:
            data, affine = load_volume(base, frame or 0)
            voxel = position_to_voxel(data.shape, (x, y, z))
            world = nib.affines.apply_affine(affine, voxel)
            series = []
            for path in [base, *(overlays or [])]:
                layer = (settings or {}).get(path, {})
                if path != base and (not layer.get("visible", True) or layer.get("display") == "vector"):
                    continue
                values = series_at_world(path, world)
                if values is not None:
                    label = "Base" if path == base else layer.get("label") or overlay_name(path)
                    series.append((path, label, values, sidecar_bvalues(path, values.size)))
        except (OSError, ValueError, IndexError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            return (*hidden, str(exc))
        if not series:
            return (*hidden, "No 4D layer covers the cursor. Open a 4D base image or overlay.")
        status = f"Voxel {', '.join(map(str, voxel))} · click a point to show that volume"
        return timeseries_figure(series, frame, scale or "raw"), {}, status


def _open_entry(entry):
    return open_atlas(entry["location"], entry.get("lut"))


def atlas_report(catalog, enabled, world, *, top=4):
    """``[(atlas name, region text), ...]`` for the enabled atlases at a world coordinate."""
    rows = []
    for entry in catalog or ():
        if entry["key"] not in (enabled or ()):
            continue
        try:
            atlas = _open_entry(entry)
            hits = atlas_lookup(atlas, world, top=top)
        except (OSError, ValueError, IndexError, nib.filebasedimages.ImageFileError) as exc:
            rows.append((entry["name"], str(exc)))
            continue
        text = ", ".join(f"{p:.0f}% {name}" if p is not None else name for name, p in hits) or "No label"
        rows.append((entry["name"], text))
    return rows


def _catalog_entry(atlas, location, lut=None):
    return {"key": atlas.key, "name": atlas.name, "kind": atlas.kind, "location": str(location), "lut": lut}


def register_atlas_panel(app, load_volume):
    from dash import Input, Output, State, ctx, html, no_update

    from .viewer_volumes import file_geometry

    @app.callback(Output("atlas-catalog", "data"), Output("atlas-status", "children"),
                  Input("atlas-add", "n_clicks"), State("atlas-path", "value"), State("atlas-lut", "value"),
                  State("atlas-catalog", "data"))
    def load_atlases(_click, location, lut, catalog):
        catalog = list(catalog or [])
        if ctx.triggered_id != "atlas-add":
            found = [_catalog_entry(atlas, atlas.key) for atlas in discover_atlases()]
            known = {entry["key"] for entry in catalog}
            return catalog + [entry for entry in found if entry["key"] not in known], ""
        if not (location or "").strip():
            return no_update, "Enter an atlas .xml or a label image."
        try:
            atlas = open_atlas(location, lut)
        except (OSError, ValueError) as exc:
            return no_update, str(exc)
        if any(entry["key"] == atlas.key for entry in catalog):
            return no_update, f"{atlas.name} is already loaded."
        return [*catalog, _catalog_entry(atlas, location.strip(), (lut or "").strip() or None)], f"Added {atlas.name}."

    @app.callback(Output("atlas-select", "options"), Output("atlas-select", "value"),
                  Output("atlas-enabled", "options"), Output("atlas-enabled", "value"),
                  Input("atlas-catalog", "data"), State("atlas-select", "value"), State("atlas-enabled", "value"))
    def atlas_choices(catalog, selected, enabled):
        catalog = catalog or []
        options = [{"label": entry["name"], "value": entry["key"]} for entry in catalog]
        keys = [entry["key"] for entry in catalog]
        if enabled is None:
            # Start with the Harvard-Oxford atlases when FSL provides them, as FSLeyes users expect.
            enabled = [entry["key"] for entry in catalog if "harvard" in entry["name"].lower()] or keys[:1]
        enabled = [key for key in enabled if key in keys]
        return options, selected if selected in keys else next(iter(keys), None), options, enabled

    @app.callback(Output("atlas-region", "options"), Output("atlas-region", "value"),
                  Input("atlas-select", "value"), State("atlas-catalog", "data"))
    def atlas_regions(key, catalog):
        entry = next((item for item in catalog or [] if item["key"] == key), None)
        if entry is None:
            return [], None
        try:
            atlas = _open_entry(entry)
        except (OSError, ValueError):
            return [], None
        return [{"label": region.name, "value": region.value} for region in atlas.regions if region.name], None

    @app.callback(Output("viewer-nav", "data"), Output("atlas-status", "children", allow_duplicate=True),
                  Input("atlas-region", "value"), State("atlas-select", "value"), State("atlas-catalog", "data"),
                  State("base", "value"), State("volume", "value"), prevent_initial_call=True)
    def go_to_region(value, key, catalog, base, frame):
        """Move the cursor to the region's reference point (FSL) or centroid."""
        entry = next((item for item in catalog or [] if item["key"] == key), None)
        if value is None or entry is None:
            return no_update, no_update
        if not base:
            return no_update, "Open a base image first."
        try:
            world = region_location(_open_entry(entry), value)
            geometry = file_geometry(base)
            voxel = np.rint(nib.affines.apply_affine(np.linalg.inv(geometry.display_affine), world)).astype(int)
            if np.any(voxel < 0) or np.any(voxel >= geometry.display_shape):
                return no_update, "That region is outside the base image. Is the base image in the atlas space?"
        except (OSError, ValueError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return {"base": base, "volume": frame or 0, "voxel": voxel.tolist(), "event": f"atlas-{key}-{value}"}, ""

    @app.callback(Output("atlas-status", "children", allow_duplicate=True),
                  Output("viewer-files", "data", allow_duplicate=True),
                  Input("atlas-show", "n_clicks"), State("atlas-select", "value"), State("atlas-catalog", "data"),
                  State("viewer-files", "data"), prevent_initial_call=True)
    def show_atlas(_click, key, catalog, files):
        entry = next((item for item in catalog or [] if item["key"] == key), None)
        if entry is None:
            return "Choose an atlas.", no_update
        try:
            path = export_label_overlay(_open_entry(entry))
        except (OSError, ValueError) as exc:
            return str(exc), no_update
        paths = list(dict.fromkeys([path, *((files or {}).get("paths", []))]))
        return f"Added {entry['name']} as an overlay.", {"paths": paths, "opened": [path], "target": "overlays"}

    @app.callback(Output("atlas-readout", "children"),
                  Input("slice-x", "value"), Input("slice-y", "value"), Input("slice-z", "value"),
                  Input("base", "value"), Input("volume", "value"), Input("atlas-enabled", "value"),
                  Input("atlas-catalog", "data"), Input("bottom-tab", "value"))
    def atlas_information(x, y, z, base, frame, enabled, catalog, tab):
        if tab != "atlas":
            return no_update
        if not catalog:
            return html.P("No atlases found. Set FSLDIR, or add an atlas below.", className="note")
        if not base:
            return html.P("Open a base image in the atlas space.", className="note")
        data, affine = load_volume(base, frame or 0)
        world = nib.affines.apply_affine(affine, position_to_voxel(data.shape, (x, y, z)))
        rows = atlas_report(catalog, enabled, world)
        space = re.search(r"_space-([A-Za-z0-9]+)", Path(base).name)
        note = [] if not space or space.group(1).upper().startswith("MNI") else [html.P(
            f"The base image is in space-{space.group(1)}; atlas labels assume the atlas space.", className="note")]
        if not rows:
            return [*note, html.P("Tick atlases under “Atlases to report at the cursor”.", className="note")]
        return [*note, html.Table(html.Tbody([html.Tr([html.Th(name), html.Td(text)]) for name, text in rows]),
                                  className="fsl-table")]


MESH_FIELDS = {"mesh-color": "color", "mesh-opacity": "opacity", "mesh-shader": "shader",
               "mesh-fiber-color": "fiber_color", "mesh-fiber-radius": "fiber_radius",
               "mesh-fiber-length": "fiber_length", "mesh-decimation": "decimation", "mesh-layer": "layer",
               "mesh-layer-palette": "layer_palette", "mesh-layer-opacity": "layer_opacity"}


def mesh_form_layout():
    """Settings for the selected surface or streamline file (FSLeyes mesh / Freeview surface panel)."""
    from dash import dcc, html

    from .viewer_panels import COLORMAPS
    from .workbench_viewer import palette_options

    return html.Div([
        html.H3(id="mesh-form-title"),
        html.Div([
            _labeled("Colour", "mesh-color", dcc.Input(id="mesh-color", debounce=True, placeholder="#e8e2d6")),
            _labeled("Opacity (%)", "mesh-opacity", dcc.Slider(0, 100, 1, id="mesh-opacity", marks=None,
                                                              tooltip={"placement": "bottom"}, updatemode="mouseup")),
        ], className="pair"),
        _labeled("Shading", "mesh-shader", dcc.Dropdown(list(MESH_SHADERS), id="mesh-shader", clearable=False)),
        html.Div([
            _labeled("Streamline colour", "mesh-fiber-color", dcc.Dropdown(FIBER_COLORS, id="mesh-fiber-color",
                                                                            clearable=False)),
            _labeled("Tube radius (mm, 0 = lines)", "mesh-fiber-radius",
                     dcc.Slider(0, 2, .1, id="mesh-fiber-radius", marks={0: "0", 1: "1", 2: "2"})),
            html.Div([
                _labeled("Minimum length (mm)", "mesh-fiber-length",
                         dcc.Input(id="mesh-fiber-length", type="number", min=0, debounce=True)),
                _labeled("Show every Nth", "mesh-decimation",
                         dcc.Input(id="mesh-decimation", type="number", min=1, step=1, debounce=True)),
            ], className="pair"),
        ], id="mesh-tract-options", hidden=True),
        html.Div([
            _labeled("Surface overlay (curvature, thickness, .mgh, func .gii)", "mesh-layer",
                     dcc.Input(id="mesh-layer", debounce=True, placeholder="Path, e.g. lh.thickness")),
            html.Div([
                _labeled("Palette", "mesh-layer-palette", dcc.Dropdown(palette_options(
                    {name: name for name in COLORMAPS}), id="mesh-layer-palette", clearable=False)),
                _labeled("Opacity (%)", "mesh-layer-opacity", dcc.Slider(0, 100, 1, id="mesh-layer-opacity",
                                                                        marks=None, updatemode="mouseup")),
            ], className="pair"),
        ], id="mesh-surface-options", hidden=True),
        html.Button("Remove from view", id="mesh-remove", type="button"),
        html.Div(id="mesh-status", role="status", className="note"),
        dcc.Store(id="mesh-layers", data=[]), dcc.Store(id="mesh-settings", data={}), dcc.Store(id="mesh-focus"),
        dcc.Store(id="mesh-eye-click"), dcc.Store(id="mesh-row-click"),
    ], id="mesh-form", hidden=True)


def mesh_list_items(paths, settings, focus, kind):
    from dash import html

    rows = []
    for index, path in enumerate(paths):
        mesh = {**mesh_defaults(path, index), **(settings or {}).get(path, {})}
        visible = mesh["visible"]
        selected = kind == "mesh" and path == focus
        tract = mesh_kind(path) == "tract"
        rows.append(html.Div([
            html.Button("◉" if visible else "○", id={"type": "mesh-eye", "index": index}, type="button",
                        className="layer-eye", title=f"{'Hide' if visible else 'Show'} {Path(path).name}"),
            html.Button([html.Span("◆", className="layer-z"), html.Span(Path(path).name, className="layer-name"),
                         html.Span("streamlines" if tract else "surface", className="layer-file")],
                        id={"type": "mesh-row", "index": index}, type="button", className="layer-select", title=path),
            html.Span(className="layer-badge", style={"background": mesh["color"]}, title="Colour"),
            html.Span(f"{round(mesh['opacity'])}%", className="layer-opacity"),
        ], className="layer-row" + (" is-selected" if selected else "") + ("" if visible else " is-hidden"),
            role="option", **{"aria-selected": "true" if selected else "false"}))
    return rows


def register_mesh_panel(app):
    from time import time_ns

    from dash import ALL, Input, Output, State, ctx, no_update

    @app.callback(Output("mesh-layers", "data"), Output("mesh-open-status", "children"),
                  Input("mesh-open", "n_clicks"), Input("mesh-remove", "n_clicks"),
                  State("mesh-paths", "value"), State("mesh-layers", "data"), State("mesh-focus", "data"),
                  prevent_initial_call=True)
    def change_meshes(_open, _remove, typed, paths, focus):
        paths = list(paths or [])
        if ctx.triggered_id == "mesh-remove":
            return [path for path in paths if path != focus], ""
        try:
            opened = open_meshes(typed)
        except (OSError, ValueError) as exc:
            return no_update, str(exc)
        added = [path for path in opened if path not in paths]
        return paths + added, f"Added {len(added)} file(s)." if added else "Already in view."

    @app.callback(Output("mesh-list", "children"), Input("mesh-layers", "data"), Input("mesh-settings", "data"),
                  Input("mesh-focus", "data"), Input("layer-kind", "data"))
    def render_mesh_list(paths, settings, focus, kind):
        return mesh_list_items(paths or [], settings, focus, kind)

    def relay(paths):
        trigger = ctx.triggered_id
        if not isinstance(trigger, dict) or not any(item["value"] for item in ctx.triggered):
            return no_update
        paths = paths or []
        index = trigger["index"]
        return {"path": paths[index], "event": time_ns()} if 0 <= index < len(paths) else no_update

    @app.callback(Output("mesh-eye-click", "data"), Input({"type": "mesh-eye", "index": ALL}, "n_clicks"),
                  State("mesh-layers", "data"), prevent_initial_call=True)
    def relay_mesh_eye(_clicks, paths):
        return relay(paths)

    @app.callback(Output("mesh-row-click", "data"), Input({"type": "mesh-row", "index": ALL}, "n_clicks"),
                  State("mesh-layers", "data"), prevent_initial_call=True)
    def relay_mesh_row(_clicks, paths):
        return relay(paths)

    @app.callback(Output("mesh-focus", "data"), Input("mesh-row-click", "data"), Input("mesh-layers", "data"),
                  State("mesh-focus", "data"))
    def focus_mesh(click, paths, focus):
        paths = paths or []
        if ctx.triggered_id == "mesh-row-click" and (click or {}).get("path") in paths:
            return click["path"]
        return focus if focus in paths else (paths[-1] if paths else None)

    @app.callback(Output("volume-layer-form", "hidden"), Output("mesh-form", "hidden"),
                  Output("mesh-tract-options", "hidden"), Output("mesh-surface-options", "hidden"),
                  Output("mesh-form-title", "children"),
                  Input("layer-kind", "data"), Input("mesh-focus", "data"))
    def show_mesh_form(kind, focus):
        if kind != "mesh" or not focus:
            return False, True, True, True, ""
        tract = mesh_kind(focus) == "tract"
        return True, False, not tract, tract, Path(focus).name

    @app.callback(Output("mesh-settings", "data"), Output("mesh-status", "children"),
                  *(Output(key, "value") for key in MESH_FIELDS),
                  Input("mesh-eye-click", "data"), Input("mesh-focus", "data"), Input("mesh-layers", "data"),
                  *(Input(key, "value") for key in MESH_FIELDS), State("mesh-settings", "data"))
    def edit_mesh(eye, focus, paths, *args):
        values, settings = args[:-1], dict(args[-1] or {})
        paths = paths or []
        untouched = (no_update,) * len(MESH_FIELDS)
        if ctx.triggered_id == "mesh-eye-click":
            path = (eye or {}).get("path")
            if path not in paths:
                return no_update, "", *untouched
            mesh = {**mesh_defaults(path, paths.index(path)), **settings.get(path, {})}
            return {**settings, path: {**mesh, "visible": not mesh["visible"]}}, "", *untouched
        if focus not in paths:
            return no_update, "", *untouched
        mesh = {**mesh_defaults(focus, paths.index(focus)), **settings.get(focus, {})}
        if ctx.triggered_id in (None, "mesh-focus", "mesh-layers"):
            return no_update, "", *(mesh.get(name) for name in MESH_FIELDS.values())
        updated = dict(mesh)
        for key, value in zip(MESH_FIELDS, values, strict=True):
            if f"{key}.value" not in ctx.triggered_prop_ids:
                continue
            name = MESH_FIELDS[key]
            if name == "color":
                if not re.fullmatch(r"#[\da-fA-F]{6}", value or ""):
                    return no_update, "Enter a colour as #RRGGBB.", *untouched
                value = value.lower()
            elif name == "layer" and value:
                if not Path(value).expanduser().is_file():
                    return no_update, f"No such file: {value}", *untouched
                value = str(Path(value).expanduser().resolve())
            elif name in {"fiber_length", "decimation"} and value is not None and value < (1 if name == "decimation" else 0):
                return no_update, "Enter a non-negative length and a step of at least 1.", *untouched
            updated[name] = value
        if updated == mesh:
            return no_update, "", *untouched
        return {**settings, focus: updated}, "", *untouched
