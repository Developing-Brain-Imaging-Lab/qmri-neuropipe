"""Shared NIfTI panel geometry, display ranges, and publication figure export."""

from dataclasses import dataclass
from functools import lru_cache
from html import escape
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np

from .viewer_labels import Category, region_outline
from .viewer_volumes import VOLUME_SUFFIXES

PLANES = ("Sagittal", "Coronal", "Axial")
COLORMAPS = ("Viridis", "Magma", "Cividis", "Turbo", "Plasma", "Inferno", "Hot", "Jet", "Coolwarm", "RdBu_r")
BASE_PALETTES = {"Gray": "Grayscale", "Gray_r": "Inverted grayscale", **{name: name for name in COLORMAPS}}


@dataclass
class Panel:
    title: str
    image: np.ndarray
    overlays: list[np.ndarray]
    x: np.ndarray
    y: np.ndarray
    cursor: tuple[float, float]
    bounds: tuple[str, str, str, str]
    axis: int
    index: int
    active: bool


@dataclass
class Overlay:
    data: np.ndarray
    label: str
    colormap: str
    limits: tuple[float, float]
    threshold: float | None = None
    opacity: float | None = None
    colorbar: bool = True
    clip_above: float | None = None
    source: str | None = None
    show_zero: bool = False
    interpolation: str = "nearest"
    categories: tuple[Category, ...] = ()
    outline: bool = False
    mask: bool = False
    invert_mask: bool = False


@dataclass
class Sheet:
    panels: list[Panel]
    overlays: list[Overlay]
    rows: int
    columns: int
    limits: tuple[float, float]
    base_palette: str = "Gray"
    base_reference: tuple[float, float] | None = None
    base_interpolation: str = "nearest"
    mosaic: bool = False


def mpl_palette(name):
    return name if name == "RdBu_r" else name.lower()


@lru_cache(maxsize=64)
def palette_colors(name, samples=32):
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    return tuple(to_hex(color) for color in colormaps[mpl_palette(name)](np.linspace(0, 1, samples)))


def _plotly_palette(name):
    return list(palette_colors(name))


def _categorical_scale(categories):
    return [(edge / len(categories), category.color) for i, category in enumerate(categories) for edge in (i, i + 1)]


def _category_ticks(categories, count):
    positions = np.linspace(0, len(categories) - 1, min(count, len(categories))).round().astype(int)
    return positions, [categories[position] for position in positions]


def _overlay_slice(layer, values):
    visible = np.isfinite(values)
    if not layer.show_zero:
        visible &= values != 0
    if layer.threshold is not None:
        visible &= values >= layer.threshold
    if layer.clip_above is not None:
        visible &= values <= layer.clip_above
    if layer.mask:
        if layer.invert_mask:
            visible = np.isfinite(values) & ~visible
        values = np.zeros(values.shape, dtype=np.uint8)
    elif layer.categories:
        labels = np.array([category.value for category in layer.categories])
        indices = np.searchsorted(labels, values).clip(max=len(labels) - 1)
        visible &= labels[indices] == values
        values = indices
    if layer.outline:
        visible = region_outline(values, visible)
    return np.where(visible, values, np.nan)


def auto_intensity_limits(data, *, exclude_zero=False):
    """2nd-98th percentile bounds of ``data``, before any user override."""
    sample = data[::3, ::3, ::3]
    values = sample[np.isfinite(sample)]
    if exclude_zero:
        values = values[values != 0]
    if values.size == 0:
        values = data[np.isfinite(data) & (data != 0)] if exclude_zero else data[np.isfinite(data)]
    lo, hi = map(float, np.percentile(values, [2, 98])) if values.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + max(abs(lo) * 0.01, 1e-6)
    return lo, hi


def auto_full_limits(data):
    """Finite minimum and maximum of ``data``, before any user override."""
    finite = np.isfinite(data)
    if not finite.any():
        lo, hi = 0.0, 1.0
    else:
        values = data[finite]
        lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        hi = lo + max(abs(lo) * .01, 1e-6)
    return lo, hi


def auto_base_limits(data, mode="robust"):
    """Automatic underlay bounds for a ``base-range`` mode, before any user override."""
    if mode == "full":
        return auto_full_limits(data)
    return auto_intensity_limits(data, exclude_zero=mode == "foreground")


def override_limits(limits, lower=None, upper=None, *, message="Display maximum must be greater than display minimum."):
    """Replace automatic bounds with exact user bounds and check the result."""
    lo = float(lower) if lower is not None else limits[0]
    hi = float(upper) if upper is not None else limits[1]
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError(message)
    return lo, hi


def intensity_limits(data, *, exclude_zero=False, lower=None, upper=None):
    return override_limits(auto_intensity_limits(data, exclude_zero=exclude_zero), lower, upper)


def base_limits_message(mode):
    return "Base maximum must be greater than base minimum." if mode == "full" else "Display maximum must be greater than display minimum."


def base_display_limits(data, mode="robust", lower=None, upper=None, brightness=0, window=100):
    """Resolve the underlay window using automatic bounds or exact overrides."""
    lo, hi = override_limits(auto_base_limits(data, mode), lower, upper, message=base_limits_message(mode))
    return window_limits((lo, hi), brightness, window)


def window_limits(limits, brightness, window):
    lo, hi = limits
    span = hi - lo
    brightness = 0 if brightness is None else float(brightness)
    window = 100 if window is None else float(window)
    if not np.isfinite([brightness, window]).all() or window <= 0:
        raise ValueError("Use a positive window width and a finite brightness.")
    if brightness == 0 and window == 100:
        return lo, hi
    center = lo + span / 2 - span * brightness / 100
    radius = span * window / 200
    return center - radius, center + radius


def position_to_voxel(shape, positions):
    return tuple(round((size - 1) * (pos if pos is not None else 50) / 100)
                 for size, pos in zip(shape, positions, strict=True))


DIRECTIONS = (("L", "R"), ("P", "A"), ("I", "S"))


def slice_panel(image, axis, index, indices, spacings, aligned, overlays=()):
    """Panel for one displayed slice of an RAS-ordered volume.

    ``image`` is the slice transposed (rows = second in-plane axis);
    ``indices`` the current voxel position on each axis. Orientation letters
    are shown only when the grid is not oblique.
    """
    h, v = [i for i in range(3) if i != axis]
    if not np.isfinite(image).all():
        image = np.where(np.isfinite(image), image, np.nan)
    return Panel(
        f"{PLANES[axis]} · {index}",
        image, list(overlays),
        np.arange(image.shape[1]) * spacings[h],
        np.arange(image.shape[0]) * spacings[v],
        (indices[h] * spacings[h], indices[v] * spacings[v]),
        (*DIRECTIONS[h], *DIRECTIONS[v]) if aligned else ("", "", "", ""), axis, index, index == indices[axis],
    )


def make_sheet(base, affine, overlays, positions, mode, plane, count, coverage=(15, 85), *,
               limits=None, base_palette="Gray", ortho_layout="row", lightbox_columns=None,
               base_interpolation="nearest", base_reference=None, ortho_planes=None,
               comparison=None, swipe=50, reverse_slices=False):
    indices = position_to_voxel(base.shape, positions)
    plane = int(plane)
    if mode == "ortho":
        visible = (0, 1, 2) if ortho_planes is None else ortho_planes
        selections = [(axis, index) for axis, index in enumerate(indices) if axis in visible]
        selections = selections or [(plane, indices[plane])]
        total = len(selections)
        columns = {"column": 1, "grid": min(2, total)}.get(ortho_layout, total)
        rows = (total + columns - 1) // columns
    elif mode == "lightbox":
        start, stop = [round((base.shape[plane] - 1) * percent / 100) for percent in coverage]
        total = min(stop - start + 1, max(1, int(count or 9)))
        selections = [(plane, int(index)) for index in np.linspace(start, stop, total).round()]
        if reverse_slices:
            selections.reverse()
        columns = min(lightbox_columns or {8: 4, 9: 5, 12: 4, 16: 4, 20: 5}.get(total, 3), total)
        rows = (total + columns - 1) // columns
    else:
        selections = [(plane, indices[plane])]
        rows, columns = 1, 1

    spacings = nib.affines.voxel_sizes(affine)
    aligned = np.all(nib.affines.obliquity(affine) <= 1e-3)
    panels = []
    for axis, index in selections:
        h, v = [i for i in range(3) if i != axis]
        layer_slices = [_overlay_slice(layer, np.take(layer.data, index, axis=axis).T) for layer in overlays]
        if comparison:
            row, column = np.ogrid[:base.shape[v], :base.shape[h]]
            if comparison == "checker":
                # Use physical square blocks so anisotropic voxels do not distort the pattern.
                block = min(20, max(spacings[h], spacings[v],
                                    min(base.shape[h] * spacings[h], base.shape[v] * spacings[v]) / 4))
                show_overlay = ((row * spacings[v] // block + column * spacings[h] // block) % 2) == 1
            else:
                show_overlay = column >= base.shape[h] * swipe / 100
            layer_slices = [np.where(show_overlay, values, np.nan) for values in layer_slices]
        image = np.take(base, index, axis=axis).T
        panels.append(slice_panel(image, axis, index, indices, spacings, aligned, layer_slices))
    return Sheet(panels, overlays, rows, columns, limits or intensity_limits(base), base_palette,
                 base_reference, base_interpolation, mode == "lightbox"), indices


def panel_extent(sheet, panel, index):
    dx = float(panel.x[1] - panel.x[0]) if len(panel.x) > 1 else 1.0
    dy = float(panel.y[1] - panel.y[0]) if len(panel.y) > 1 else 1.0
    x, y = -dx / 2, -dy / 2
    if sheet.mosaic:
        row, column = divmod(index, sheet.columns)
        x += column * len(panel.x) * dx
        y += (sheet.rows - 1 - row) * len(panel.y) * dy
    return x, x + len(panel.x) * dx, y, y + len(panel.y) * dy


def plotly_sheet(sheet, *, opacity, colorbars, crosshairs, colorbar_position="right", colorbar_ticks=5,
                 base_label="Base intensity", show_orientation=True, show_hover_values=True):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots() if sheet.mosaic else make_subplots(
        rows=sheet.rows, cols=sheet.columns, subplot_titles=[panel.title for panel in sheet.panels],
        horizontal_spacing=0.035, vertical_spacing=0.09,
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#080a0f",
        height=520 if sheet.rows == 1 else 245 * sheet.rows,
        margin={"l": 12, "r": 22, "t": 43, "b": 14},
    )
    bars = []
    if "base" in colorbars:
        bars.append(("coloraxis", base_label, sheet.limits, ()))
    if "overlay" in colorbars:
        for index, layer in enumerate(sheet.overlays, start=2):
            if layer.colorbar:
                bars.append((f"coloraxis{index}", layer.label, layer.limits, layer.categories))
    axis_options = {"coloraxis": dict(colorscale=_plotly_palette(sheet.base_palette),
                                     cmin=sheet.limits[0], cmax=sheet.limits[1], showscale=False)}
    for index, layer in enumerate(sheet.overlays, start=2):
        colors = _categorical_scale(layer.categories) if layer.categories else _plotly_palette(layer.colormap)
        axis_options[f"coloraxis{index}"] = dict(colorscale=colors, cmin=layer.limits[0],
                                                cmax=layer.limits[1], showscale=False)
    for index, (axis, label, limits, categories) in enumerate(bars):
        count = len(bars)
        horizontal = colorbar_position == "bottom"
        layout = dict(orientation="h", x=(index + .5) / count, xanchor="center", y=-.06, yanchor="top",
                      len=.88 / count) if horizontal else dict(
            len=min(.72, .90 / count), y=1 - (index + .5) / count,
        )
        ticks = dict(tickvals=np.linspace(*limits, colorbar_ticks), tickformat=".5~g")
        if categories:
            positions, labels = _category_ticks(categories, colorbar_ticks)
            ticks = dict(tickvals=positions, ticktext=[escape(entry.name) for entry in labels])
        axis_options[axis].update(showscale=True, colorbar=dict(
            title=dict(text=label, side="top" if horizontal else "right"), thickness=11,
            ticks="outside", **ticks, **layout,
        ))
    if bars and colorbar_position == "bottom":
        fig.update_layout(margin_b=77)
    fig.update_layout(**axis_options)

    if sheet.mosaic:
        fig.update_layout(margin_t=12)
        fig.update_xaxes(visible=False, constrain="domain")
        fig.update_yaxes(visible=False, scaleanchor="x", constrain="domain")

    for i, panel in enumerate(sheet.panels):
        row, col = divmod(i, sheet.columns)
        location = {"row": 1, "col": 1} if sheet.mosaic else {"row": row + 1, "col": col + 1}
        meta = {"plane": panel.axis, "slice": panel.index, "extent": [float(panel.x[-1]), float(panel.y[-1])]}
        x, y = panel.x, panel.y
        if sheet.mosaic:
            left, right, bottom, top = panel_extent(sheet, panel, i)
            ox = (left + right - panel.x[-1]) / 2
            oy = (bottom + top - panel.y[-1]) / 2
            x, y = x + ox, y + oy
            meta.update(offset=[ox, oy], tile=[left, right, bottom, top])
            fig.add_annotation(x=left, y=top, xshift=4, yshift=-4, xanchor="left", yanchor="top",
                               text=str(panel.index), showarrow=False, bgcolor="#10141b",
                               font=dict(size=10, color="#8cf5df" if panel.active else "#eef4f8"))
        hover = dict(hovertemplate="%{z:.5g}<extra></extra>") if show_hover_values else dict(hoverinfo="none")
        fig.add_trace(go.Heatmap(z=panel.image, x=x, y=y, coloraxis="coloraxis", meta=meta,
                                 zsmooth="best" if sheet.base_interpolation == "linear" else False,
                                 **hover), **location)
        for index, (values, layer) in enumerate(zip(panel.overlays, sheet.overlays, strict=True), start=2):
            layer_hover = hover
            if layer.categories and show_hover_values:
                ids = np.array([entry.value for entry in layer.categories])
                indices = np.nan_to_num(values).astype(int)
                layer_hover = dict(customdata=ids[indices], hovertemplate="Label %{customdata:.0f}<extra>%{fullData.name}</extra>")
            fig.add_trace(go.Heatmap(z=values, x=x, y=y, coloraxis=f"coloraxis{index}",
                                     opacity=opacity if layer.opacity is None else layer.opacity,
                                     hoverongaps=False, meta={**meta, "layer": layer.source}, name=layer.label,
                                     zsmooth="best" if layer.interpolation == "linear" else False, **layer_hover), **location)
        if sheet.mosaic:
            if crosshairs and panel.active:
                cx, cy = panel.cursor[0] + ox, panel.cursor[1] + oy
                fig.add_shape(type="line", x0=cx, x1=cx, y0=bottom, y1=top, line=dict(color="#70d9ca", width=1))
                fig.add_shape(type="line", x0=left, x1=right, y0=cy, y1=cy, line=dict(color="#70d9ca", width=1))
            if show_orientation and i == 0:
                for px, py, marker in ((left, oy + panel.y[-1] / 2, panel.bounds[0]),
                                       (right, oy + panel.y[-1] / 2, panel.bounds[1]),
                                       (ox + panel.x[-1] / 2, bottom, panel.bounds[2]),
                                       (ox + panel.x[-1] / 2, top, panel.bounds[3])):
                    if marker:
                        fig.add_annotation(x=px, y=py, text=marker, showarrow=False, bgcolor="#10141b",
                                           font=dict(size=10))
            continue
        if crosshairs and panel.active:
            fig.add_vline(x=panel.cursor[0], line_color="#70d9ca", line_width=1, **location)
            fig.add_hline(y=panel.cursor[1], line_color="#70d9ca", line_width=1, **location)
        fig.update_xaxes(visible=False, constrain="domain", **location)
        fig.update_yaxes(visible=False, scaleanchor="x" if i == 0 else f"x{i + 1}", **location)
        left, right, lower, upper = panel.bounds
        for x, y, marker in ((.04, .49, left), (.96, .49, right), (.5, .04, lower), (.5, .96, upper)):
            if show_orientation and marker:
                suffix = str(i + 1) if i else ""
                fig.add_annotation(x=x, y=y, xref=f"x{suffix} domain", yref=f"y{suffix} domain",
                                   text=marker, showarrow=False, bgcolor="#10141b", font=dict(size=10))
    return fig


def export_sheet(sheet, *, title="", format="png", dpi=300, opacity=.6, colorbars=(), crosshairs=False,
                 chart=None, colorbar_position="right", colorbar_ticks=5, base_label="Base intensity",
                 show_orientation=True):
    """Export the current panel arrangement with a white page and consistent color limits."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if format not in {"png", "svg", "pdf"} or dpi not in {300, 600}:
        raise ValueError("Choose PNG, SVG, or PDF at 300 or 600 dpi.")
    if sheet is None and chart is None:
        raise ValueError("Select images or an ROI plot to export.")
    width = min(12, max(4.5, sheet.columns * 2.75)) if sheet is not None else 6
    image_height = max(2.75, 2.55 * sheet.rows) if sheet is not None else 0
    chart_height = 3.1 if chart is not None else 0
    fig = Figure(figsize=(width, image_height + chart_height),
                 facecolor="white", layout="constrained")
    FigureCanvasAgg(fig)
    if sheet is not None and chart is not None:
        image_section, chart_section = fig.subfigures(2, 1, height_ratios=(image_height, chart_height))
        image_section.suptitle("A   MRI slices", x=.015, ha="left", fontsize=10, weight="bold")
        chart_section.suptitle("B   ROI plot", x=.015, ha="left", fontsize=10, weight="bold")
    else:
        image_section = chart_section = fig
    if sheet is not None:
        _draw_sheet(image_section, sheet, opacity, colorbars, crosshairs, colorbar_position, colorbar_ticks,
                    base_label, show_orientation)
    if chart is not None:
        from .roi_figures import draw_roi

        draw_roi(chart_section.subplots(), chart)
    if title:
        fig.suptitle(title, fontsize=13, weight="semibold")
    buffer = BytesIO()
    with rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "text.usetex": False}):
        fig.savefig(buffer, format=format, dpi=dpi)
    return buffer.getvalue()


def _draw_sheet(section, sheet, opacity, colorbars, crosshairs, colorbar_position="right", colorbar_ticks=5,
                base_label="Base intensity", show_orientation=True):
    axes = section.subplots(1, 1, squeeze=False) if sheet.mosaic else section.subplots(sheet.rows, sheet.columns, squeeze=False)
    bars = []
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import ListedColormap
    for ax in axes.flat:
        ax.set_axis_off()
    for i, panel in enumerate(sheet.panels):
        ax = axes.flat[0 if sheet.mosaic else i]
        extent = panel_extent(sheet, panel, i)
        image = ax.imshow(panel.image, cmap=mpl_palette(sheet.base_palette), origin="lower", extent=extent,
                          vmin=sheet.limits[0], vmax=sheet.limits[1],
                          interpolation="bilinear" if sheet.base_interpolation == "linear" else "nearest")
        if i == 0 and "base" in colorbars:
            bars.append((image, base_label, ()))
        for values, layer in zip(panel.overlays, sheet.overlays, strict=True):
            palette = ListedColormap([entry.color for entry in layer.categories]) if layer.categories else mpl_palette(layer.colormap)
            overlay = ax.imshow(values, cmap=palette, origin="lower", extent=extent,
                                vmin=layer.limits[0], vmax=layer.limits[1], alpha=opacity if layer.opacity is None else layer.opacity,
                                interpolation="bilinear" if layer.interpolation == "linear" else "nearest")
            if i == 0 and "overlay" in colorbars and layer.colorbar:
                bars.append((ScalarMappable(norm=overlay.norm, cmap=overlay.cmap), layer.label, layer.categories))
        if sheet.mosaic:
            left, right, bottom, top = extent
            ox = (left + right - panel.x[-1]) / 2
            oy = (bottom + top - panel.y[-1]) / 2
            if crosshairs and panel.active:
                ax.vlines(panel.cursor[0] + ox, bottom, top, color="#70d9ca", linewidth=.5)
                ax.hlines(panel.cursor[1] + oy, left, right, color="#70d9ca", linewidth=.5)
            ax.annotate(str(panel.index), (left, top), xytext=(3, -3), textcoords="offset points",
                        va="top", color="#8cf5df" if panel.active else "white", fontsize=7,
                        bbox=dict(facecolor="#10141b", edgecolor="none", pad=1))
            if show_orientation and i == 0:
                for x, y, marker in zip((left, right, (left + right) / 2, (left + right) / 2),
                                        ((bottom + top) / 2, (bottom + top) / 2, bottom, top), panel.bounds, strict=False):
                    if marker:
                        ax.text(x, y, marker, color="white", fontsize=7, ha="center", va="center",
                                bbox=dict(facecolor="#10141b", edgecolor="none", pad=1))
            continue
        if crosshairs and panel.active:
            ax.axvline(panel.cursor[0], color="#70d9ca", linewidth=.5)
            ax.axhline(panel.cursor[1], color="#70d9ca", linewidth=.5)
        ax.set_title(panel.title, fontsize=9)
        left, right, lower, upper = panel.bounds
        for x, y, marker in ((.035, .5, left), (.965, .5, right), (.5, .035, lower), (.5, .965, upper)):
            if show_orientation and marker:
                ax.text(x, y, marker, transform=ax.transAxes, fontsize=7, ha="center", va="center",
                        color="white", bbox=dict(facecolor="black", edgecolor="none", pad=1))
    if sheet.mosaic:
        axes.flat[0].autoscale()
    for artist, label, categories in bars:
        ticks = np.linspace(*artist.get_clim(), colorbar_ticks)
        if categories:
            ticks, labels = _category_ticks(categories, colorbar_ticks)
        colorbar = section.colorbar(artist, ax=list(axes.flat), location=colorbar_position,
                                    ticks=ticks,
                                    shrink=.76, fraction=.04, pad=.045)
        colorbar.set_label(label, fontsize=8)
        if categories:
            colorbar.set_ticklabels([entry.name for entry in labels])
        colorbar.ax.tick_params(labelsize=7)


def overlay_name(path):
    name = Path(path).name
    for extension in VOLUME_SUFFIXES:
        if name.lower().endswith(extension):
            return name[:-len(extension)].split("_")[-1]
    return name.split("_")[-1]
