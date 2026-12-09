"""Shared NIfTI panel geometry, display ranges, and publication figure export."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import nibabel as nib
import numpy as np

PLANES = ("Sagittal", "Coronal", "Axial")
COLORMAPS = ("Viridis", "Magma", "Cividis", "Turbo")


@dataclass
class Panel:
    title: str
    image: np.ndarray
    overlays: list[np.ndarray]
    x: np.ndarray
    y: np.ndarray
    cursor: tuple[float, float]
    bounds: tuple[str, str, str, str]


@dataclass
class Overlay:
    data: np.ndarray
    label: str
    colormap: str
    limits: tuple[float, float]


@dataclass
class Sheet:
    panels: list[Panel]
    overlays: list[Overlay]
    rows: int
    columns: int
    limits: tuple[float, float]


def intensity_limits(data, *, exclude_zero=False, lower=None, upper=None):
    sample = data[::3, ::3, ::3]
    values = sample[np.isfinite(sample)]
    if exclude_zero:
        values = values[values != 0]
    if values.size == 0:
        values = data[np.isfinite(data) & (data != 0)] if exclude_zero else data[np.isfinite(data)]
    lo, hi = map(float, np.percentile(values, [2, 98])) if values.size else (0.0, 1.0)
    if hi <= lo:
        hi = lo + max(abs(lo) * 0.01, 1e-6)
    lo = float(lower) if lower is not None else lo
    hi = float(upper) if upper is not None else hi
    if not np.isfinite([lo, hi]).all() or hi <= lo:
        raise ValueError("Display maximum must be greater than display minimum.")
    return lo, hi


def make_sheet(base, affine, overlays, positions, mode, plane, count, coverage=(15, 85)):
    indices = tuple(round((size - 1) * (pos if pos is not None else 50) / 100)
                    for size, pos in zip(base.shape, positions))
    plane = int(plane)
    if mode == "ortho":
        selections = list(enumerate(indices))
        rows, columns = 1, 3
    elif mode == "lightbox":
        start, stop = [round((base.shape[plane] - 1) * percent / 100) for percent in coverage]
        total = min(stop - start + 1, max(1, int(count or 9)))
        selections = [(plane, int(index)) for index in np.linspace(start, stop, total).round()]
        columns = min(4 if total in (8, 12) else 3, total)
        rows = (total + columns - 1) // columns
    else:
        selections = [(plane, indices[plane])]
        rows, columns = 1, 1

    spacings = nib.affines.voxel_sizes(affine)
    directions = (("L", "R"), ("P", "A"), ("I", "S"))
    aligned = np.all(nib.affines.obliquity(affine) <= 1e-3)
    panels = []
    for axis, index in selections:
        h, v = [i for i in range(3) if i != axis]
        layer_slices = []
        for layer in overlays:
            values = np.take(layer.data, index, axis=axis).T
            layer_slices.append(np.where(np.isfinite(values) & (values != 0), values, np.nan))
        panels.append(Panel(
            f"{PLANES[axis]} · {index}",
            np.take(base, index, axis=axis).T, layer_slices,
            np.arange(base.shape[h]) * spacings[h],
            np.arange(base.shape[v]) * spacings[v],
            (indices[h] * spacings[h], indices[v] * spacings[v]),
            (*directions[h], *directions[v]) if aligned else ("", "", "", ""),
        ))
    return Sheet(panels, overlays, rows, columns, intensity_limits(base)), indices


def plotly_sheet(sheet, *, opacity, colorbars, crosshairs):
    from plotly import graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=sheet.rows, cols=sheet.columns,
        subplot_titles=[panel.title for panel in sheet.panels],
        horizontal_spacing=0.035, vertical_spacing=0.09,
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#10141b", plot_bgcolor="#080a0f",
        height=520 if sheet.rows == 1 else 245 * sheet.rows,
        margin={"l": 12, "r": 22, "t": 43, "b": 14},
    )
    bars = []
    if "base" in colorbars:
        bars.append(("coloraxis", "Base intensity", "Gray", sheet.limits))
    if "overlay" in colorbars:
        for index, layer in enumerate(sheet.overlays, start=2):
            bars.append((f"coloraxis{index}", layer.label, layer.colormap, layer.limits))
    axis_options = {"coloraxis": dict(colorscale="Gray", cmin=sheet.limits[0], cmax=sheet.limits[1], showscale=False)}
    for index, layer in enumerate(sheet.overlays, start=2):
        axis_options[f"coloraxis{index}"] = dict(colorscale=layer.colormap, cmin=layer.limits[0],
                                                cmax=layer.limits[1], showscale=False)
    for index, (axis, label, _, _) in enumerate(bars):
        axis_options[axis].update(showscale=True, colorbar=dict(
            title=dict(text=label, side="right"), thickness=10,
            len=min(.72, .92 / len(bars)), y=1 - (index + .5) / len(bars),
        ))
    fig.update_layout(**axis_options)

    for i, panel in enumerate(sheet.panels):
        row, col = divmod(i, sheet.columns)
        location = {"row": row + 1, "col": col + 1}
        fig.add_trace(go.Heatmap(z=panel.image, x=panel.x, y=panel.y, coloraxis="coloraxis"), **location)
        for index, values in enumerate(panel.overlays, start=2):
            fig.add_trace(go.Heatmap(z=values, x=panel.x, y=panel.y, coloraxis=f"coloraxis{index}",
                                     opacity=opacity, hoverongaps=False), **location)
        if crosshairs:
            fig.add_vline(x=panel.cursor[0], line_color="#70d9ca", line_width=1, **location)
            fig.add_hline(y=panel.cursor[1], line_color="#70d9ca", line_width=1, **location)
        fig.update_xaxes(visible=False, constrain="domain", **location)
        fig.update_yaxes(visible=False, scaleanchor="x" if i == 0 else f"x{i + 1}", **location)
        left, right, lower, upper = panel.bounds
        for x, y, marker in ((.04, .49, left), (.96, .49, right), (.5, .04, lower), (.5, .96, upper)):
            if marker:
                suffix = str(i + 1) if i else ""
                fig.add_annotation(x=x, y=y, xref=f"x{suffix} domain", yref=f"y{suffix} domain",
                                   text=marker, showarrow=False, bgcolor="#10141b", font=dict(size=10))
    return fig


def export_sheet(sheet, *, title="", format="png", dpi=300, opacity=.6, colorbars=(), crosshairs=False, chart=None):
    """Export the current panel arrangement with a white page and consistent color limits."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib import rc_context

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
        _draw_sheet(image_section, sheet, opacity, colorbars, crosshairs)
    if chart is not None:
        from .roi_figures import draw_roi

        draw_roi(chart_section.subplots(), chart)
    if title:
        fig.suptitle(title, fontsize=13, weight="semibold")
    buffer = BytesIO()
    with rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "text.usetex": False}):
        fig.savefig(buffer, format=format, dpi=dpi)
    return buffer.getvalue()


def _draw_sheet(section, sheet, opacity, colorbars, crosshairs):
    axes = section.subplots(sheet.rows, sheet.columns, squeeze=False)
    bars = []
    from matplotlib.cm import ScalarMappable
    for i, ax in enumerate(axes.flat):
        ax.set_axis_off()
        if i >= len(sheet.panels):
            continue
        panel = sheet.panels[i]
        dx = panel.x[1] - panel.x[0] if len(panel.x) > 1 else 1
        dy = panel.y[1] - panel.y[0] if len(panel.y) > 1 else 1
        extent = (-dx / 2, panel.x[-1] + dx / 2, -dy / 2, panel.y[-1] + dy / 2)
        image = ax.imshow(panel.image, cmap="gray", origin="lower", extent=extent,
                          vmin=sheet.limits[0], vmax=sheet.limits[1], interpolation="nearest")
        if i == 0 and "base" in colorbars:
            bars.append((image, "Base intensity"))
        for values, layer in zip(panel.overlays, sheet.overlays):
            overlay = ax.imshow(values, cmap=layer.colormap.lower(), origin="lower", extent=extent,
                                vmin=layer.limits[0], vmax=layer.limits[1], alpha=opacity,
                                interpolation="nearest")
            if i == 0 and "overlay" in colorbars:
                bars.append((ScalarMappable(norm=overlay.norm, cmap=overlay.cmap), layer.label))
        if crosshairs:
            ax.axvline(panel.cursor[0], color="#70d9ca", linewidth=.5)
            ax.axhline(panel.cursor[1], color="#70d9ca", linewidth=.5)
        ax.set_title(panel.title, fontsize=9)
        left, right, lower, upper = panel.bounds
        for x, y, marker in ((.035, .5, left), (.965, .5, right), (.5, .035, lower), (.5, .965, upper)):
            if marker:
                ax.text(x, y, marker, transform=ax.transAxes, fontsize=7, ha="center", va="center",
                        color="white", bbox=dict(facecolor="black", edgecolor="none", pad=1))
    for artist, label in bars:
        colorbar = section.colorbar(artist, ax=list(axes.flat), shrink=.76, fraction=.025, pad=.025)
        colorbar.set_label(label, fontsize=8)
        colorbar.ax.tick_params(labelsize=7)


def overlay_name(path):
    return Path(path).name.removesuffix(".gz").removesuffix(".nii").split("_")[-1]
