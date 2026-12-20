"""Local browser interface for running NeuroPipe and reviewing NIfTI derivatives."""

import shlex
import sys
import sysconfig
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from shutil import which
from time import monotonic_ns
from urllib.parse import urlsplit

import nibabel as nib
import numpy as np

from qmri_neuropipe.io.bids import get_entities_from_path, select_participants_sessions

from .dmri.qc_review import save_review
from .roi_figures import (
    build_roi_chart,
    find_roi_tables,
    plotly_roi,
    read_roi_tables,
    series_options,
)
from .viewer_cache import budget_cache
from .viewer_canvas import VolumeRegistry, canvas_spec, register_canvas_routes
from .viewer_icons import icon_css
from .viewer_interaction import VIEWER_INTERACTION
from .viewer_labels import (
    Category,
    checked_color,
    label_color,
    label_ids,
    parse_label_selection,
    read_label_table,
)
from .viewer_layout import register_viewer_layout, viewer_layout
from .viewer_panels import (
    BASE_PALETTES,
    COLORMAPS,
    PLANES,
    Overlay,
    Sheet,
    auto_base_limits,
    auto_intensity_limits,
    base_limits_message,
    export_sheet,
    make_sheet,
    overlay_name,
    override_limits,
    plotly_sheet,
    position_to_voxel,
    window_limits,
)
from .viewer_volumes import (
    file_geometry,
    is_viewer_image,
    open_volume,
    same_voxel_grid,
    volume_geometry,
    volume_signature,
)
from .workbench_analysis import analysis_layout, register_analysis
from .workbench_config import builder_css, builder_layout, register_builder
from .workbench_desktop import add_native_pickers
from .workbench_discovery import session_file_options
from .workbench_group import group_layout, register_group
from .workbench_jobs import JobQueue, read_log_tail
from .workbench_print import print_layout, register_print_view
from .workbench_qc import qc_layout, register_qc
from .workbench_study import register_study, study_layout
from .workbench_synthetic import register_synthetic, synthetic_layout
from .workbench_tractometry import register_tractometry, tractometry_layout
from .workbench_viewer import (
    jump_to_location,
    layer_palette,
    register_image_picker,
    register_overlay_controls,
    volume_histogram,
)

_PIPELINES = {"dmri": "Diffusion", "anat": "Anatomical", "relaxometry": "Relaxometry"}


def _selection(value):
    if not value:
        raise ValueError("Select a participant and session.")
    subject, _, session = value.partition("/")
    if not subject.isascii() or not subject.isalnum() or (
        session and (not session.isascii() or not session.isalnum())
    ):
        raise ValueError("Participant and session labels must be alphanumeric.")
    return subject, session or None


def _command(bids, config, output, work, models, selection, pipeline, execution, image):
    subject, session = _selection(selection)
    if not bids or not Path(bids).expanduser().is_dir():
        raise ValueError("Enter an existing BIDS directory.")
    participant_dir = Path(bids).expanduser() / f"sub-{subject}"
    if session:
        participant_dir /= f"ses-{session}"
    if not participant_dir.is_dir():
        raise ValueError("The selected participant/session is absent from the BIDS directory.")
    if not config or not Path(config).expanduser().is_file():
        raise ValueError("Enter an existing NeuroPipe configuration file.")
    if not output:
        raise ValueError("Enter a derivatives output directory.")
    if pipeline not in _PIPELINES and pipeline != "config":
        raise ValueError("Select a pipeline.")
    if execution == "container":
        if not image or not image.strip():
            raise ValueError("Enter a container image path or URI.")
        image = image.strip()
        if "://" not in image:
            image = str(Path(image).expanduser().resolve())
            if not Path(image).is_file():
                raise ValueError("The container image file does not exist.")
        command = [sys.executable, "-m", "qmri_neuropipe.container_runner", "--container-image", image]
    else:
        launcher = which("qneuro", path=sysconfig.get_path("scripts"))
        command = [launcher, "run"] if launcher else [sys.executable, "-m", "qmri_neuropipe.qneuro", "run"]
    for flag, value in (
        ("--config", config), ("--bids-dir", bids), ("--output-dir", output),
        ("--work-dir", work), ("--models-dir", models),
    ):
        if value:
            command.extend([flag, str(Path(value).expanduser().resolve())])
    if pipeline != "config":
        command.extend(["--pipeline", pipeline])
    command.extend(["--participant-label", subject])
    if session:
        command.extend(["--session-label", session])
    return command


def _study_images(selection, *roots):
    subject, session = _selection(selection)
    return session_file_options(roots, subject, session, is_viewer_image)


def open_viewer_images(paths):
    """Open local volumes independently of BIDS discovery."""
    images = []
    entries = paths.splitlines() if isinstance(paths, str) else paths or ()
    for entry in entries:
        if not entry.strip():
            continue
        path = Path(entry.strip()).expanduser().resolve()
        if not is_viewer_image(path) or not path.is_file():
            raise ValueError(f"Choose an existing NIfTI, FreeSurfer, or MRtrix volume: {path}")
        image = open_volume(path)
        shape = image.shape
        if len(shape) not in (3, 4) or not all(shape):
            raise ValueError(f"Choose a nonempty 3D or 4D volume: {path.name}")
        volume_geometry(image)
        images.append(str(path))
    if not images:
        raise ValueError("Choose an image or enter a volume path.")
    return list(dict.fromkeys(images))


@budget_cache(maxsize=8)
def _volume(path, volume, version):
    image = open_volume(path)
    if len(image.shape) not in (3, 4):
        raise ValueError("The viewer supports 3D and 4D volumes.")
    index = min(max(int(volume or 0), 0), image.shape[3] - 1) if len(image.shape) == 4 else 0
    geometry = volume_geometry(image)
    data = image.dataobj[..., index] if len(image.shape) == 4 else np.asanyarray(image.dataobj)
    return nib.orientations.apply_orientation(data, geometry.orientation), geometry.display_affine


def _load_volume(path, volume):
    resolved, version = volume_signature(path)
    return _volume(resolved, int(volume or 0), version)


@budget_cache(maxsize=4)
def _resampled_overlay(path, frame, version, shape, affine_values, order):
    from scipy.ndimage import affine_transform

    data, affine = _volume(path, frame, version)
    dtype = np.result_type(data.dtype, np.float32)
    source = data.astype(dtype, copy=False)
    finite = np.isfinite(source)
    # scipy samples from the source at each output voxel centre.
    transform = np.linalg.solve(affine, np.asarray(affine_values).reshape(4, 4))
    # Remove numerical residue near integer mappings without accumulating it
    # over the field of view or dropping boundary voxel centres.
    integer = np.rint(transform)
    extent = np.maximum((*shape, 1), 1)
    transform = np.where(np.abs(transform - integer) * extent < 1e-5, integer, transform)
    if finite.all():
        aligned = affine_transform(source, transform, output_shape=shape, order=order, cval=np.nan)
    else:
        aligned = affine_transform(np.where(finite, source, 0), transform, output_shape=shape, order=order, cval=np.nan)
        support = affine_transform(finite.astype(np.float32), transform, output_shape=shape, order=order, cval=0)
        # Accept a finite voxel next to missing data at an exact voxel centre.
        # Mask samples that actually interpolate across missing input.
        aligned[support < 1 - 1e-6] = np.nan
    if not np.isfinite(aligned).any():
        raise ValueError("No finite overlay data overlaps the base grid.")
    return aligned


# Automatic display bounds (percentiles or min/max) need a pass over the whole
# volume. They depend only on the file, frame and grid, so they are cached and
# cursor moves or display tweaks do not recompute them.
@lru_cache(maxsize=64)
def _auto_base_limits(path, frame, version, mode):
    return auto_base_limits(_volume(path, frame, version)[0], mode)


@lru_cache(maxsize=64)
def _auto_overlay_limits(path, frame, version, exclude_zero):
    return auto_intensity_limits(_volume(path, frame, version)[0], exclude_zero=exclude_zero)


@lru_cache(maxsize=32)
def _auto_resampled_limits(path, frame, version, shape, affine_values, order, exclude_zero):
    data = _resampled_overlay(path, frame, version, shape, affine_values, order)
    return auto_intensity_limits(data, exclude_zero=exclude_zero)


@lru_cache(maxsize=16)
def _volume_label_ids(path, frame, version):
    data, _ = _volume(path, frame, version)
    return label_ids(data)


def _layer_categories(path, frame, layer):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    ids = _volume_label_ids(str(resolved), frame, (stat.st_mtime_ns, stat.st_size))
    table = read_label_table(layer["lut"]) if layer.get("lut") else {}
    selected = set(parse_label_selection(layer.get("label_ids")))
    return tuple(table.get(value) or Category(value, str(value), label_color(value)) for value in ids
                 if (layer.get("show_zero") or value != 0) and (not selected or value in selected))


def sample_label(value):
    return str(value) if np.isfinite(value) else "No finite sample"


def _review(base_path, overlay_paths, volume, positions, mode, plane, count, settings,
            coverage=(15, 85), *, base_mode="robust", base_min=None, base_max=None, base_palette="Gray",
            brightness=0, window=100, readouts=("voxel", "world", "values"), ortho_layout="row",
            lightbox_columns=None, base_interpolation="nearest", ortho_planes=None,
            comparison=None, comparison_path=None, swipe=50, reverse_slices=False, panels=True):
    """Resolve the displayed layers and cursor readout.

    ``panels=False`` skips cutting slice images (the GPU canvas draws its own)
    and returns a sheet without panels; limits, layers and text are the same.
    """
    base, affine = _load_volume(base_path, volume)
    warnings, layers = [], []
    notes = list(file_geometry(base_path).notes)
    base_space = get_entities_from_path(base_path).get("space")
    sources = [overlay_paths] if isinstance(overlay_paths, str) else overlay_paths or []
    for index, path in enumerate(sources):
        if comparison and path != comparison_path:
            continue
        layer = (settings or {}).get(path, {})
        if not layer.get("visible", True) or path == base_path:
            continue
        if layer.get("display") == "vector":
            notes.append(f"{Path(path).name}: vector (RGB) display is shown on the GPU canvas")
            continue
        try:
            overlay_space = get_entities_from_path(path).get("space")
            if base_space and overlay_space and base_space != overlay_space:
                raise ValueError("Image space labels differ. Select an overlay in the same space.")
            frame = layer.get("volume", 0)
            data, overlay_affine = _load_volume(path, frame)
            display = layer.get("display", "continuous")
            mask = display == "mask"
            show_zero = layer.get("show_zero", False)
            categories = ()
            if display == "labels":
                categories = _layer_categories(path, frame, layer)
                if not categories:
                    raise ValueError("No selected labels are present in this frame.")
            elif mask:
                categories = (Category(1, "Mask", checked_color(layer.get("mask_color") or "#42cbb7")),)
            palette = layer.get("palette") or layer_palette(index)
            if palette not in COLORMAPS:
                raise ValueError("Select an overlay palette.")
            threshold = layer.get("threshold")
            clip_above = layer.get("clip_above")
            if any(bound is not None and not np.isfinite(bound) for bound in (threshold, clip_above)):
                raise ValueError("Enter finite overlay clipping bounds.")
            if not same_voxel_grid(base.shape, affine, data.shape, overlay_affine):
                grid = layer.get("grid")
                if grid not in {"nearest", "linear"}:
                    raise ValueError("Image grids differ. Enable display resampling if already aligned.")
                resolved = Path(path).resolve()
                stat = resolved.stat()
                order = int(grid == "linear" and not categories)
                resample = (str(resolved), frame, (stat.st_mtime_ns, stat.st_size), base.shape,
                            tuple(affine.ravel()), order)
                data = _resampled_overlay(*resample)
                auto_range = partial(_auto_resampled_limits, *resample, not show_zero)
                notes.append(f"{Path(path).name} resampled for display ({'linear' if order else 'nearest'})")
            else:
                overlay_file, overlay_version = volume_signature(path)
                auto_range = partial(_auto_overlay_limits, overlay_file, int(frame or 0), overlay_version, not show_zero)
            if comparison and categories:
                raise ValueError("Choose a visible intensity overlay for comparison.")
            layer_range = ((-.5, len(categories) - .5) if categories else
                           override_limits(auto_range(), layer.get("lower"), layer.get("upper")))
            notes.extend(f"{Path(path).name}: {note}" for note in file_geometry(path).notes)
            layers.append(Overlay(data, layer.get("label") or overlay_name(path), palette, layer_range, threshold,
                                  opacity=layer.get("opacity", 60) / 100, colorbar=layer.get("colorbar", True),
                                  clip_above=clip_above, source=path, show_zero=show_zero,
                                  interpolation="nearest" if categories else layer.get("interpolation", "nearest"),
                                  categories=categories, outline=bool(categories and layer.get("outline")),
                                  mask=mask, invert_mask=layer.get("invert_mask", False)))
        except (OSError, ValueError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            warnings.append(f"{Path(path).name}: {exc}")
    if comparison:
        if layers:
            layers = [replace(layers[0], colormap="Gray", opacity=1, threshold=None, clip_above=None,
                              show_zero=True, interpolation="nearest")]
            notes.append(f"{'Checkerboard' if comparison == 'checker' else 'Swipe'} · {layers[0].label}")
        elif not warnings:
            warnings.append("Choose a visible intensity layer in Layers for comparison.")
    if base_palette not in BASE_PALETTES:
        raise ValueError("Select a base image palette.")
    base_file, base_version = volume_signature(base_path)
    range_frame = 0 if base_mode == "first" else int(volume or 0)
    reference = override_limits(_auto_base_limits(base_file, range_frame, base_version, base_mode),
                                base_min, base_max, message=base_limits_message(base_mode))
    limits = window_limits(reference, brightness, window)
    if panels:
        sheet, indices = make_sheet(base, affine, layers, positions, mode, plane, count, coverage,
                                    limits=limits, base_palette=base_palette, base_reference=reference,
                                    ortho_layout=ortho_layout, lightbox_columns=lightbox_columns,
                                    base_interpolation=base_interpolation, ortho_planes=ortho_planes,
                                    comparison=comparison, swipe=swipe, reverse_slices=reverse_slices)
    else:
        indices = position_to_voxel(base.shape, positions)
        sheet = Sheet([], layers, 0, 0, limits, base_palette, reference, base_interpolation, mode == "lightbox")
    space = base_space or "Unspecified"
    info = [f"Space: {space}"]
    if "voxel" in readouts:
        info.append(f"Voxel index (0-based, displayed grid): {', '.join(map(str, indices))}")
    if "world" in readouts:
        world = nib.affines.apply_affine(affine, indices)
        info.append("RAS coordinates (mm): " + ", ".join(f"{value:.1f}" for value in world))
    if "values" in readouts:
        info.append(f"Base {sample_label(base[indices])}")
        for layer in layers:
            value = layer.data[indices]
            category = next((entry for entry in layer.categories if entry.value == value), None) if not layer.mask else None
            name = f" ({category.name})" if category and category.name != str(category.value) else ""
            info.append(f"{layer.label} {sample_label(value)}{name}")
    info.append(f"Base window {limits[0]:.5g} to {limits[1]:.5g}")
    if np.any(nib.affines.obliquity(affine) > 1e-3):
        info.append("Oblique acquisition shown in voxel planes")
    return sheet, " · ".join([*info, *notes, *warnings]), warnings



# Page shell: global styles for every Workbench page. The viewer's
# interaction script and icon styles are added by ``_index_string``.
_INDEX_TEMPLATE = """<!doctype html>
<html lang="en"><head>{%metas%}<title>{%title%}</title>{%favicon%}{%css%}
<style>
*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:14px system-ui,sans-serif}
main{max-width:1560px;margin:auto;padding:25px 32px}header{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #293342;padding-bottom:18px;margin-bottom:22px}
header h1{font-size:24px;margin:0;letter-spacing:-.035em;display:flex;align-items:center;white-space:pre}
.app-logo{width:34px;height:34px;flex:none;margin-right:10px}header h1 span{color:#7ee3d1}
h2{margin:0 0 15px;font-size:18px}h3{font-size:13px;margin:0 0 10px;color:#e3edf4}p{line-height:1.4}
label{display:block;color:#a5b6c8;margin:11px 0 5px;font-size:12px;font-weight:600}
.workspace{display:grid;grid-template-columns:minmax(225px,290px) minmax(0,1fr);gap:18px}
section,aside,.panel{background:#151c26;border:1px solid #2a3545;border-radius:11px;padding:17px;min-width:0}
#slices,#synthetic-preview{position:relative}
:is(#slices,#synthetic-preview) .slice-cursor-preview{position:absolute;inset:0;width:100%;height:100%;pointer-events:none;z-index:1;stroke:#70d9ca;stroke-width:1}
:is(#slices,#synthetic-preview) .slice-cursor-dragging .shapelayer{visibility:hidden}
#synthetic-preview .nsewdrag{cursor:crosshair}
button:focus-visible,summary:focus-visible{outline:2px solid #84e1d0;outline-offset:2px}
.viewer-tab{overflow:auto;overscroll-behavior:contain;padding:10px 14px 18px;min-height:0}
.viewer-tab[hidden]{display:none}.viewer-tab section{padding:0;border:0;background:none}
#slices{min-height:0;height:100%}
input:not([type=radio]):not([type=checkbox]){width:100%;background:#0d131d;color:#eef4f7;border:1px solid #344459;border-radius:6px;padding:8px}
button{margin:10px 8px 0 0;padding:8px 13px;border:1px solid #3e5460;border-radius:6px;background:#1d313a;color:#a6f0e3;font-weight:650;cursor:pointer}
button.primary{background:#87e6d4;color:#09251f;border-color:#87e6d4} button:hover{filter:brightness(1.12)}
button:disabled{opacity:.5;cursor:default;filter:none}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#0d131d;color:#b9cbd6;padding:12px;border-radius:6px;max-height:240px;overflow:auto}
.yaml-source{width:100%;min-height:410px;background:#0d131d;color:#e6edf3;border:1px solid #344459;
border-radius:7px;padding:12px;font:14px/1.5 ui-monospace,monospace;resize:vertical}
.analysis-columns{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:18px}
.analysis-image{width:100%;height:auto}.analysis-preview{overflow:auto;margin-top:12px}
.analysis-preview td,.analysis-preview th{padding:5px;border-bottom:1px solid #304353;text-align:left}
@media(max-width:950px){.analysis-columns{grid-template-columns:1fr}}
.file-picker{display:flex;gap:8px;align-items:center}.file-picker button{margin:0;flex:none}
.viewer-paths{min-height:58px;font-size:12px}
#synthetic-view{grid-template-columns:minmax(240px,280px) minmax(0,1fr);gap:12px}
.synthetic-sidebar h3{margin:12px 0 4px;font-size:13px}
.synthetic-main{display:flex;flex-direction:column;min-width:0;min-height:0;padding:8px 10px;height:calc(100vh - 96px);box-sizing:border-box}
.synthetic-bar{display:grid;grid-template-columns:repeat(auto-fill,minmax(250px,1fr));gap:4px 16px;align-items:center;
padding-bottom:6px;border-bottom:1px solid #2a323d}
.synthetic-sequence{display:grid;grid-template-columns:70px minmax(0,1fr);gap:6px;align-items:center}
.synthetic-sequence label{margin:0;font-size:12px}
.synthetic-help{grid-column:1/-1;margin:0;font-size:11px}.synthetic-help:empty{display:none}
.synthetic-parameter{display:grid;grid-template-columns:88px minmax(60px,1fr) 70px;gap:6px;align-items:center}
.synthetic-parameter[hidden]{display:none}
.synthetic-parameter label{margin:0;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.synthetic-parameter .rc-slider{margin:0}.synthetic-parameter .dash-slider-container,.synthetic-slice .dash-slider-container{padding:0}
.synthetic-number{width:70px;padding:3px 6px;font-size:12px}
.synthetic-section{margin-top:10px;padding-top:8px;border-top:1px solid #2a323d}
.synthetic-section>summary{font-weight:700;font-size:13px;cursor:pointer}
#synthetic-browser{margin-top:8px}
.synthetic-tools{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:6px}.synthetic-tools>[hidden]{display:none}
.synthetic-slice{display:grid;grid-template-columns:64px minmax(0,1fr);gap:4px;align-items:center}
.synthetic-slice label{margin:0;font-size:12px}
.synthetic-actions{margin:8px 0}
.job-table{width:100%;border-collapse:collapse;font-size:12px}.job-table td,.job-table th{padding:4px 6px;border-bottom:1px solid #304353;text-align:left}
.viewer-picker-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
.viewer-file-list{max-height:190px;min-height:42px;overflow:auto;background:#10141b;border:1px solid #344459;border-radius:7px;padding:0 10px}
.viewer-file-list label{overflow-wrap:anywhere;color:#e6edf3}.viewer-file-list input{margin-right:8px;accent-color:#84e1d0}
.viewer-palette-option{display:inline-flex;align-items:center;gap:8px;min-width:0}
.viewer-palette-ramp{display:inline-block;width:76px;height:13px;flex:none;border:1px solid #8695a5;border-radius:3px}
.viewer-region-key{max-height:190px;overflow:auto}
.viewer-region-key ul{padding:0;list-style:none}.viewer-region-key li{display:flex;align-items:center;gap:8px;margin-bottom:5px}
.viewer-region-chip{display:inline-block;width:14px;height:14px;flex:none;border-radius:3px;border:1px solid #8695a5}
.yaml-diff{max-height:340px}.diff-add{color:#9ee7b8}.diff-remove{color:#ffb3ac}
.yaml-sub{margin-left:12px;padding-left:10px;border-left:2px solid #2b3a4d}
.yaml-more{margin:4px 0 8px 12px}.yaml-more>summary{font-size:12px;color:#9fb3c8;cursor:pointer}
.yaml-more[open]>summary{margin-bottom:4px}
.yaml-reference{max-height:280px;overflow:auto;margin:6px 0}
.yaml-reference table{width:100%;border-collapse:collapse;font-size:12px}
.yaml-reference th{position:sticky;top:0;background:#151d29;text-align:left}
.yaml-reference th,.yaml-reference td{padding:3px 6px;border-bottom:1px solid #263243;vertical-align:top}
.yaml-reference td:first-child{white-space:nowrap}
.sliders,.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.note{color:#a5b6c8;overflow-wrap:anywhere;font-size:12px;padding:8px 12px;min-height:32px}
.controls{display:grid;gap:10px}.choices{display:flex;gap:10px;flex-wrap:wrap}.choices label{margin:4px 0;color:#d8e6ee}
.nav{display:flex;gap:14px}.nav label{margin:0;font-size:14px}.nav input,.choices input{accent-color:#84e1d0;margin-right:4px}
.nav label{background:#202e40;color:#eaf2fa}.nav label:hover{background:#30445b}
.nav label,.layout-choices label{border:1px solid #45596f;padding:7px 10px;border-radius:7px;cursor:pointer}
.nav label:has(input:checked){background:#9af2df;color:#102923;border-color:#9af2df}
.layout-choices label:has(input:checked){background:#234441;color:#a1f3e4}
.nav input,.layout-choices input{position:absolute;opacity:0}.nav label:focus-within,.layout-choices label:focus-within{outline:2px solid #84e1d0}
summary{color:#c8dce5;cursor:pointer;margin-top:12px}.divider{height:1px;background:#2a3545;margin:15px 0}
.Select-control,.Select-menu-outer,button.dash-dropdown,.dash-dropdown-content{
background-color:#111924!important;color:#edf5fc!important;border-color:#4c6179!important}
.dash-dropdown .dash-dropdown-value-item,.dash-dropdown .dash-dropdown-trigger-icon,.dash-dropdown .dash-dropdown-clear{
color:#edf5fc!important}
.dash-dropdown-content .dash-dropdown-option{background:#111924;color:#edf5fc}
.dash-dropdown-content .dash-dropdown-option:hover,.dash-dropdown-content .dash-dropdown-option:focus-within{
background:#30445b;color:#fff}
.dash-dropdown-content .dash-dropdown-option.selected{background:#254c47;color:#e8fff9}
.dash-dropdown .dash-dropdown-placeholder,input::placeholder{color:#8a9bb0!important;opacity:1}
.dash-slider-container .dash-slider-mark{color:#bfcedd}
.dash-slider-container .dash-slider-track{background:#43536a}
.dash-slider-container .dash-slider-range,.dash-slider-container .dash-slider-thumb{background:#84e1d0}
.Select-value-label,.Select-option,.Select-input input{color:#e5edf7!important}
.Select-option{background-color:#182333!important}
.layer-inspector-header{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-top:14px}
.layer-inspector-header h3{margin:0}
.layer-actions{display:flex;gap:3px}
.layer-actions button{margin:0;padding:2px 8px;min-width:28px;font-size:12px;line-height:18px}
.layer-list{display:flex;flex-direction:column;gap:2px;margin-top:6px;max-height:34dvh;overflow:auto;
background:#0f151e;border:1px solid #2a3545;border-radius:7px;padding:3px}
.layer-list:empty::before{content:"No overlays loaded";display:block;padding:7px 8px;color:#7d8ea1;font-size:12px}
.layer-row{display:grid;grid-template-columns:24px minmax(0,1fr) 30px 36px;align-items:center;gap:4px;
border:1px solid transparent;border-radius:5px}
.layer-row:hover{background:#1a2533}
.layer-row.is-selected{background:#1b3836;border-color:#4fbfae}
.layer-row.is-hidden .layer-select,.layer-row.is-hidden .layer-badge{opacity:.45}
.layer-row button{margin:0;padding:5px 3px;background:none;border:0;color:#e6edf3;font-weight:500;text-align:left}
.layer-row button.layer-eye{color:#84e1d0;font-size:14px;line-height:14px;text-align:center}
.layer-select{display:flex;align-items:baseline;gap:6px;min-width:0;cursor:pointer}
.layer-z{flex:none;width:14px;color:#7d8ea1;font:600 11px ui-monospace,monospace;font-variant-numeric:tabular-nums}
.layer-name{flex:none;max-width:55%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:650}
.layer-file{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:#8b9bad;font-size:11px}
.layer-badge{height:12px;border:1px solid #6d7d8f;border-radius:3px;color:#dfe9f2;font:700 8px/10px ui-monospace,monospace;text-align:center}
.layer-opacity{color:#a5b6c8;font:11px ui-monospace,monospace;font-variant-numeric:tabular-nums;text-align:right;padding-right:4px;white-space:nowrap}
button.layer-base{grid-template-columns:24px minmax(0,1fr) auto;width:100%;margin:4px 0 0;padding:5px 0 5px 3px;
background:#121a24;border:1px dashed #344459;color:#c8d6e3;font-weight:500;text-align:left}
button.layer-base:disabled{opacity:.6}
button.layer-base.is-selected{background:#1b3836;border:1px solid #4fbfae}
.layer-form{margin-top:8px;padding-top:2px;border-top:1px solid #2a3545}
.layer-form .pair label,.layer-form>label{margin-top:9px}
.layer-sources{margin-top:4px}
.viewer-canvas{position:relative;min-height:0;height:100%}
#nv-stage{position:absolute;inset:0;display:none;background:#10141b;z-index:2}
#nv-stage canvas{display:block;width:100%;height:100%;outline:none;touch-action:none}
.viewer-canvas.is-gpu #nv-stage{display:block}.viewer-canvas.is-gpu #slices{visibility:hidden}
.nv-status{position:absolute;left:10px;bottom:8px;color:#a5b6c8;font-size:12px;pointer-events:none}
.layer-badge-rgb{background:linear-gradient(to right,#e33,#3d3,#36f);color:#fff}
.fsl{--dock:304px;--bottom:204px;display:grid;gap:0;grid-template-columns:minmax(0,1fr) var(--dock);
grid-template-rows:auto auto minmax(0,1fr) var(--bottom);height:100%;min-height:0;background:#15191f;
border:1px solid #2a323d;border-radius:8px;overflow:hidden;font-size:12px}
.fsl:has(#viewer-panels input[value=settings]:not(:checked)){--dock:0px}
.fsl:has(#viewer-panels input[value=settings]:not(:checked)) .fsl-dock{display:none}
.fsl:has(#viewer-panels input[value=bottom]:not(:checked)){--bottom:0px}
.fsl:has(#viewer-panels input[value=bottom]:not(:checked)) .fsl-bottom{display:none}
.fsl:has(#viewer-focus input:checked){--dock:0px;--bottom:0px}
.fsl:has(#viewer-focus input:checked) :is(.fsl-dock,.fsl-bottom){display:none}
.fsl :is(aside,section).fsl-dock,.fsl section.fsl-panel{border-radius:0;border:0;padding:0}
.fsl section.fsl-panel{padding:6px 10px 8px}.fsl .fsl-overlays{border-right:1px solid #2a323d}
.fsl aside.fsl-dock{border-left:1px solid #2a323d}
.fsl .dash-input-stepper{display:none}
.fsl .fsl-number{width:78px;flex:none}.fsl .fsl-number input{width:100%;padding:3px 6px;font:12px ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums}
.fsl .fsl-goto .fsl-number{width:64px}
.fsl-main,.fsl-layerbar{grid-column:1/-1}
.fsl-canvas{grid-column:1;grid-row:3;min-width:0;background:#101317}
.fsl-dock{grid-column:2;grid-row:3/5;display:grid;grid-template-rows:auto minmax(0,1fr);min-height:0;
background:#181d24;border-left:1px solid #2a323d}
.fsl-bottom{grid-column:1;grid-row:4;display:grid;grid-template-columns:minmax(250px,.85fr) minmax(330px,1.3fr);
grid-template-rows:minmax(0,1fr) auto;min-height:0;border-top:1px solid #2a323d;background:#171b21}
.fsl-toolbar{display:flex;flex-wrap:wrap;align-items:center;gap:4px 6px;min-height:36px;padding:4px 8px;
background:#1c222a;border-bottom:1px solid #2a323d}
.fsl-layerbar{background:#181d24}
.fsl-main>.fsl-group,.fsl-main>.fsl-menu+.fsl-menu{padding-left:7px;border-left:1px solid #313b48}
.fsl-group{display:flex;align-items:center;gap:4px}
.fsl-group[hidden]{display:none}
.fsl-spacer{flex:1}
.fsl-toolbar button,.fsl-goto button,.layer-actions button{margin:0;padding:3px 8px;min-width:26px;font-size:12px;line-height:18px;
border-radius:4px;background:#232b36;color:#dce6ef;border:1px solid #3a4757;font-weight:600}
.fsl-toolbar button:hover,.fsl-goto button:hover{background:#2d3846;filter:none}
.fsl-segment{display:inline-flex;border:1px solid #3a4757;border-radius:5px;overflow:hidden}
.fsl-segment label{position:relative;margin:0;padding:3px 9px;font-size:12px;line-height:18px;font-weight:600;color:#c9d5e1;
background:#202833;border-right:1px solid #3a4757;cursor:pointer;white-space:nowrap}
.fsl-segment label:last-child{border-right:0}
.fsl-segment label:has(.fsl-icon),.fsl-toolbar button:has(.fsl-icon){padding:4px 7px;line-height:16px}
.fsl-menu>summary:has(.fsl-icon){padding:4px 8px;line-height:16px}
.fsl-menu>summary:has(.fsl-icon)::after{content:"▾";font-size:10px;margin-left:3px}
.fsl-toolbar{gap:4px 5px}.fsl-main>.fsl-group,.fsl-main>.fsl-menu+.fsl-menu{padding-left:5px}
.fsl-layerbar button:has(.fsl-icon){padding:4px 7px}
.fsl-layerbar>.fsl-group[aria-label=Panels],.fsl-layerbar>.fsl-group[aria-label="Focus view"]{padding-left:5px;border-left:1px solid #313b48}
.mesh-list:empty{display:none}.mesh-list{margin-bottom:4px}
.fsl .fsl-tiny{width:46px}
.fsl-segment label:hover{background:#2a3441}
.fsl-segment input{position:absolute;opacity:0;width:0;height:0;margin:0}
.fsl-segment label:has(input:checked){background:#2d6b63;color:#f2fffc}
.fsl-segment label:has(input:focus-visible){outline:2px solid #84e1d0;outline-offset:-2px}
.fsl-segment label:has(input:disabled){opacity:.55;cursor:default}
.fsl-menu{position:relative}
.fsl-menu>summary{margin:0;padding:3px 10px;line-height:18px;list-style:none;cursor:pointer;font-weight:600;color:#dce6ef;
background:#202833;border:1px solid #3a4757;border-radius:5px;white-space:nowrap}
.fsl-menu>summary::-webkit-details-marker{display:none}
.fsl-menu>summary::after{content:" ▾";color:#8fa3b8}
.fsl-menu[open]>summary{background:#2d6b63;color:#fff}
.fsl-menu-body{position:absolute;z-index:40;top:calc(100% + 5px);left:0;width:min(520px,86vw);max-height:72dvh;overflow:auto;
padding:12px 14px;background:#1b2129;border:1px solid #3d4a5b;border-radius:8px;box-shadow:0 14px 32px rgba(0,0,0,.55)}
#viewer-help .fsl-menu-body{left:auto;right:0;width:330px}
.fsl-menu-body h4,.fsl-dock h3,.fsl-panel-header h3{margin:12px 0 6px;font-size:11px;font-weight:700;letter-spacing:.06em;
text-transform:uppercase;color:#8fa3b8}
.fsl-menu-body h4:first-child{margin-top:0}
.fsl-menu-body .fsl-segment{margin:2px 6px 6px 0}
.fsl-menu-body button{margin:8px 6px 0 0}
.fsl-field{display:flex;align-items:center;gap:5px}
.fsl-mini-label{color:#8fa3b8;font-size:11px;font-weight:600;white-space:nowrap}
.fsl-slider{width:112px}.fsl-slider-wide{width:150px}
.fsl-palette{width:150px}
.fsl-layer-name{display:inline-flex;align-items:center;gap:6px;max-width:240px;overflow:hidden;text-overflow:ellipsis;
white-space:nowrap;font-weight:700;color:#eef4f8;padding-right:6px;border-right:1px solid #313b48}
.fsl-dot{color:#84e1d0}
.fsl-dot-base{padding:0 3px;font:700 10px ui-monospace,monospace;color:#c9d5e1;border:1px solid #6d7d8f;border-radius:3px}
.fsl-tabs{display:flex;background:#1c222a;border-bottom:1px solid #2a323d}
.fsl-tabs label{flex:1;margin:0;padding:8px 2px 6px;text-align:center;font-size:12px;font-weight:600;color:#a9b8c7;
border-bottom:2px solid transparent;cursor:pointer}
.fsl-tabs label:hover{color:#eef4f8}
.fsl-tabs input{position:absolute;opacity:0;width:0}
.fsl-tabs label:has(input:checked){color:#eef4f8;background:#212934;border-bottom-color:#84e1d0}
.fsl-dock .viewer-tab{padding:4px 12px 18px}
.fsl-dock label{margin:9px 0 4px}
.fsl-dock .choices label{margin:3px 0}
.fsl-panel{min-width:0;min-height:0;overflow:auto;padding:6px 10px 8px}
.fsl-overlays{border-right:1px solid #2a323d}
.fsl-overlays .layer-list{max-height:none}
.fsl-panel-header{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:4px}
.fsl-panel-header h3{margin:2px 0}
.fsl-mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-variant-numeric:tabular-nums;white-space:pre;color:#e6edf3}
.fsl-coords{display:grid;grid-template-columns:auto auto auto auto;justify-content:start;gap:2px 10px;align-items:baseline;margin-bottom:4px}
.fsl-table{width:100%;border-collapse:collapse}
.fsl-table th{padding:3px 6px;text-align:left;font-weight:600;color:#8fa3b8;border-bottom:1px solid #2a323d}
.fsl-table td{padding:3px 6px;border-bottom:1px solid #222a34}
.fsl-cell-name{max-width:170px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.fsl-goto{display:flex;flex-wrap:wrap;align-items:center;gap:4px}
.fsl-units{width:112px}
.fsl-status{margin-left:6px;color:#a5b6c8}
.fsl-notes summary{margin-top:6px;font-size:11px;color:#8fa3b8}
.fsl-notes .note{padding:4px 0;font-size:11px}
.fsl-messages{grid-column:1/-1;padding:0 10px;color:#a5b6c8}
.fsl-location-panel>.fsl-panel-header{position:sticky;top:-6px;z-index:2;background:#171b21;padding:2px 0 4px}
.fsl-location-panel [hidden]{display:none}
.fsl-plot{height:150px}
.fsl .fsl-tiny{width:52px}
#draw-options{padding:2px 6px;border:1px solid #6b5a2e;border-radius:6px;background:#221f17}
#draw-menu .fsl-menu-body{width:360px}
#bottom-goto{margin-bottom:6px}
.fsl-wide{width:min(260px,32%);min-width:170px}
.fsl-atlas-rows td{color:#cfe9e3}.fsl-atlas-cell{white-space:normal}
.fsl-atlas-readout{margin-bottom:6px}.fsl-atlas-readout th{width:34%;color:#8fa3b8;font-weight:600}
#bottom-atlas details summary{margin-top:6px;font-size:11px;color:#8fa3b8}
#bottom-atlas input:not([type=checkbox]){margin:4px 0}
.fsl-messages:not(:has(:not(:empty))){display:none}
@media(max-width:900px){.fsl{grid-template-columns:minmax(0,1fr);grid-template-rows:auto auto minmax(320px,60dvh) auto auto;height:auto}
.fsl-dock{grid-column:1;grid-row:5;border-left:0;border-top:1px solid #2a323d}
.fsl-bottom{grid-row:4;grid-template-columns:minmax(0,1fr)}.fsl-overlays{border-right:0}}
@media(min-width:761px) and (min-height:540px){
main{display:grid;grid-template-rows:auto minmax(0,1fr);height:100dvh;max-width:none;padding:14px 18px}
header{margin-bottom:12px;padding-bottom:10px;gap:12px}
.workspace{grid-row:2;min-height:0}.workspace:not(.viewer-workspace){overflow:auto;align-items:start;overscroll-behavior:contain}
}
@media(max-height:539px){.viewer-stage .viewer{min-height:360px}.viewer-tab{max-height:70vh}}
@media(max-width:760px){.workspace{grid-template-columns:1fr}main{padding:12px}
header{align-items:flex-start;flex-wrap:wrap;gap:12px}.nav{flex-wrap:wrap}}
@media(max-width:620px){.viewer-picker-grid{grid-template-columns:1fr}}
</style></head><body>{%app_entry%}<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"""


def _index_string():
    index = _INDEX_TEMPLATE.replace("</head>", f"{VIEWER_INTERACTION}</head>")
    return index.replace("</style>", icon_css() + builder_css() + "</style>", 1)


def _field(label, key, placeholder):
    from dash import dcc, html

    return [html.Label(label, htmlFor=key), dcc.Input(id=key, placeholder=placeholder, debounce=True)]


def _restrict_to_local_browser(app):
    """Refuse requests that do not come from a browser on this machine."""
    from flask import abort, request

    @app.server.before_request
    def require_local_browser():
        if urlsplit(f"//{request.host}").hostname not in {"127.0.0.1", "localhost", "::1"}:
            abort(403)
        if request.method == "POST" and request.headers.get("Origin") not in (None, request.host_url.rstrip("/")):
            abort(403)


def _workbench_layout(standalone, options, print_paths, synthetic_maps=None):
    from dash import dcc, html

    field = _field
    return html.Main([
        html.Header([
            html.H1([html.Img(src="assets/qneuro_logo.svg", alt="", className="app-logo"),
                     html.Span("qNeuro"), " Viewer" if standalone else " Workbench"]),
            html.Div(dcc.RadioItems(
                {"run": "Pipeline", "builder": "YAML Builder", "viewer": "Viewer", "study": "Study", "qc": "QC",
                 "analysis": "Analysis", "group": "Group Analysis", "tract": "Tractometry", "print": "3D Print",
                 **({} if standalone else {"synthetic": "Synthetic MRI"})},
                "synthetic" if synthetic_maps else "viewer" if standalone or options else "print" if print_paths else "run",
                id="workspace-view", inline=True, className="nav",
            ), style={"display": "none"} if standalone else {}),
        ]),
        html.Div(id="run-view", className="workspace",
                 style={"display": "none"} if standalone or print_paths or options else {}, children=[
            html.Section([
                html.H2("Run configuration"),
                *field("BIDS directory", "bids", "/path/to/study"),
                html.Button("Find sessions", id="find"),
                html.Label("Participant / session", htmlFor="selection"),
                dcc.Dropdown(id="selection"),
                *field("Configuration file", "config", "/path/to/config.yaml"),
                *field("Derivatives directory", "output", "/path/to/derivatives"),
                html.Label("Pipeline", htmlFor="pipeline"),
                dcc.Dropdown({"config": "From YAML", **_PIPELINES}, "dmri", id="pipeline", clearable=False),
                html.Details([
                    html.Summary("Execution and paths"),
                    html.Label("Execution", htmlFor="execution"),
                    dcc.Dropdown({"local": "Local", "container": "Apptainer / Singularity"}, "local",
                                 id="execution", clearable=False),
                    *field("Work directory", "work", "/path/to/work"),
                    *field("Separate models directory", "models", "/path/to/models"),
                    *field("Container image", "image", "Required for container execution"),
                ]),
                html.Button("Dry run", id="dry-run"),
                html.Button("Run pipeline", id="run", className="primary"),
                html.Div(id="run-message", role="status"),
            ]),
            html.Section([
                html.H2("Execution"),
                html.H3("Command"),
                html.Pre(id="command"),
                html.H3("Jobs"),
                html.P("Jobs run one at a time, in order. Logs are kept in <derivatives>/logs/workbench.",
                       className="note"),
                html.Table(id="job-table", className="job-table"),
                html.Label("Job", htmlFor="job-select"),
                dcc.Dropdown(id="job-select", placeholder="Latest job"),
                html.Button("Cancel job", id="job-cancel"),
                html.Div(id="job-message", role="status", className="note"),
                html.H3("Job log"),
                html.Strong(id="status"), html.Pre(id="log"),
                dcc.Interval(id="poll", interval=1000, disabled=standalone),
            ]),
        ]),
        html.Div(id="builder-view", className="workspace", style={"display": "none"}, children=builder_layout()),
        html.Div(id="qc-view", className="workspace", style={"display": "none"}, children=qc_layout()),
        html.Div(id="tract-view", className="workspace", style={"display": "none"}, children=tractometry_layout()),
        html.Div(id="print-view", className="workspace", style={} if print_paths and not (standalone or options) else {"display": "none"},
                 children=print_layout(print_paths)),
        html.Div(id="group-view", className="workspace", style={"display": "none"}, children=group_layout()),
        html.Div(id="study-view", className="workspace", style={"display": "none"}, children=study_layout()),
        html.Div(id="analysis-view", className="workspace", style={"display": "none"}, children=analysis_layout()),
        *([] if standalone else [html.Div(id="synthetic-view", className="workspace",
                                          style={} if synthetic_maps else {"display": "none"},
                                          children=synthetic_layout(synthetic_maps))]),
        viewer_layout(options, standalone=standalone, field=field, visible=bool(standalone or options)),
    ])


def _register_viewer_shell(app):
    """Viewer tabs, live display preview, image picker, layers and region key."""
    from dash import Input, Output, State, html

    @app.callback(*(Output(f"viewer-tab-{tab}", "hidden") for tab in ("layers", "display", "view", "inspect", "export")),
                  Input("viewer-tabs", "value"))
    def show_viewer_tab(active):
        return tuple(tab != active for tab in ("layers", "display", "view", "inspect", "export"))

    app.clientside_callback(
        """function(opacity, brightDrag, windowDrag, layer, brightness, width) {
            const trigger = window.dash_clientside.callback_context.triggered_id;
            window.qneuroPreviewDisplay?.(trigger, {
                opacity, layer, brightness: trigger === "base-brightness" ? brightDrag : brightness,
                width: trigger === "base-window" ? windowDrag : width
            });
            return window.dash_clientside.no_update;
        }""",
        Output("viewer-display-preview", "data"),
        Input("layer-opacity", "drag_value"), Input("base-brightness", "drag_value"), Input("base-window", "drag_value"),
        State("overlay-focus", "value"), State("base-brightness", "value"), State("base-window", "value"),
        prevent_initial_call=True,
    )

    register_image_picker(app, open_viewer_images)
    register_overlay_controls(app)

    def label_names(path, layer):
        return {region.value: region.name for region in _layer_categories(path, layer.get("volume", 0), layer)}

    register_viewer_layout(app, _load_volume, label_names)

    @app.callback(Output("layer-region-key", "children"), Input("overlay-focus", "value"),
                  Input("overlay-settings", "data"))
    def show_region_key(path, settings):
        layer = (settings or {}).get(path, {})
        if not path or layer.get("display") != "labels":
            return []
        try:
            regions = _layer_categories(path, layer.get("volume", 0), layer)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc)
        if not regions:
            return "No selected labels in this frame."
        return html.Ul([
            html.Li([html.Span(className="viewer-region-chip", style={"background": region.color}),
                     f"{region.value} · {region.name}" if region.name != str(region.value) else str(region.value)])
            for region in regions
        ])



def _register_navigation(app, standalone, plane_choices):
    """Page switching, opening saved workspaces and view-mode controls."""
    from dash import Input, Output, State, ctx, no_update

    @app.callback(Output("run-view", "style"), Output("viewer-view", "style"), Output("builder-view", "style"),
                  Output("qc-view", "style"), Output("tract-view", "style"), Output("print-view", "style"), Output("analysis-view", "style"),
                  Output("study-view", "style"), Output("group-view", "style"),
                  Input("workspace-view", "value"))
    def switch_page(view):
        return tuple({} if view == page else {"display": "none"}
                     for page in ("run", "viewer", "builder", "qc", "tract", "print", "analysis", "study", "group"))

    @app.callback(Output("config", "value"), Output("bids", "value"), Output("output", "value"),
                  Output("work", "value"), Output("models", "value"), Output("pipeline", "value"),
                  Output("workspace-view", "value"),
                  Input("yaml-saved-run", "data"), Input("qc-volume-target", "data"),
                  Input("qc-review-job", "data"), Input("tract-analysis", "data"), Input("study-analysis", "data"),
                  Input("group-analysis", "data"), Input("group-viewer", "data"), prevent_initial_call=True)
    def open_workspace(saved, target, review_job, analysis, study, group, group_viewer):
        if ctx.triggered_id == "group-viewer" and group_viewer and not standalone:
            return (*([no_update] * 6), "viewer")
        if ctx.triggered_id == "group-analysis" and group and not standalone:
            return (*([no_update] * 6), "analysis")
        if ctx.triggered_id == "study-analysis" and study and not standalone:
            return (*([no_update] * 6), "analysis")
        if ctx.triggered_id == "tract-analysis" and analysis and not standalone:
            return (*([no_update] * 6), "analysis")
        if ctx.triggered_id == "qc-review-job" and review_job:
            return (*([no_update] * 6), "run")
        if ctx.triggered_id == "qc-volume-target" and target:
            return (*([no_update] * 6), "viewer")
        if not saved:
            return (no_update,) * 7
        return (saved["path"], saved["bids_dir"], saved["output_dir"], saved["work_dir"], saved["models_dir"],
                "config", "run")

    @app.callback(Output("lightbox-range", "style"), Output("ortho-options", "hidden"),
                  Output("plane-options", "hidden"), Output("lightbox-navigation", "hidden"),
                  Input("view-mode", "value"))
    def show_view_options(mode):
        lightbox = mode == "lightbox"
        return ({} if lightbox else {"display": "none"}), mode != "ortho", mode in {"ortho", "render"}, not lightbox

    @app.callback(Output("view-coverage", "value"), Input("lightbox-prev", "n_clicks"),
                  Input("lightbox-next", "n_clicks"), State("view-coverage", "value"),
                  State("view-count", "value"), prevent_initial_call=True)
    def page_lightbox(_prev, _next, coverage, count):
        low, high = coverage or (15, 85)
        step = max(1, round((high - low) / max(1, (count or 9) - 1)))
        shift = -min(step, low) if ctx.triggered_id == "lightbox-prev" else min(step, 100 - high)
        return [low + shift, high + shift] if shift else no_update

    @app.callback(Output("ortho-planes", "options"), Input("ortho-planes", "value"))
    def keep_one_plane(visible):
        return [{**choice, "disabled": visible == [choice["value"]]} for choice in plane_choices]

    @app.callback(Output("viewer-compare", "hidden"), Input("overlay", "value"))
    def show_comparison(overlays):
        return not overlays

    @app.callback(Output("viewer-swipe-controls", "hidden"), Input("viewer-comparison", "value"))
    def show_swipe(mode):
        return mode != "swipe"


def _register_run_controls(app, jobs):
    """Session lookup, command preview, launching runs and the job log."""
    from dash import Input, Output, State, ctx, no_update

    @app.callback(Output("selection", "options"), Output("selection", "value"),
                  Input("find", "n_clicks"), Input("bids", "value"), State("selection", "value"),
                  prevent_initial_call=True)
    def sessions(_, bids, current):
        directory = Path(bids).expanduser() if bids else None
        pairs = select_participants_sessions(directory, None, None) if directory and directory.is_dir() else []
        options = [
            {"label": f"sub-{sub}" + (f" / ses-{ses}" if ses else ""), "value": f"{sub}/{ses or ''}"}
            for sub, ses in pairs
        ]
        values = [option["value"] for option in options]
        return options, current if current in values else next(iter(values), None)

    fields = ("bids", "config", "output", "work", "models", "selection", "pipeline", "execution", "image")

    @app.callback(Output("command", "children"), *(Input(key, "value") for key in fields))
    def preview(*values):
        try:
            return shlex.join(_command(*values))
        except (ValueError, OSError) as exc:
            return str(exc)

    @app.callback(Output("run-message", "children"), Input("run", "n_clicks"),
                  Input("dry-run", "n_clicks"), *(State(key, "value") for key in fields),
                  prevent_initial_call=True)
    def launch(_run, _dry_run, *values):
        try:
            command = _command(*values)
            subject, session = _selection(values[fields.index("selection")])
            job = jobs.submit(command, dry_run=ctx.triggered_id == "dry-run",
                              output_dir=values[fields.index("output")], subject=subject, session=session)
        except (ValueError, OSError) as exc:
            return str(exc)
        return f"Queued {job.mode.lower()} for {job.participant}."

    @app.callback(Output("qc-review-message", "children"), Output("qc-review-job", "data"),
                  Input("qc-dry-run", "n_clicks"), Input("qc-run", "n_clicks"), Input("qc-save-review", "n_clicks"),
                  State("qc-decisions", "data"), State("qc-reviewer", "value"),
                  *(State(key, "value") for key in fields),
                  prevent_initial_call=True)
    def launch_review(_dry, _run, _save, draft, reviewer, bids, config, output, work, models, selection,
                      _pipeline, execution, image):
        if not (draft or {}).get("decisions"):
            return "Record a QC decision first.", no_update
        if not (reviewer or "").strip():
            return "Enter your name as reviewer.", no_update
        save_only = ctx.triggered_id == "qc-save-review"
        if not save_only and execution != "local":
            return "Select Local execution in the Pipeline tab to apply QC decisions.", no_update
        try:
            subject, session = _selection(selection)
            signature = draft["signature"]
            path = save_review(signature[0], subject, session, draft["decisions"], expected_report=signature,
                               reviewer=reviewer)
            if save_only:
                return f"Decisions saved to {path}.", no_update
            command = _command(bids, config, output, work, models, selection, "dmri", execution, image)
            jobs.submit([*command, "--infqc-review", str(path)], dry_run=ctx.triggered_id == "qc-dry-run",
                        output_dir=output, subject=subject, session=session, kind="qc-review")
        except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
            return str(exc), no_update
        return f"Decisions saved to {path}. Queued; see the Pipeline tab for the job log.", monotonic_ns()

    @app.callback(Output("status", "children"), Output("log", "children"),
                  Output("job-select", "options"), Output("job-table", "children"),
                  Input("poll", "n_intervals"), Input("job-select", "value"),
                  State("output", "value"), State("status", "children"), State("log", "children"),
                  State("job-select", "options"))
    def update_log(_, selected, output, previous_status, previous_log, previous_options):
        listed = jobs.jobs(output)[:50]
        current, _waiting = jobs.counts()
        shown = next((job for job in listed if job.id == selected), None) or current or next(iter(listed), None)
        status = jobs.status_line()
        log = read_log_tail(shown.log_path) if shown else ""
        options = [{"label": _job_label(job), "value": job.id} for job in listed]
        return (no_update if status == previous_status else status,
                no_update if log == previous_log else log,
                no_update if options == previous_options else options,
                _job_table(listed[:10]))

    @app.callback(Output("job-message", "children"), Input("job-cancel", "n_clicks"),
                  State("job-select", "value"), State("output", "value"), prevent_initial_call=True)
    def cancel_job(_click, selected, output):
        target = selected
        if not target:
            current, _waiting = jobs.counts()
            target = current.id if current else None
        if not target:
            return "No job is running."
        return jobs.cancel(target)


def _job_label(job):
    started = (job.started_at or job.created_at or "")[11:16]
    return f"{started} {job.participant or job.kind} · {job.mode} · {job.state}"


def _job_table(listed):
    from dash import html

    header = html.Tr([html.Th(name) for name in ("Queued", "Participant", "Mode", "Status", "Exit")])
    rows = [
        html.Tr([html.Td((job.created_at or "")[:19].replace("T", " ")), html.Td(job.participant or job.kind),
                 html.Td(job.mode), html.Td(job.state), html.Td("" if job.exit_code is None else str(job.exit_code))])
        for job in listed
    ]
    return [header, *rows] if rows else [header, html.Tr(html.Td("No jobs yet.", colSpan=5))]


def _register_image_browser(app):
    """Opening images, choosing base/overlay, frames and image details."""
    from dash import Input, Output, State, ctx, html, no_update

    @app.callback(Output("viewer-files", "data"), Output("viewer-open-status", "children"),
                  Input("viewer-open", "n_clicks"), Input("viewer-picked", "data"), Input("viewer-native-picked", "data"),
                  State("viewer-paths", "value"), State("viewer-files", "data"), State("base", "value"),
                  prevent_initial_call=True)
    def open_local_images(_click, picked, native_picked, typed, previous, base):
        try:
            selection = {"viewer-picked": picked, "viewer-native-picked": native_picked}.get(ctx.triggered_id)
            if not selection:
                selection = {"paths": typed, "target": "paths"}
            opened = open_viewer_images(selection["paths"])
            if selection["target"] == "base" and len(opened) != 1:
                raise ValueError("Choose one base image.")
            if selection["target"] == "overlays":
                opened = [path for path in opened if path != base]
                if not opened:
                    raise ValueError("Choose an overlay other than the current base image.")
        except (OSError, ValueError, RuntimeError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        paths = list(dict.fromkeys([*opened, *((previous or {}).get("paths", []))]))
        noun = "image" if len(opened) == 1 else "images"
        return {"paths": paths, "opened": opened, "target": selection["target"]}, f"Opened {len(opened)} {noun}."

    @app.callback(Output("base", "options"), Output("overlay", "options"), Output("base", "value"),
                  Output("overlay", "value"), Input("refresh", "n_clicks"),
                  Input("selection", "value"), Input("output", "value"), Input("models", "value"),
                  Input("status", "children"), Input("qc-volume-target", "data"), Input("group-viewer", "data"),
                  Input("viewer-files", "data"), Input("bids", "value"),
                  Input("overlay-up", "n_clicks"), Input("overlay-down", "n_clicks"), Input("overlay-remove", "n_clicks"),
                  State("base", "value"), State("overlay", "value"), State("overlay-focus", "value"))
    def browse(_refresh, selection, output, models, _status, target, group_viewer, local_files, bids,
               _up, _down, _remove, base, overlay, layer):
        action = ctx.triggered_id
        overlay = list(overlay or [])
        if action == "overlay-remove":
            return no_update, no_update, no_update, [path for path in overlay if path != layer]
        if action in {"overlay-up", "overlay-down"}:
            if layer not in overlay:
                return (no_update,) * 4
            index = overlay.index(layer)
            destination = index + (1 if action == "overlay-up" else -1)
            if not 0 <= destination < len(overlay):
                return (no_update,) * 4
            overlay[index], overlay[destination] = overlay[destination], overlay[index]
            return no_update, no_update, no_update, overlay

        try:
            images = _study_images(selection, ("Raw", bids), ("Derivatives", output), ("Models", models)) if selection else []
        except (OSError, ValueError):
            images = []
        catalog = {item["value"]: item["label"] for item in images}
        for path in (local_files or {}).get("paths", []):
            catalog.setdefault(path, f"Local · {Path(path).name}")
        if target:
            catalog.setdefault(target["path"], f"QC source · {Path(target['path']).name}")
        if group_viewer:
            for path in (group_viewer["path"], group_viewer["overlay"]):
                catalog.setdefault(path, f"Group · {Path(path).name}")

        chosen, layers = no_update, no_update
        if action == "qc-volume-target" and target:
            chosen, layers = target["path"], []
        elif action == "group-viewer" and group_viewer:
            chosen, layers = group_viewer["path"], [group_viewer["overlay"]]
        elif action == "viewer-files" and local_files and local_files.get("opened"):
            opened = local_files["opened"]
            if local_files["target"] == "overlays":
                layers = list(dict.fromkeys([*overlay, *(path for path in opened if path != base)]))
            else:
                chosen = opened[0]
                layers = list(dict.fromkeys([*(path for path in overlay if path != chosen), *opened[1:]]))

        # Preserve loaded selections during study refreshes and show their original source path.
        for path in [base, *overlay]:
            if path:
                catalog.setdefault(path, Path(path).name)
        options = [{"label": label, "value": path, "title": path} for path, label in catalog.items()]
        return options, options, chosen, layers

    @app.callback(Output("volume", "max"), Output("volume", "value"), Input("base", "value"),
                  Input("qc-volume-target", "data"), Input("voxel-profile", "clickData"),
                  Input("frame-prev", "n_clicks"), Input("frame-next", "n_clicks"), Input("frame-clock", "n_intervals"),
                  State("volume", "value"), State("frame-play", "value"), State("workspace-view", "value"))
    def volume_range(path, target, profile_click, _prev, _next, _tick, current, play, workspace):
        try:
            shape = open_volume(path).shape if path else ()
            last = max(0, shape[3] - 1) if len(shape) == 4 else 0
            action = ctx.triggered_id
            if action in {"frame-prev", "frame-next", "frame-clock"}:
                if not last or (action == "frame-clock" and (not play or workspace != "viewer")):
                    return no_update, no_update
                current = current or 0
                if action == "frame-clock":
                    return no_update, (current + 1) % (last + 1)
                offset = -1 if action == "frame-prev" else 1
                return no_update, max(0, min(current + offset, last))
            if action == "voxel-profile":
                points = (profile_click or {}).get("points", [])
                if not points or points[0].get("customdata") != path:
                    return last, no_update
                return last, min(max(0, round(points[0]["x"])), last)
            index = target["index"] if target and target["path"] == path else 0
            return last, min(index, last)
        except (OSError, KeyError, TypeError, ValueError, nib.filebasedimages.ImageFileError):
            return 0, 0

    @app.callback(Output("frame-controls", "hidden"), Output("frame-position", "children"),
                  Output("frame-prev", "disabled"), Output("frame-next", "disabled"),
                  Input("volume", "max"), Input("volume", "value"))
    def show_frame_controls(last, index):
        last, index = last or 0, index or 0
        return last == 0, f"{index + 1} / {last + 1}", index <= 0, index >= last

    @app.callback(Output("frame-clock", "disabled"), Output("frame-play", "value"),
                  Input("frame-play", "value"), Input("base", "value"), Input("workspace-view", "value"),
                  Input("volume", "max"), Input("qc-volume-target", "data"))
    def control_playback(play, base, workspace, last, _target):
        changed_source = {"base.value", "workspace-view.value", "qc-volume-target.data"} & ctx.triggered_prop_ids.keys()
        if changed_source or not base or workspace != "viewer" or not last:
            return True, [] if play else no_update
        return not play, no_update

    @app.callback(Output("image-details", "children"), Input("image-details-source", "value"),
                  Input("base", "value"), Input("overlay-focus", "value"))
    def inspect_image(source, base, overlay):
        path = overlay if source == "overlay" else base
        if not path:
            return "Select an overlay." if source == "overlay" else "Open a base image."
        try:
            image = open_volume(path)
            geometry = file_geometry(path)
            affine = geometry.native_affine
            orientation = "".join(code or "?" for code in nib.aff2axcodes(affine))
            spacing = " × ".join(f"{value:.4g}" for value in nib.affines.voxel_sizes(affine))
            same_grid = None
            if source == "overlay" and base:
                reference = file_geometry(base)
                same_grid = same_voxel_grid(geometry.display_shape, geometry.display_affine,
                                            reference.display_shape, reference.display_affine)
            return [
                html.Div(Path(path).name, title=path),
                html.Div("Shape " + " × ".join(map(str, image.shape))),
                html.Div(f"Voxel spacing {spacing} mm"),
                html.Div(f"Stored data type {image.get_data_dtype()}"),
                html.Div(f"Storage axes {orientation}"),
                html.Div("Same voxel grid as base" if same_grid else "Different voxel grid from base")
                if same_grid is not None else None,
                *[html.Div(note) for note in geometry.notes],
                html.Details([html.Summary(f"Storage voxel to RAS mm ({geometry.source})"),
                              html.Pre(np.array2string(affine, precision=4), style={"overflowX": "auto"})]),
            ]
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return str(exc)

    @app.callback(Output("volume-origin", "children"), Input("base", "value"),
                  Input("volume", "value"), Input("qc-volume-target", "data"))
    def identify_qc_volume(path, index, target):
        if not target or path != target["path"] or index is None:
            return ""
        label = f"Original acquired volume {index} (zero-based)"
        removed = target.get("removed")
        if removed is not None:
            if index in removed:
                label += " · Excluded by the recorded infQC run"
            else:
                retained_index = index - sum(volume < index for volume in removed)
                label += f" · Volume {retained_index} immediately after infQC exclusion"
        return html.Div(label, className="note")


def _register_slice_viewer(app, registry):
    """Slice rendering, navigation, ruler, histogram and the GPU canvas.

    Returns ``read_review`` and ``review_properties``, which figure export uses.
    """
    from dash import Input, Output, State, ctx, no_update
    from plotly import graph_objects as go

    base_display_fields = ("base-range", "base-min", "base-max", "base-palette", "base-brightness", "base-window",
                           "base-interpolation")
    review_fields = (
        "base", "overlay", "volume", "slice-x", "slice-y", "slice-z",
        "view-mode", "view-plane", "view-count", "view-toggles", "viewer-annotations", "view-coverage",
        *base_display_fields, "colorbar-position", "colorbar-ticks", "base-colorbar-label", "ortho-layout", "lightbox-columns",
        "ortho-planes", "viewer-readouts", "viewer-comparison", "overlay-focus", "viewer-swipe", "lightbox-order",
    )
    review_properties = tuple((key, "value") for key in review_fields) + (("overlay-settings", "data"),)

    def read_review(base, overlays, volume, x, y, z, mode, plane, count, toggles, annotations, coverage,
                    base_mode, base_min, base_max, base_palette, brightness, window, base_interpolation,
                    colorbar_position, colorbar_ticks, base_colorbar_label, ortho_layout, lightbox_columns,
                    ortho_planes, readouts, comparison_mode, selected_layer, swipe, lightbox_order, layer_settings,
                    *, panels=True):
        """``panels=False``: layers, limits and text only, for the GPU canvas (it cuts its own slices)."""
        annotations = annotations or ()
        comparison = comparison_mode if overlays and comparison_mode in {"checker", "swipe"} else None
        sheet, info, warnings = _review(base, [] if comparison_mode == "base" else overlays, volume, (x, y, z),
                                        mode, plane, count,
                                        layer_settings, coverage or (15, 85),
                                        base_mode=base_mode, base_min=base_min, base_max=base_max,
                                        base_palette=base_palette or "Gray", brightness=brightness, window=window,
                                        readouts=readouts or (), ortho_layout=ortho_layout, lightbox_columns=lightbox_columns,
                                        ortho_planes=ortho_planes,
                                        base_interpolation=base_interpolation or "nearest",
                                        comparison=comparison, comparison_path=selected_layer,
                                        swipe=50 if swipe is None else swipe,
                                        reverse_slices="reverse" in (lightbox_order or ()), panels=panels)
        display = dict(colorbars=toggles or (), crosshairs="cursor" in annotations,
                       show_orientation="orientation" in annotations,
                       colorbar_position=colorbar_position or "right", colorbar_ticks=colorbar_ticks or 5,
                       base_label=(base_colorbar_label or "").strip() or "Base intensity")
        return sheet, info, warnings, display

    @app.callback(Output("base-display-settings", "data"), *(Output(key, "value") for key in base_display_fields),
                  Input("base-reset", "n_clicks"), Input("base", "value"),
                  *(Input(key, "value") for key in base_display_fields),
                  State("base-display-settings", "data"), prevent_initial_call=True)
    def remember_base_display(_click, base, *args):
        current, settings = args[:-1], args[-1] or {}
        defaults = ("robust", None, None, "Gray", 0, 100, "nearest")
        untouched = (no_update,) * len(defaults)
        if ctx.triggered_id == "base":
            return no_update, *settings.get(base, defaults)
        if not base:
            return no_update, *untouched
        if ctx.triggered_id == "base-reset":
            return {**settings, base: defaults}, *defaults
        previous = settings.get(base, defaults)
        if current == tuple(previous):
            return no_update, *untouched
        return {**settings, base: current}, *untouched

    @app.callback(Output("slice-x", "value"), Output("slice-y", "value"), Output("slice-z", "value"),
                  Output("jump-cursor-status", "children"),
                  Input("slices", "clickData"), Input("viewer-nav", "data"), Input("center-cursor", "n_clicks"),
                  Input("jump-cursor", "n_clicks"), *(Input(f"jump-{axis}", "n_submit") for axis in "xyz"),
                  State("jump-units", "value"),
                  *(State(f"jump-{axis}", "value") for axis in "xyz"),
                  State("slices", "figure"),
                  State("base", "value"), State("volume", "value"), State("nav-tool", "value"),
                  prevent_initial_call=True)
    def navigate_slices(click, gesture, _center, _jump, _x, _y, _z, units, i, j, k, figure, base, volume, tool):
        unchanged = (no_update,) * 3
        action = ctx.triggered_id
        if action in {"jump-x", "jump-y", "jump-z"}:
            action = "jump-cursor"  # Enter in a location field moves the cursor there.
        if not base:
            return (*unchanged, "Open a base image first." if action == "jump-cursor" else "")
        try:
            if action == "center-cursor":
                return 50, 50, 50, ""
            if action == "jump-cursor":
                geometry = file_geometry(base)
                return (*jump_to_location(geometry.display_shape, geometry.display_affine, (i, j, k), units), "")
            if action == "viewer-nav":
                if not gesture or gesture["base"] != base or gesture["volume"] != (volume or 0):
                    return (*unchanged, no_update)
                shape = _load_volume(base, volume)[0].shape
                positions = tuple(100 * min(max(0, index), size - 1) / max(1, size - 1)
                                  for index, size in zip(gesture["voxel"], shape, strict=True))
                return (*positions, "")
            if not click or not figure or tool in {"pan", "zoom", "measure"}:
                return (*unchanged, no_update)
            data, _ = _load_volume(base, volume)
            coordinates = slice_click_position(click, figure, data.shape)
            return (*coordinates, "")
        except (OSError, ValueError, IndexError, KeyError, TypeError, np.linalg.LinAlgError,
                nib.filebasedimages.ImageFileError) as exc:
            return (*unchanged, str(exc) if action == "jump-cursor" else no_update)

    def slice_click_position(click, figure, shape):
        point = click["points"][0]
        meta = figure["data"][point["curveNumber"]]["meta"]
        axis = meta["plane"]
        coordinates = [0.0, 0.0, 0.0]
        coordinates[axis] = 100 * meta["slice"] / max(1, shape[axis] - 1)
        other = [i for i in range(3) if i != axis]
        for i, extent, offset, key in zip(other, meta["extent"], meta.get("offset", (0, 0)), ("x", "y"), strict=True):
            coordinates[i] = max(0, min(100, 100 * (float(point[key]) - offset) / extent)) if extent else 0.0
        return coordinates

    @app.callback(Output("ruler-points", "data"), Output("ruler-status", "children"),
                  Input("ruler-click", "data"), Input("base", "value"), Input("nav-tool", "value"),
                  State("volume", "value"), State("ruler-points", "data"))
    def measure_distance(click, base, tool, volume, points):
        if not base or tool != "measure":
            return None, ""
        prompt = "Ruler: select the first point."
        if ctx.triggered_id != "ruler-click" or not click:
            return None, prompt
        if click.get("base") != base or click.get("volume") != (volume or 0):
            return no_update, no_update
        try:
            geometry = file_geometry(base)
            world = nib.affines.apply_affine(geometry.display_affine, click["voxel"])
            label = " / ".join(f"{value:.1f}" for value in world)
            if not points or len(points) != 1:
                return [world.tolist()], f"First point (RAS mm) {label}. Select the second point."
            distance = np.linalg.norm(world - np.asarray(points[0]))
            return [*points, world.tolist()], f"Distance {distance:.2f} mm. Select a point to start another measurement."
        except (OSError, ValueError, IndexError, KeyError, TypeError, nib.filebasedimages.ImageFileError):
            return no_update, "Could not measure at that location."

    @app.callback(Output("volume-histogram", "figure"), Output("volume-histogram", "style"),
                  Output("histogram-status", "children"), Input("plot-histogram", "n_clicks"),
                  State("histogram-source", "value"), State("histogram-bins", "value"),
                  State("histogram-scale", "value"), State("histogram-flags", "value"),
                  State("base", "value"), State("volume", "value"), State("overlay-focus", "value"),
                  State("overlay-settings", "data"), prevent_initial_call=True)
    def plot_histogram(_click, source, bins, scale, flags, base, volume, overlay, settings):
        path, frame = ((overlay, (settings or {}).get(overlay, {}).get("volume", 0))
                       if source == "overlay" else (base, volume or 0))
        if not path:
            return {}, {"display": "none"}, "Open a base image or select an overlay first."
        try:
            data, _ = _load_volume(path, frame)
            centers, widths, counts, percentiles = volume_histogram(data, bins or 64, ignore_zero="ignore_zero" in (flags or ()))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return {}, {"display": "none"}, str(exc)
        total = counts.sum()
        values = 100 * counts / total if scale == "percent" else counts
        figure = go.Figure(go.Bar(x=centers, y=values, width=widths, marker_color="#70d9ca"))
        figure.update_layout(template="plotly_dark", paper_bgcolor="#10141b", height=235,
                             margin=dict(l=44, r=10, t=10, b=42), bargap=0, xaxis_title="Voxel intensity",
                             yaxis_title="% of voxels" if scale == "percent" else "Voxels")
        low, median, high = percentiles
        summary = f"{Path(path).name} · Frame {frame} · {total:,} voxels · P2 {low:.5g} · Median {median:.5g} · P98 {high:.5g}"
        return figure, {}, summary

    def gpu_canvas(engine, comparison, overlays):
        return engine == "gpu" and not (overlays and comparison in {"checker", "swipe"})

    @app.callback(Output("slices", "figure"), Output("image-info", "children"),
                  *(Input(key, prop) for key, prop in review_properties), Input("nav-tool", "value"),
                  Input("viewer-engine", "value"))
    def render(*values):
        values, engine = values[:-1], values[-1]
        empty = go.Figure().update_layout(template="plotly_dark", paper_bgcolor="#10141b", height=500,
                                          xaxis=dict(visible=False), yaxis=dict(visible=False))
        if not values[0]:
            return empty, "Choose an image to inspect."
        try:
            if gpu_canvas(engine, values[review_fields.index("viewer-comparison")], values[1]):
                # The GPU canvas moves slices in the browser; only the readout text comes from here.
                return no_update, read_review(*values[:-1], panels=False)[1]
            sheet, info, _, display = read_review(*values[:-1])
            if values[review_fields.index("view-mode")] == "render":
                info += " · 3D rendering needs the GPU canvas; showing one plane"
            readouts = values[review_fields.index("viewer-readouts")] or ()
            figure = plotly_sheet(sheet, opacity=.6, **display, show_hover_values="values" in readouts)
            base, _, volume, x, y, z, mode, plane, count = values[:9]
            data, affine = _load_volume(base, volume)
            voxel = position_to_voxel(data.shape, (x, y, z))
            geometry = (sheet.rows, sheet.columns, tuple(panel.axis for panel in sheet.panels))
            figure.update_layout(uirevision=f"{base}:{mode}:{plane}:{count}:{geometry}",
                                 dragmode={"pan": "pan", "measure": False}.get(values[-1], "zoom"),
                                 meta={"base_reference": sheet.base_reference,
                                       "comparison": values[review_fields.index("viewer-comparison")],
                                       "navigation": {
                                     "base": base, "mode": mode, "volume": volume or 0, "voxel": voxel,
                                     "shape": list(data.shape), "spacing": nib.affines.voxel_sizes(affine).tolist(),
                                     "crosshairs": display["crosshairs"],
                                 }})
            return figure, info
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return empty, str(exc)

    canvas_keys = [key for key, _ in review_properties if key not in {"slice-x", "slice-y", "slice-z"}]
    canvas_options = ("view-radiological", "ortho-render", "canvas-background", "crosshair-color", "render-clip",
                      "render-clip-depth", "render-shading", "base-gamma", "ortho-hero", "mesh-slab")

    app.clientside_callback(
        """function(mode, value, size, tool) {
            window.qneuroCanvas?.draw({mode, value, size, active: tool === "draw"});
            return window.dash_clientside.no_update;
        }""",
        Output("draw-settings", "data"), Input("draw-mode", "value"), Input("draw-value", "value"),
        Input("draw-size", "value"), Input("nav-tool", "value"),
    )

    @app.callback(Output("viewer-canvas-spec", "data"),
                  *(Input(key, prop) for key, prop in review_properties if key in canvas_keys),
                  Input("viewer-engine", "value"), Input("nav-tool", "value"),
                  *(Input(key, "value") for key in canvas_options),
                  Input("mesh-layers", "data"), Input("mesh-settings", "data"),
                  *(State(f"slice-{axis}", "value") for axis in "xyz"))
    def describe_canvas(*args):
        """Send display state to the GPU canvas. Slice moves stay in the browser (see qneuro_canvas.js)."""
        state = dict(zip(canvas_keys, args, strict=False))
        engine, tool = args[len(canvas_keys):len(canvas_keys) + 2]
        extra = dict(zip(canvas_options, args[len(canvas_keys) + 2:len(canvas_keys) + 2 + len(canvas_options)], strict=False))
        meshes, mesh_settings, *position = args[len(canvas_keys) + 2 + len(canvas_options):]
        state.update(zip(("slice-x", "slice-y", "slice-z"), position, strict=False))
        base, overlays, comparison = state["base"], state["overlay"] or [], state["viewer-comparison"]
        if not base or engine != "gpu":
            return {"engine": engine or "classic", "volumes": []}
        if not gpu_canvas(engine, comparison, overlays):
            return {"engine": engine, "fallback": True, "volumes": []}
        try:
            sheet = read_review(*(state[key] for key, _ in review_properties), panels=False)[0]
            annotations = state["viewer-annotations"] or ()
            spec = canvas_spec(
                registry, base=base, base_frame=state["volume"], sheet=sheet,
                overlay_paths=[] if comparison == "base" else overlays, settings=state["overlay-settings"],
                base_colorbar="base" in (state["view-toggles"] or ()),
                view={"mode": state["view-mode"], "plane": state["view-plane"], "count": state["view-count"],
                      "coverage": state["view-coverage"], "columns": state["lightbox-columns"],
                      "reverse": "reverse" in (state["lightbox-order"] or ()), "ortho_layout": state["ortho-layout"],
                      "ortho_planes": state["ortho-planes"], "crosshairs": "cursor" in annotations,
                      "orientation": "orientation" in annotations, "interpolation": state["base-interpolation"],
                      "tool": tool, "radiological": "radiological" in (extra["view-radiological"] or ()),
                      "render_tile": "render" in (extra["ortho-render"] or ()),
                      "background": extra["canvas-background"], "crosshair_color": extra["crosshair-color"],
                      "clip": "clip" in (extra["render-clip"] or ()), "clip_depth": extra["render-clip-depth"],
                      "shading": extra["render-shading"], "gamma": extra["base-gamma"],
                      "hero": extra["ortho-hero"], "mesh_slab": extra["mesh-slab"]},
                meshes=meshes or [], mesh_settings=mesh_settings,
            )
        except (OSError, ValueError, np.linalg.LinAlgError, nib.filebasedimages.ImageFileError) as exc:
            return {"engine": engine, "volumes": [], "error": str(exc)}
        focus = state["overlay-focus"]
        spec["focusUrl"] = registry.url(focus) if focus in overlays else ""
        return {**spec, "engine": engine, "position": position}

    app.clientside_callback(
        "function(spec) { window.qneuroCanvas?.apply(spec); return window.dash_clientside.no_update; }",
        Output("viewer-canvas-applied", "data"), Input("viewer-canvas-spec", "data"),
    )
    app.clientside_callback(
        "function(x, y, z) { window.qneuroCanvas?.position([x, y, z]); return window.dash_clientside.no_update; }",
        Output("viewer-canvas-position", "data"),
        Input("slice-x", "value"), Input("slice-y", "value"), Input("slice-z", "value"),
    )

    return read_review, review_properties


def _register_roi_and_export(app, read_review, review_properties):
    """ROI charts and figure download."""
    from dash import Input, Output, State, dcc, no_update
    from plotly import graph_objects as go

    @app.callback(
        Output("roi-tables", "data"), Output("roi-series", "options"),
        Output("roi-series", "value"), Output("roi-load-info", "children"),
        Input("load-roi", "n_clicks"), State("roi-location", "value"),
        State("output", "value"), State("models", "value"), prevent_initial_call=True,
    )
    def load_roi(_click, location, output, models):
        try:
            paths = find_roi_tables(location, output, models)
            options = series_options(read_roi_tables(paths))
            if not options:
                return [], [], None, "No ROI measurements found. Select a qNeuro ROI table or derivatives directory."
            return paths, options, options[0]["value"] if len(options) == 1 else None, f"Loaded {len(paths)} ROI table(s)."
        except (OSError, ValueError) as exc:
            return [], [], None, str(exc)

    @app.callback(Output("roi-age-settings", "style"), Input("roi-mode", "value"))
    def show_visit_fields(mode):
        return {} if mode == "longitudinal" else {"display": "none"}

    roi_fields = (
        ("roi-tables", "data"), ("roi-series", "value"), ("roi-statistic", "value"),
        ("roi-mode", "value"), ("roi-visit-table", "value"), ("roi-age-unit", "value"), ("roi-units", "value"),
    )

    def read_chart(paths, *options):
        return build_roi_chart(read_roi_tables(paths or []), *options)

    @app.callback(
        Output("roi-plot", "figure"), Output("roi-info", "children"), Output("roi-plot", "style"),
        *(Input(key, prop) for key, prop in roi_fields),
    )
    def render_roi(*values):
        if not values[1]:
            return go.Figure(), "", {"display": "none"}
        try:
            chart = read_chart(*values)
            info = f"{len(chart.data)} visits · {chart.data['participant_id'].nunique()} participants"
            if chart.missing_values:
                info += f" · {chart.missing_values} unavailable measurements omitted"
            return plotly_roi(chart), info, {}
        except (OSError, ValueError) as exc:
            return go.Figure(), str(exc), {"display": "none"}

    @app.callback(Output("figure-file", "data"), Output("export-message", "children"),
                  Input("save-figure", "n_clicks"),
                  *(State(key, prop) for key, prop in review_properties),
                  *(State(key, prop) for key, prop in roi_fields),
                  State("figure-title", "value"), State("figure-format", "value"), State("figure-dpi", "value"),
                  State("figure-content", "value"),
                  prevent_initial_call=True)
    def download(_click, *values):
        review, roi = values[:len(review_properties)], values[len(review_properties):-4]
        title, format, dpi, content = values[-4:]
        try:
            sheet, chart, display = None, None, {}
            if content in {"slices", "combined"}:
                if not review[0]:
                    raise ValueError("Select a base image before exporting slices.")
                sheet, _, warnings, display = read_review(*review)
                if warnings:
                    raise ValueError("Resolve the overlay selections before exporting. " + " ".join(warnings))
            if content in {"roi", "combined"}:
                chart = read_chart(*roi)
            data = export_sheet(sheet, chart=chart, title=title or "", format=format, dpi=dpi, **display)
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            return no_update, str(exc)
        return dcc.send_bytes(data, f"qneuro-figure.{format}"), ""



def create_workbench(images=None, print_meshes=(), *, open_images=(), desktop=False, synthetic_maps=None):
    """Build the Workbench app.

    ``images`` opens a standalone viewer; ``open_images`` and ``print_meshes``
    preload the full Workbench; ``synthetic_maps`` ({"t1": path, ...}) opens
    the Synthetic MRI tab with those maps filled in.
    """
    from dash import Dash

    app = Dash(__name__, title="qNeuro Viewer" if images is not None else "qNeuro Workbench")
    jobs = JobQueue()
    _restrict_to_local_browser(app)
    app.index_string = _index_string()

    registry = VolumeRegistry()
    register_canvas_routes(app, registry)

    standalone = images is not None
    print_paths = tuple(dict.fromkeys(str(Path(path).expanduser().resolve()) for path in print_meshes))
    paths = images if standalone else open_images
    options = [{"label": Path(path).name, "value": str(Path(path).resolve())} for path in paths or ()]
    plane_choices = [{"label": name[0], "value": index, "title": name} for index, name in enumerate(PLANES)]
    app.layout = _workbench_layout(standalone, options, print_paths, synthetic_maps)

    if desktop:
        add_native_pickers(app)

    _register_viewer_shell(app)

    register_builder(app, _selection)
    register_qc(app, _selection, _load_volume)
    register_tractometry(app, _selection)
    register_print_view(app, _selection, print_paths)
    if not standalone:
        register_analysis(app)
        register_study(app)
        register_group(app)
        register_synthetic(app)


    _register_navigation(app, standalone, plane_choices)
    _register_run_controls(app, jobs)
    _register_image_browser(app)
    read_review, review_properties = _register_slice_viewer(app, registry)
    _register_roi_and_export(app, read_review, review_properties)
    return app
