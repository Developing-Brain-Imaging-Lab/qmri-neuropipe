"""Guided editing of pipeline YAML without replacing advanced settings."""

from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import yaml

from ..core.config import ConfigLoader, PipelineConfig, UniqueKeyYamlLoader
from ..core.exceptions import ConfigurationError


@dataclass(frozen=True)
class Control:
    path: str
    label: str
    kind: str = "check"
    options: tuple = ()
    fallback: str = ""


PIPELINES = {
    "anat": "Anatomical", "dmri": "Diffusion", "relaxometry": "Relaxometry",
    "fmri": "Functional MRI", "gratio": "Aggregate g-ratio",
}
TRACTOGRAPHY = "dmri.modeling.tractography"

GROUPS = {
    "Study and resources": (
        Control("pipelines", "Pipelines in execution order", "plan"),
        Control("bids_dir", "BIDS directory", "text"),
        Control("output_dir", "Derivatives directory", "text"),
        Control("work_dir", "Work directory", "text"),
        Control("n_cpus", "CPU threads", "integer"),
        Control("skip_existing", "Reuse existing outputs"),
    ),
    "Diffusion": (
        Control("dmri.preprocessing.denoising.enabled", "Denoise"),
        Control("dmri.preprocessing.denoising.method", "Denoising method", "select", ("mrtrix", "mppca", "patch2self", "ants")),
        Control("dmri.preprocessing.degibbs.enabled", "Remove Gibbs ringing"),
        Control("dmri.preprocessing.motion_correction.method", "Motion correction", "select", ("none", "eddy", "ants", "niifreeze")),
        Control("dmri.preprocessing.distcorr.method", "Susceptibility correction", "select", ("none", "topup", "synb0", "drbuddi", "topup+drbuddi")),
        Control("dmri.preprocessing.bias_correction.enabled", "Correct bias field"),
        Control("dmri.modeling.dti.enabled", "Fit diffusion tensor (DTI)", fallback="dmri.modeling.tensor.enabled"),
        Control("dmri.modeling.dki.enabled", "Fit diffusion kurtosis (DKI)"),
        Control("dmri.modeling.noddi.enabled", "Fit NODDI"),
        Control("dmri.modeling.sandi.enabled", "Fit SANDI"),
    ),
    "Diffusion QC": (
        Control("qc.mriqc.enabled", "Run MRIQC"),
        Control("dmri.preprocessing.outliers.enabled", "Enable volume outlier handling"),
        Control("dmri.preprocessing.outliers.method", "Outlier method", "select", ("infqc", "eddy_qc", "threshold", "manual")),
        Control("dmri.preprocessing.outliers.model_path", "infQC SavedModel directory", "text"),
        Control("dmri.preprocessing.outliers.remove", "Exclude volumes flagged by infQC"),
    ),
    "Tractography and tractometry": (
        Control(f"{TRACTOGRAPHY}.tractseg.enabled", "Segment bundles with TractSeg"),
        Control(f"{TRACTOGRAPHY}.mrtrix.enabled", "Generate a whole-brain tractogram"),
        Control(f"{TRACTOGRAPHY}.mrtrix.algorithm", "Tracking algorithm", "select",
                ("iFOD2", "SD_STREAM", "Tensor_Det", "Tensor_Prob")),
        Control(f"{TRACTOGRAPHY}.mrtrix.select", "Number of streamlines", "integer"),
        Control(f"{TRACTOGRAPHY}.mrtrix.act.enabled", "Use anatomically constrained tractography"),
        Control(f"{TRACTOGRAPHY}.mrtrix.act.five_tt", "Existing 5TT image (optional)", "text"),
        Control(f"{TRACTOGRAPHY}.tract_specific.enabled", "Run bundle-specific analysis"),
        Control(f"{TRACTOGRAPHY}.tract_specific.bundles", "TractSeg bundle names (comma-separated)", "list"),
        Control(f"{TRACTOGRAPHY}.tract_specific.metrics", "Model maps (e.g. DTI.FA, DTI.MD)", "list"),
        Control(f"{TRACTOGRAPHY}.tract_specific.profiles.enabled", "Generate along-tract profiles"),
        Control(f"{TRACTOGRAPHY}.tract_specific.profiles.nodes", "Nodes per streamline", "integer"),
        Control(f"{TRACTOGRAPHY}.tract_specific.track_density.enabled", "Write track density maps"),
    ),
    "Anatomical": (
        Control("anat.preprocessing.denoising.enabled", "Denoise"),
        Control("anat.preprocessing.degibbs.enabled", "Remove Gibbs ringing", fallback="anat.preprocessing.gibbs.enabled"),
        Control("anat.preprocessing.bias_correction.enabled", "Correct bias field"),
        Control("anat.preprocessing.brain_masking.enabled", "Extract brain"),
        Control("anat.preprocessing.brain_masking.method", "Brain extraction method", "select", ("synthstrip", "fsl", "hd-bet")),
    ),
    "Anatomical segmentation": (
        Control("anat.segmentation.enabled", "Run atlas-based segmentation"),
        Control("anat.segmentation.atlas_file", "Atlas label image", "text"),
        Control("anat.segmentation.atlas_labels", "Atlas label lookup file", "text"),
        Control("anat.preprocessing.recon_all.enabled", "Run FreeSurfer recon-all"),
        Control("anat.fastsurfer.enabled", "Run FastSurfer"),
        Control("anat.fastsurfer.mode", "FastSurfer mode", "select", ("segmentation", "full")),
        Control("anat.fastsurfer.runtime", "FastSurfer runtime", "select", ("native", "docker", "apptainer", "singularity")),
        Control("anat.fastsurfer.image", "FastSurfer container image", "text"),
        Control("anat.deepprep.enabled", "Run DeepPrep"),
        Control("anat.deepprep.runtime", "DeepPrep runtime", "select", ("native", "docker", "apptainer", "singularity")),
        Control("anat.deepprep.image", "DeepPrep container image", "text"),
        Control("anat.super_synth.enabled", "Run SuperSynth segmentation"),
        Control("anat.super_synth.compute_volumes", "Compute SuperSynth regional volumes"),
    ),
    "Relaxometry": (
        Control("relaxometry.preprocessing.denoising.enabled", "Denoise"),
        Control("relaxometry.preprocessing.degibbs.enabled", "Remove Gibbs ringing"),
        Control("relaxometry.preprocessing.motion_correction.enabled", "Correct motion across contrasts"),
        Control("relaxometry.modeling.despot1.enabled", "Fit DESPOT1"),
        Control("relaxometry.modeling.despot1.use_hifi", "Use IR-SPGR for DESPOT1-HIFI"),
        Control("relaxometry.modeling.despot2.enabled", "Fit DESPOT2"),
        Control("relaxometry.modeling.despot2fm.enabled", "Fit DESPOT2-FM"),
        Control("relaxometry.modeling.mcdespot.enabled", "Fit mcDESPOT"),
    ),
    "Functional MRI": (
        Control("fmriprep.enabled", "Run fMRIPrep"),
        Control("fmriprep.container_path", "Apptainer image", "text"),
        Control("fmriprep.docker_image", "Docker image", "text"),
        Control("fmriprep.fs_license_file", "FreeSurfer license file", "text"),
    ),
}
CONTROLS = tuple(item for group in GROUPS.values() for item in group)
GUIDANCE = {
    "Study and resources": "Pipelines run in the order shown.",
    "Diffusion": "Use TOPUP when you have suitable reverse phase-encoding data. Choose model fits to match your acquisition.",
    "Diffusion QC": "Select infQC to score volumes with a SavedModel. Leave exclusion unchecked to review flags without dropping volumes.",
    "Relaxometry": "Choose DESPOT1 first for the downstream DESPOT fits. HIFI also needs an IR-SPGR series.",
    "Tractography and tractometry": "TractSeg produces bundle masks. Enable the model that produces each map you want to sample. Edit YAML directly for custom inclusion and exclusion ROIs.",
}
STARTER = "pipelines:\n- dmri\nn_cpus: 4\nskip_existing: true\n"


def move_pipeline(plan, pipeline, direction):
    order = list(plan or [])
    if pipeline in order:
        index = order.index(pipeline)
        destination = index + direction
        if 0 <= destination < len(order):
            order[index], order[destination] = order[destination], order[index]
    return order


def settings_diff(original, draft):
    """Compare settings without highlighting changes that only affect formatting."""
    before = yaml.safe_dump(parse_document(original), sort_keys=True).splitlines()
    after = yaml.safe_dump(parse_document(draft), sort_keys=True).splitlines()
    return list(unified_diff(before, after, fromfile="Starting settings", tofile="Draft settings", lineterm=""))


def parse_document(text):
    data = yaml.load(text or "{}", Loader=UniqueKeyYamlLoader)
    if not isinstance(data, dict):
        raise ValueError("The YAML must contain a mapping of pipeline settings.")
    return data


def _get(data, path):
    for key in path.split("."):
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def control_values(text):
    from ..cli import _resolve_pipeline_plan

    data = parse_document(text)
    config = PipelineConfig(config_data=data)
    values = []
    for control in CONTROLS:
        value = _get(data, control.path)
        if control.fallback and _get(data, control.path.rsplit(".", 1)[0]) is None:
            value = _get(data, control.fallback)
        if control.path in {"skip_existing", "n_cpus"}:
            value = config.get(control.path)
        if control.kind == "check":
            value = ["enabled"] if value is True else []
        elif control.kind == "plan":
            value = _resolve_pipeline_plan(config, None)
        elif control.kind == "select" and value not in control.options:
            value = None
        elif control.kind == "list":
            value = ", ".join(value) if isinstance(value, list) and all(isinstance(item, str) for item in value) else None
        values.append(value)
    return values


def _patch(data, path, value, *, clear=False):
    keys = path.split(".")
    node = data
    for key in keys[:-1]:
        if not isinstance(node.get(key), dict):
            if clear and key not in node:
                return
            if node.get(key) is not None:
                raise ValueError(f"Cannot edit {path}. {key} must be a YAML mapping.")
        node[key] = dict(node.get(key) or {})
        node = node[key]
    if clear:
        node.pop(keys[-1], None)
    else:
        node[keys[-1]] = value


def apply_controls(text, previous, current):
    data = parse_document(text)
    changed = False
    for control, before, after in zip(CONTROLS, previous, current, strict=True):
        if before == after:
            continue
        if control.kind == "select" and not after:
            continue
        changed = True
        path = control.path
        if control.fallback and _get(data, path.rsplit(".", 1)[0]) is None:
            legacy = control.fallback.rsplit(".", 1)[0]
            if _get(data, legacy) is not None:
                path = control.fallback
        if control.kind == "plan":
            data.pop("pipeline", None)
            _patch(data, path, list(after or []))
        elif control.kind == "check":
            _patch(data, path, "enabled" in (after or []))
        elif control.kind == "list":
            _patch(data, path, [item.strip() for item in re.split(r"[,\n]", after or "") if item.strip()])
        else:
            if control.kind == "integer" and after is not None and (after < 1 or after != int(after)):
                raise ValueError(f"{control.label} must be a positive whole number.")
            _patch(data, path, after, clear=after in ("", None))
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True) if changed else text


def validate_document(text):
    from ..cli import _resolve_pipeline_plan, validate_required_arguments
    from ..workflows.pipelines.anat_config import parse_anatomical_config
    from ..workflows.pipelines.relaxometry_config import parse_relaxometry_config

    data = ConfigLoader._expand_env_vars(parse_document(text))
    config = PipelineConfig.from_dict(data)
    plan = _resolve_pipeline_plan(config, None)
    validate_required_arguments(config)
    if "anat" in plan:
        anatomy = parse_anatomical_config(config)
        if anatomy.segmentation.enabled and not anatomy.segmentation.atlas_file:
            raise ConfigurationError("Choose an atlas label image for anatomical segmentation.")
    if "relaxometry" in plan:
        modeling = parse_relaxometry_config(config).modeling
        if not modeling.despot1.get("enabled") and any(
            item.get("enabled") for item in (modeling.despot2, modeling.despot2fm, modeling.mcdespot)
        ):
            raise ConfigurationError("Enable DESPOT1 or DESPOT1-HIFI for the downstream relaxometry fits.")
    if "fmri" in plan and not config.get("fmriprep.enabled", False):
        raise ConfigurationError("The fMRI workflow requires fmriprep.enabled: true.")
    if "dmri" in plan and config.get("dmri.preprocessing.outliers.enabled", False):
        method = config.get("dmri.preprocessing.outliers.method")
        if method in {"infqc", "deep_learning"} and not config.get("dmri.preprocessing.outliers.model_path"):
            raise ConfigurationError("Set the infQC SavedModel directory before using infQC.")
    if "dmri" in plan:
        tract_cfg = config.get(TRACTOGRAPHY) or {}
        specific = tract_cfg.get("tract_specific") or {}
        profiles = specific.get("profiles") or {}
        if profiles.get("enabled") and not specific.get("enabled"):
            raise ConfigurationError("Enable bundle-specific analysis to generate along-tract profiles.")
        if specific.get("enabled"):
            bundles = specific.get("bundles") or []
            if not isinstance(bundles, list) or not bundles:
                raise ConfigurationError("Enter at least one bundle for bundle-specific analysis.")
            if not all(isinstance(bundle, str) or isinstance(bundle, dict) and bundle.get("name") for bundle in bundles):
                raise ConfigurationError("Specify each bundle by name or as a named ROI definition.")
            if not specific.get("metrics") and profiles.get("enabled"):
                raise ConfigurationError("Enter at least one model map for along-tract profiles.")
            if profiles.get("enabled") and int(profiles.get("nodes", 100)) < 2:
                raise ConfigurationError("Along-tract profiles require at least two nodes per streamline.")
            if (tract_cfg.get("mrtrix") or {}).get("enabled") is False:
                raise ConfigurationError("Enable MRtrix whole-brain tractography for bundle-specific analysis.")
            if any(isinstance(bundle, str) or bundle.get("source", "roi").lower() == "tractseg" for bundle in bundles):
                if not (tract_cfg.get("tractseg") or {}).get("enabled"):
                    raise ConfigurationError("Enable TractSeg to use named TractSeg bundles.")
    return config, plan


def check_session_inputs(config, plan, subject, session):
    """Check native TOPUP input coverage without writing BIDS sidecars."""
    from ..io.dmri.bids import bids_find_dwi, bids_find_epi_fieldmaps
    from ..workflows.pipelines.dmri import _find_dwi_fieldmap_groups, _partition_dwi_inputs, _select_dwi_inputs
    from ..workflows.pipelines.integrated_preprocessing_workflow import (
        _post_tortoise_distcorr_requested, _resolve_tortoise_v4_config,
    )

    if "dmri" not in plan:
        return ["The pipeline plan has no diffusion workflow."]
    directory = config.bids_dir / f"sub-{subject}"
    if session:
        directory /= f"ses-{session}"
    if not directory.is_dir():
        raise ValueError("The selected participant/session is absent from the BIDS directory in this YAML.")
    dmri = config.get("dmri") or {}
    dwis = _select_dwi_inputs(bids_find_dwi(directory / "dwi", derive_timing_sidecars=False), dmri)
    if not dwis:
        return ["No DWI files match the selected session and diffusion input filters."]
    messages = [f"{len(dwis)} DWI acquisition(s) match the diffusion input filters."]
    preproc = dmri.get("preprocessing") or {}
    distcorr = preproc.get("distcorr") or {}
    tortoise_enabled, tortoise = _resolve_tortoise_v4_config(preproc)
    if _post_tortoise_distcorr_requested(preproc) or (tortoise_enabled and str(tortoise.get("epi", "off")).lower() != "off"):
        return [*messages, "This configuration uses a TORTOISE distortion route. Native TOPUP coverage was not checked."]
    if distcorr.get("method") not in {"topup", "topup+drbuddi"}:
        return [*messages, "Native TOPUP is disabled in the current configuration."]
    fieldmaps = bids_find_epi_fieldmaps(directory / "fmap")
    for _, files in _partition_dwi_inputs(dwis, dmri):
        groups = _find_dwi_fieldmap_groups(files, dwis, fieldmaps, use_external_references=True)
        matched = {item.img for group in groups for item in group["targets"]}
        for dwi in files:
            if dwi.img in matched:
                note = "matching opposite phase-encoding reference"
            elif distcorr.get("fallback"):
                note = "no matching opposite phase-encoding reference. Synb0 fallback requires a usable anatomical image"
            else:
                note = "no matching opposite phase-encoding reference. Native TOPUP cannot run for this acquisition"
            messages.append(f"{dwi.img.name} · {note}.")
    return messages


def save_document(text, destination):
    if not destination or Path(destination).suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Enter a new filename ending in .yaml or .yml.")
    path = Path(destination).expanduser()
    try:
        with TemporaryDirectory(prefix=".qneuro-yaml-", dir=path.parent) as directory:
            staged = Path(directory) / path.name
            staged.write_text(text, encoding="utf-8")
            path.hardlink_to(staged)
    except FileExistsError as exc:
        raise ValueError(f"{path} already exists. Choose a new filename.") from exc
    return path.resolve()


def _control_id(control):
    return "yaml-" + control.path.replace(".", "-")


def builder_layout():
    from dash import dcc, html

    def widget(field):
        component_id = _control_id(field)
        if field.kind == "check":
            return dcc.Checklist([{"label": field.label, "value": "enabled"}], [], id=component_id, className="choices")
        if field.kind in {"plan", "select"}:
            options = PIPELINES if field.kind == "plan" else list(field.options)
            component = dcc.Dropdown(options, id=component_id, multi=field.kind == "plan",
                                     placeholder="Select pipelines" if field.kind == "plan" else "Use configured method")
        else:
            component = dcc.Input(id=component_id, debounce=True, type="number" if field.kind == "integer" else "text",
                                  min=1 if field.kind == "integer" else None)
        children = [html.Label(field.label, htmlFor=component_id), component]
        if field.kind == "plan":
            children.extend([
                html.Label("Reorder workflow", htmlFor="yaml-order-item"),
                dcc.Dropdown(id="yaml-order-item", placeholder="Select a workflow to move"),
                html.Button("Move up", id="yaml-move-up", disabled=True),
                html.Button("Move down", id="yaml-move-down", disabled=True),
            ])
        return html.Div(children)

    return [
        html.Section([
            html.H2("Build a pipeline YAML"),
            dcc.Input(id="yaml-source", placeholder="/path/to/existing.yaml", debounce=True),
            html.Button("Open YAML", id="yaml-open"),
            html.Button("Read settings from editor", id="yaml-read"),
            *[html.Details([html.Summary(title), html.P(GUIDANCE[title]) if title in GUIDANCE else None,
                           *(widget(item) for item in fields)], open=index == 0)
              for index, (title, fields) in enumerate(GROUPS.items())],
            html.Button("Apply selections", id="yaml-apply", className="primary"),
        ]),
        html.Section([
            html.H2("YAML editor"),
            html.P("Edit any supported settings here. Applying form selections rewrites YAML formatting and comments; "
                   "the original file stays intact."),
            dcc.Textarea(id="yaml-editor", value=STARTER, spellCheck=False, className="yaml-source"),
            html.Details([
                html.Summary("Review changes"),
                html.Div(id="yaml-diff-status", className="note", role="status"),
                html.Pre(id="yaml-diff", className="yaml-diff", hidden=True),
            ]),
            html.Button("Validate", id="yaml-validate"),
            html.Button("Check selected session", id="yaml-check-session"),
            html.Div(id="yaml-session-info", role="status", className="note"),
            html.Button("Download YAML", id="yaml-download"),
            dcc.Download(id="yaml-file"),
            html.Label("Save a new file for a Workbench run", htmlFor="yaml-destination"),
            dcc.Input(id="yaml-destination", placeholder="/path/to/new-pipeline.yaml", debounce=True),
            html.Button("Save copy and use in Pipeline", id="yaml-save", className="primary"),
            dcc.Store(id="yaml-snapshot"),
            dcc.Store(id="yaml-original", data=STARTER),
            dcc.Store(id="yaml-saved-run"),
            html.Div(id="yaml-info", role="status", className="note"),
        ]),
    ]


def register_builder(app, parse_selection):
    from dash import Input, Output, State, ctx, dcc, html, no_update
    from nibabel.filebasedimages import ImageFileError

    controls = [_control_id(item) for item in CONTROLS]
    actions = ["yaml-open", "yaml-read", "yaml-apply", "yaml-validate", "yaml-download", "yaml-save"]
    actions += ["yaml-move-up", "yaml-move-down"]
    plan_index = next(index for index, item in enumerate(CONTROLS) if item.kind == "plan")

    @app.callback(Output("yaml-session-info", "children"), Input("yaml-check-session", "n_clicks"),
                  State("selection", "value"), State("yaml-editor", "value"), State("yaml-snapshot", "data"),
                  *(State(component, "value") for component in controls), prevent_initial_call=True)
    def check_session(_, selection, document, snapshot, *current):
        try:
            subject, session = parse_selection(selection)
            draft = apply_controls(document, snapshot or current, current)
            config, plan = validate_document(draft)
            messages = check_session_inputs(config, plan, subject, session)
        except (OSError, ValueError, TypeError, AttributeError, ImageFileError, yaml.YAMLError, ConfigurationError) as exc:
            return str(exc)
        return html.Ul([html.Li(message) for message in messages])

    @app.callback(Output("yaml-order-item", "options"), Output("yaml-move-up", "disabled"),
                  Output("yaml-move-down", "disabled"), Input(controls[plan_index], "value"),
                  Input("yaml-order-item", "value"))
    def order_controls(plan, item):
        plan = plan or []
        index = plan.index(item) if item in plan else -1
        return [{"value": key, "label": PIPELINES[key]} for key in plan], index <= 0, not 0 <= index < len(plan) - 1

    @app.callback(Output("yaml-diff-status", "children"), Output("yaml-diff", "children"),
                  Output("yaml-diff", "hidden"), Input("yaml-original", "data"),
                  Input("yaml-editor", "value"), Input("yaml-snapshot", "data"),
                  *(Input(component, "value") for component in controls))
    def review(original, document, snapshot, *current):
        try:
            draft = apply_controls(document, snapshot or current, current)
            lines = settings_diff(original, draft)
        except (ValueError, TypeError, yaml.YAMLError) as exc:
            return f"Correct the YAML to review changes. {exc}", [], True
        if not lines:
            return "No settings have changed.", [], True
        message = "Includes unapplied form selections." if draft != document else "Comparing with the starting YAML."
        markup = [html.Span(line + "\n", className=(
            "diff-add" if line.startswith("+") else "diff-remove" if line.startswith("-") else ""
        )) for line in lines]
        return message, markup, False

    @app.callback(
        Output("yaml-editor", "value"), Output("yaml-snapshot", "data"), Output("yaml-info", "children"),
        Output("yaml-file", "data"), Output("yaml-saved-run", "data"),
        *(Output(component, "value") for component in controls),
        Output("yaml-original", "data"),
        *(Input(action, "n_clicks") for action in actions),
        State("yaml-source", "value"), State("yaml-destination", "value"), State("yaml-editor", "value"),
        State("yaml-snapshot", "data"), *(State(component, "value") for component in controls),
        State("yaml-order-item", "value"),
    )
    def edit(*args):
        source, destination, document, snapshot, *current, order_item = args[len(actions):]
        action = ctx.triggered_id
        unchanged = [no_update] * len(controls)
        try:
            if action in {"yaml-move-up", "yaml-move-down"}:
                direction = -1 if action == "yaml-move-up" else 1
                unchanged[plan_index] = move_pipeline(current[plan_index], order_item, direction)
                return no_update, no_update, "Workflow order updated in the form.", no_update, no_update, *unchanged, no_update
            if action in {None, "yaml-open", "yaml-read"}:
                if action == "yaml-open":
                    if not source:
                        raise ValueError("Enter the path to an existing YAML file.")
                    document = Path(source).expanduser().read_text(encoding="utf-8")
                try:
                    values = control_values(document)
                except (ValueError, TypeError, yaml.YAMLError, ConfigurationError) as exc:
                    return document, no_update, f"Edit the YAML before loading form settings. {exc}", no_update, no_update, *unchanged, no_update
                original = document if action == "yaml-open" else no_update
                return document, values, "Form selections loaded from YAML.", no_update, no_update, *values, original
            document = apply_controls(document, snapshot or current, current)
            if action == "yaml-apply":
                return document, current, "Selections applied to the editor.", no_update, no_update, *unchanged, no_update
            config, plan = validate_document(document)
            message = "Configuration checks passed. Pipeline order: " + " → ".join(PIPELINES[item] for item in plan)
            if action == "yaml-download":
                return document, current, message, dcc.send_string(document, "qneuro-pipeline.yaml"), no_update, *unchanged, no_update
            if action == "yaml-save":
                saved = save_document(document, destination)
                paths = {key: str(config.get(key) or "") for key in ("bids_dir", "output_dir", "work_dir", "models_dir")}
                return document, current, f"Saved {saved}.", no_update, {"path": str(saved), **paths}, *unchanged, no_update
            return document, current, message, no_update, no_update, *unchanged, no_update
        except (OSError, ValueError, TypeError, AttributeError, yaml.YAMLError, ConfigurationError) as exc:
            return no_update, no_update, str(exc), no_update, no_update, *unchanged, no_update
