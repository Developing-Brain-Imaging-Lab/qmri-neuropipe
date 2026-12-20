"""Review and launch spatial group analyses from Workbench."""

import json
from itertools import islice
from pathlib import Path
from time import monotonic_ns

from .group_analysis import METHODS, group_script, make_plan
from .study_analysis import KEYS
from .tbss import plan_tbss, tbss_script


def group_layout():
    from dash import dcc, html

    def field(label, key, placeholder=None, **kwargs):
        return [html.Label(label, htmlFor=key), dcc.Input(id=key, placeholder=placeholder, **kwargs)]

    return [
        html.Aside([
            html.H2("Group analysis"),
            html.Label("Spatial method", htmlFor="group-method"),
            dcc.Dropdown(METHODS, "tbss", id="group-method", clearable=False),
            html.P(id="group-guide", className="note"),
            *field("Image manifest", "group-images", "/path/to/images.tsv"),
            *field("Group mask", "group-mask", "/path/to/mask.nii.gz"),
            *field("NeuroSett cohort export (optional)", "group-cohort", "/path/to/cohort.tsv"),
            *field("NeuroSett visit export (optional)", "group-visits", "/path/to/phenotype.tsv"),
            *field("Group column (optional)", "group-field", "group"),
            *field("Reference group", "group-reference", "control"),
            *field("Comparison group", "group-comparison", "case"),
            *field("Numeric covariates (optional)", "group-covariates", "age_at_scan, motion"),
            *field("Positive effect to test (optional)", "group-effect", "Default: comparison > reference, or mean > 0"),
            html.Div([
                html.Label("GBSS TFCE mode", htmlFor="group-tfce"),
                dcc.Dropdown({"2d": "Skeleton (2D)", "3d": "Volumetric (3D)"}, id="group-tfce"),
            ], id="group-gbss-options"),
            *field("Permutations", "group-permutations", type="number", min=1, step=1, value=5000),
            html.Button("Review inputs and design", id="group-review", className="primary"),
        ]),
        html.Section([
            html.H2("Image order and design"),
            html.Details([
                html.Summary("Prepare native FA for TBSS"),
                html.P("Use the image manifest with native FA maps, or find maps in a derivatives folder using a NeuroSett cohort."),
                *field("Native FA derivatives folder", "tbss-derivatives", "Uses the derivatives directory at the top"),
                *field("Native FA filename pattern", "tbss-pattern", "*_FA.nii*", value="*_FA.nii*"),
                *field("FA template (optional)", "tbss-template", "Use FSL FMRIB58"),
                *field("Custom projection search-rule mask", "tbss-search", "/path/to/search-mask.nii.gz"),
                *field("Custom FNIRT configuration", "tbss-config", "/path/to/target.cnf"),
                *field("FA skeleton threshold", "tbss-threshold", type="number", min=0, max=1, step=.01, value=.2),
                *field("Save preparation plan to", "tbss-destination", "/path/to/tbss-plan.json"),
                html.Button("Review and save TBSS plan", id="tbss-review"),
                html.Div(id="tbss-prep-status", role="status", className="note"),
                html.Div(id="tbss-prep-preview"),
                dcc.Store(id="tbss-plan"),
                html.Button("Open preparation in Analysis", id="tbss-open"),
            ]),
            html.Details([
                html.Summary("Review TBSS preparation and group results"),
                *field("Preparation or results folder", "group-result-folder", "Use the latest Analysis run"),
                html.Button("Find QC images", id="group-find-qc"),
                html.Label("Viewer image", htmlFor="group-qc-image"),
                dcc.Dropdown(id="group-qc-image"),
                html.Button("Open in Viewer", id="group-view-result"),
                html.Button("Use reviewed TBSS preparation", id="tbss-use"),
                html.Div(id="group-qc-status", role="status", className="note"),
                dcc.Store(id="group-viewer"),
            ]),
            html.Div(id="group-review-status", role="status", className="note"),
            html.Div(id="group-preview", className="analysis-preview"),
            dcc.Store(id="group-plan"),
            *field("Save the reviewed plan to", "group-destination", "/path/to/group-plan.json"),
            html.Button("Save plan and open in Analysis", id="group-open", className="primary"),
            html.Div(id="group-save-status", role="status", className="note"),
            dcc.Store(id="group-analysis"),
        ]),
    ]


def register_group(app):
    from dash import Input, Output, State, ctx, html, no_update
    from nibabel.filebasedimages import ImageFileError

    @app.callback(Output("group-guide", "children"), Output("group-gbss-options", "style"),
                  Input("group-method", "value"))
    def method_guide(method):
        text = {
            "tbss": "Use one image per participant already projected onto the same FA skeleton.",
            "vbm": "Use modulated, smoothed gray-matter maps in a common space.",
            "gbss": "Use maps prepared with the same GBSS protocol and choose its TFCE mode.",
        }
        return text.get(method, ""), {} if method == "gbss" else {"display": "none"}

    @app.callback(Output("group-plan", "data"), Output("group-preview", "children"),
                  Output("group-review-status", "children"), Input("group-review", "n_clicks"),
                  *(State(f"group-{name}", "value") for name in (
                      "method", "images", "mask", "cohort", "visits", "field", "reference", "comparison",
                      "covariates", "effect", "permutations", "tfce",
                  )), prevent_initial_call=True)
    def review(_click, *fields):
        fields = [value.strip() or None if isinstance(value, str) else value for value in fields]
        try:
            plan = make_plan(*fields)
        except (OSError, TypeError, ValueError, ImageFileError) as exc:
            return None, "", str(exc)
        preview = html.Table([
            html.Thead(html.Tr([html.Th(name) for name in ("Volume", *KEYS, "Image", *plan["columns"])])),
            html.Tbody([html.Tr([html.Td(value) for value in (
                i, *(row[key] for key in KEYS), row["image"]["path"], *(f"{cell:.6g}" for cell in design),
            )]) for i, (row, design) in enumerate(islice(zip(plan["rows"], plan["design"], strict=False), 100))]),
        ])
        status = f"{len(plan['rows'])} participants · {plan['contrast_name']} · TFCE {plan['tfce'].upper()}"
        if len(plan["rows"]) > 100:
            status += " · First 100 rows shown"
        return plan, preview, status

    @app.callback(Output("group-analysis", "data"), Output("group-save-status", "children"),
                  Input("group-open", "n_clicks"), Input("tbss-open", "n_clicks"),
                  State("tbss-plan", "data"), State("group-plan", "data"),
                  State("group-destination", "value"), prevent_initial_call=True)
    def save(_click, _prep, prep, plan, destination):
        if ctx.triggered_id == "tbss-open":
            if not prep:
                return no_update, "Review and save a TBSS preparation plan first."
            return prep, "TBSS preparation script loaded."
        try:
            if not plan or not destination:
                raise ValueError("Review a design and enter a new filename for the group plan.")
            path = Path(destination).expanduser().resolve()
            if path.suffix.lower() != ".json":
                raise ValueError("Use a .json filename for the plan.")
            with path.open("x", encoding="utf-8") as stream:
                json.dump(plan, stream, indent=2)
        except FileExistsError:
            return no_update, "Choose a new filename. The existing plan was preserved."
        except (OSError, ValueError) as exc:
            return no_update, str(exc)
        return {"path": str(path), "script": group_script(path), "language": "python",
                "method": plan["method"], "event": monotonic_ns()}, f"Saved {path}."


    @app.callback(Output("tbss-plan", "data"), Output("tbss-prep-preview", "children"),
                  Output("tbss-prep-status", "children"), Input("tbss-review", "n_clicks"),
                  *(State(key, "value") for key in (
                      "group-images", "group-cohort", "tbss-derivatives", "output", "tbss-pattern",
                      "tbss-template", "tbss-search", "tbss-config", "tbss-threshold", "tbss-destination",
                  )), prevent_initial_call=True)
    def review_tbss(_click, manifest, cohort, derivatives, pipeline_output, pattern, target, mask, config,
                    threshold, destination):
        try:
            if not destination or Path(destination).suffix.lower() != ".json":
                raise ValueError("Enter a new .json filename for the preparation plan.")
            path = Path(destination).expanduser().resolve()
            plan = plan_tbss(manifest=None if derivatives else manifest, derivatives=derivatives or pipeline_output,
                             cohort=cohort, pattern=pattern, target=target, search_mask=mask, fnirt_config=config,
                             threshold=threshold)
            with path.open("x", encoding="utf-8") as stream:
                json.dump(plan, stream, indent=2)
        except FileExistsError:
            return None, "", "Choose a new filename. The existing preparation plan was preserved."
        except (OSError, TypeError, ValueError, ImageFileError) as exc:
            return None, "", str(exc)
        preview = html.Ol([html.Li(f"{row['participant_id']} · {row['session_id']} · {row['image']['path']}")
                           for row in plan["rows"][:100]])
        handoff = {"path": str(path), "script": tbss_script(path), "language": "python", "method": "tbss",
                   "event": monotonic_ns()}
        return handoff, preview, f"Saved {len(plan['rows'])} visits with target {plan['target']['path']}."

    @app.callback(Output("group-qc-image", "options"), Output("group-qc-image", "value"),
                  Input("group-find-qc", "n_clicks"), State("group-result-folder", "value"),
                  State("analysis-directory", "data"), prevent_initial_call=True)
    def find_qc(_click, folder, latest):
        options = [{"label": label, "value": json.dumps([str(base), str(overlay)])}
                   for label, base, overlay in group_views(folder or latest)]
        return options, options[0]["value"] if options else None

    @app.callback(Output("group-viewer", "data"), Output("group-images", "value"), Output("group-mask", "value"),
                  Output("group-method", "value"), Output("group-qc-status", "children"),
                  Input("group-view-result", "n_clicks"), Input("tbss-use", "n_clicks"),
                  State("group-qc-image", "value"), State("group-result-folder", "value"),
                  State("analysis-directory", "data"), prevent_initial_call=True)
    def launch_qc(_view, _use, selected, folder, latest):
        root = folder or latest
        if ctx.triggered_id == "tbss-use":
            prep = group_folder(root, "tbss-preparation")
            if prep and (prep / "projected-images.tsv").is_file() and (prep / "mean_FA_skeleton_mask.nii.gz").is_file():
                return (no_update, str(prep / "projected-images.tsv"), str(prep / "mean_FA_skeleton_mask.nii.gz"),
                        "tbss", "Projected FA and its skeleton mask are loaded. Review inputs and design.")
            return (no_update,) * 4 + ("Choose a completed TBSS preparation folder.",)
        for label, base, overlay in group_views(root):
            if selected == json.dumps([str(base), str(overlay)]):
                return {"path": str(base), "overlay": str(overlay), "label": label,
                        "event": monotonic_ns()}, no_update, no_update, no_update, ""
        return (no_update,) * 4 + ("Find and select a QC or result image.",)


def group_folder(root, name):
    if not root:
        return None
    path = Path(root).expanduser().resolve()
    return path if path.name == name else path / name


def group_views(root):
    prep = group_folder(root, "tbss-preparation")
    results = group_folder(root, "group-analysis")
    views = []
    if prep:
        mean, target = prep / "mean_FA.nii.gz", prep / "target_FA.nii.gz"
        views.append(("Mean FA · thresholded skeleton", mean, prep / "mean_FA_skeleton_mask.nii.gz"))
        views.extend((f"Registration · {label}", target, path) for label, path in registered_views(prep))
    if results:
        plan_path = results / "group-plan.json"
        base = results / "mask.nii.gz"
        if plan_path.is_file():
            try:
                plan = json.loads(plan_path.read_text(encoding="utf-8"))
                manifest = Path(plan["sources"]["image_manifest"]["path"])
                if manifest.name == "projected-images.tsv":
                    candidate = manifest.parent / "mean_FA.nii.gz"
                    if candidate.is_file():
                        base = candidate
            except (OSError, ValueError, KeyError, TypeError):
                pass
        views.append(("Corrected TFCE · 1 − p", base, results / "group_tfce_corrp_tstat1.nii.gz"))
        views.append(("Contrast t-statistic", base, results / "group_tstat1.nii.gz"))
    return [(label, base, overlay) for label, base, overlay in views if base.is_file() and overlay.is_file()]


def registered_views(prep):
    try:
        plan = json.loads((prep / "preparation-plan.json").read_text(encoding="utf-8"))
        return [(f"{row['participant_id']} · {row['session_id']}", prep / f"vol-{index:05d}_registered_FA.nii.gz")
                for index, row in enumerate(plan["rows"])]
    except (OSError, ValueError, KeyError, TypeError):
        return []
