"""Local R and Python script editing, execution, and result review."""

import base64
import csv
from datetime import datetime, timezone
import hashlib
from itertools import islice
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile, mkdtemp
from threading import Lock, Thread


LANGUAGES = {"python": (".py", sys.executable), "r": (".R", "Rscript")}
STARTER = 'from pathlib import Path\n\nprint(f"Working directory: {Path.cwd()}")\n'


def tract_script(path, tract, metric, statistic):
    """Build a base-R example using the selected profile and statistic."""
    source, bundle, measure, stat = [json.dumps(value, ensure_ascii=False)
                                     for value in (str(path), tract, metric, statistic)]
    return f'''# qNeuro tractometry profile. Nodes use the order stored in the tractogram.
input <- {source}
bundle <- {bundle}
metric <- {measure}
statistic <- {stat}
result_dir <- Sys.getenv("QNEURO_ANALYSIS_OUTPUT", unset = ".")

profiles <- read.delim(input, colClasses = c(tract = "character", metric = "character"))
profile <- profiles[profiles$tract == bundle & profiles$metric == metric, , drop = FALSE]
if (!nrow(profile)) stop("Bundle and metric are absent from this table.")
profile <- profile[order(profile$node), ]
# Insert missing nodes so the line does not connect over gaps.
nodes <- seq(min(profile$node), max(profile$node))
values <- profile[[statistic]][match(nodes, profile$node)]

write.table(profile, file.path(result_dir, "bundle-profile.tsv"),
            sep = "\\t", row.names = FALSE, quote = FALSE)
png(file.path(result_dir, "bundle-profile.png"), width = 6.5, height = 3.4,
    units = "in", res = 300)
plot(nodes, values, type = "o", col = "#087e8b", pch = 16, lwd = 2,
     xlab = "Tract node (stored order)", ylab = paste(statistic, metric),
     main = bundle)
invisible(dev.off())
'''


def script_path(value, language=None):
    if not value:
        raise ValueError("Enter a path to a .py or .R script.")
    path = Path(value).expanduser().absolute()
    allowed = {entry[0].lower() for entry in LANGUAGES.values()}
    if language:
        allowed = {LANGUAGES[language][0].lower()}
    if path.suffix.lower() not in allowed:
        raise ValueError("Use a script filename with the extension for the selected language.")
    return path


def save_script(path, script, opened=None):
    if opened is None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(script)
        return None
    if opened["path"] != str(path) or path.is_symlink():
        raise ValueError("Reopen the file at this path before saving changes.")
    if hashlib.sha256(path.read_bytes()).hexdigest() != opened["sha256"]:
        raise ValueError("This script changed on disk. Reopen it or save a new copy.")
    content = script.encode("utf-8")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            staged.chmod(stat.S_IMODE(path.stat().st_mode))
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    return {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}


class AnalysisRun:
    """Run one script at a time with a persistent log and per-run outputs."""

    def __init__(self):
        self.lock = Lock()
        self.process = None
        self.directory = None
        self.status = "Ready"
        self.stopping = False

    def start(self, language, script, interpreter, working_dir, output_root, source=None):
        if not script or not script.strip():
            raise ValueError("Enter a script to run.")
        if not output_root:
            raise ValueError("Enter a folder for analysis runs.")
        suffix, default = LANGUAGES[language]
        executable = shutil.which(os.path.expanduser(interpreter.strip() or default)) if interpreter else shutil.which(default)
        if not executable:
            raise ValueError(f"Cannot find the selected interpreter. Enter the path to {Path(default).name}.")
        executable = str(Path(executable).absolute())
        work = Path(working_dir).expanduser().resolve() if working_dir else None
        if work and not work.is_dir():
            raise ValueError("Enter an existing working directory.")

        with self.lock:
            if self.process is not None:
                raise ValueError("An analysis script is already running.")
            root = Path(output_root).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            directory = Path(mkdtemp(prefix="analysis-", dir=root))
            script_file = directory / f"script{suffix}"
            script_file.write_text(script, encoding="utf-8")
            flags = ["-u"] if language == "python" else []
            command = [executable, *flags, str(script_file)]
            env = {**os.environ, "QNEURO_ANALYSIS_OUTPUT": str(directory)}
            record = {
                "command": command,
                "language": language,
                "working_directory": str(work or directory),
                "source_context": source,
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            manifest = directory / "run.json"
            manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
            self.directory = directory
            self.status = "Starting"
            self.stopping = False
            try:
                with (directory / "console.log").open("wb") as log:
                    process = subprocess.Popen(
                        command, cwd=work or directory, env=env, stdin=subprocess.DEVNULL,
                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    )
            except OSError as exc:
                self.status = "Launch failed"
                record.update(error=str(exc))
                manifest.write_text(json.dumps(record, indent=2), encoding="utf-8")
                raise
            self.process, self.status = process, "Running"
            Thread(target=self._finish, args=(process, directory, record), daemon=True).start()
            return directory

    def _finish(self, process, directory, record):
        try:
            version = subprocess.run(
                [record["command"][0], "--version"], stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=3, check=False,
            )
            record["interpreter_version"] = version.stdout.decode(errors="replace").strip()
        except (OSError, subprocess.TimeoutExpired):
            record["interpreter_version"] = None
        code = process.wait()
        with self.lock:
            record.update(exit_code=code, stopped=self.stopping, finished_at=datetime.now(timezone.utc).isoformat())
            self.status = f"{'Stopped' if self.stopping else 'Finished'} · exit code {code}"
            try:
                (directory / "run.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            except OSError as exc:
                self.status += f" · Could not save run metadata: {exc}"
            finally:
                self.process = None

    def stop(self):
        with self.lock:
            process = self.process
            if process is None or process.poll() is not None or self.stopping:
                return
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            self.stopping = True
            self.status = "Stopping"
            Thread(target=self._stop_if_needed, args=(process,), daemon=True).start()

    def _stop_if_needed(self, process):
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            with self.lock:
                if self.process is process and process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

    def snapshot(self):
        with self.lock:
            status, directory, active = self.status, self.directory, self.process is not None
        log = ""
        if directory:
            try:
                with (directory / "console.log").open("rb") as stream:
                    size = stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, size - 64_000))
                    log = stream.read(64_000).decode(errors="replace")
            except OSError:
                pass
        return status, directory, active, log


PREVIEWS = {".png", ".jpg", ".jpeg", ".tsv", ".csv"}


def preview_result(directory, name):
    from dash import html

    path = directory / name
    if Path(name).name != name or path.is_symlink() or path.suffix.lower() not in PREVIEWS or not path.is_file():
        raise ValueError("Choose a figure or table written to the current run folder.")
    if path.stat().st_size > 10_000_000:
        return html.P("This file is available in the run folder.")
    if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        mime = "png" if path.suffix.lower() == ".png" else "jpeg"
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        return html.Img(src=f"data:image/{mime};base64,{encoded}", alt=name, className="analysis-image")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(islice(csv.reader(stream, delimiter="\t" if path.suffix.lower() == ".tsv" else ","), 21))
    if not rows:
        return html.P("This table is empty.")
    return html.Table([
        html.Thead(html.Tr([html.Th(cell) for cell in rows[0][:16]])),
        html.Tbody([html.Tr([html.Td(cell[:180]) for cell in row[:16]]) for row in rows[1:]]),
    ])


def analysis_layout():
    from dash import dcc, html

    return [
        html.Aside([
            html.H2("Analysis settings"),
            html.Label("Language", htmlFor="analysis-language"),
            dcc.Dropdown({"python": "Python", "r": "R"}, "python", id="analysis-language", clearable=False),
            html.Label("Interpreter", htmlFor="analysis-interpreter"),
            dcc.Input(id="analysis-interpreter", placeholder="Use the default interpreter"),
            html.Label("Working directory (optional)", htmlFor="analysis-work"),
            dcc.Input(id="analysis-work", placeholder="Use the current run folder"),
            html.Label("Folder for analysis runs", htmlFor="analysis-output"),
            dcc.Input(id="analysis-output", placeholder="/path/to/analysis"),
            html.Button("Run script", id="analysis-run", className="primary"),
            html.Button("Stop", id="analysis-stop", disabled=True),
            html.Div(id="analysis-message", className="note", role="status"),
            dcc.Store(id="analysis-source"),
            dcc.Store(id="analysis-opened"),
            dcc.Store(id="analysis-directory"),
            dcc.Interval(id="analysis-poll", interval=1000),
        ]),
        html.Section([
            html.Div(className="analysis-columns", children=[
                html.Div([
                    html.H2("Script"),
                    html.Label("Script file", htmlFor="analysis-path"),
                    dcc.Input(id="analysis-path", placeholder="/path/to/script.py or /path/to/script.R"),
                    html.Button("Open script", id="analysis-open"),
                    html.Button("Save opened script", id="analysis-update"),
                    html.Button("Save new copy", id="analysis-save"),
                    html.Div(id="analysis-context", className="note"),
                    dcc.Textarea(id="analysis-editor", value=STARTER, className="yaml-source", spellCheck=False),
                    html.Details([
                        html.Summary("Syntax-highlighted view"),
                        html.Button("Refresh highlighting", id="analysis-highlight"),
                        html.Pre(id="analysis-highlighted"),
                    ]),
                ]),
                html.Div([
                    html.H2("Results"),
                    html.Label("Figure or table", htmlFor="analysis-result"),
                    dcc.Dropdown(id="analysis-result", placeholder="Choose an output from the latest run"),
                    html.Div(id="analysis-preview", className="analysis-preview"),
                    html.P(["Write figures and tables to ", html.Code("QNEURO_ANALYSIS_OUTPUT"),
                            " to preview them here."], className="note"),
                ]),
            ]),
            html.H3("Console"),
            html.Strong(id="analysis-status", role="status"),
            html.Div(id="analysis-location", className="note"),
            html.Pre(id="analysis-console"),
        ]),
    ]


def register_analysis(app):
    from dash import Input, Output, State, ctx, html, no_update
    from pygments import lex
    from pygments.lexers import PythonLexer, SLexer
    from pygments.styles import get_style_by_name

    runner = AnalysisRun()

    @app.callback(
        Output("analysis-editor", "value"), Output("analysis-language", "value"), Output("analysis-path", "value"),
        Output("analysis-output", "value"), Output("analysis-message", "children"),
        Output("analysis-source", "data"), Output("analysis-context", "children"), Output("analysis-opened", "data"),
        Input("analysis-open", "n_clicks"), Input("analysis-save", "n_clicks"), Input("analysis-update", "n_clicks"),
        Input("analysis-run", "n_clicks"), Input("analysis-stop", "n_clicks"), Input("tract-analysis", "data"),
        Input("study-analysis", "data"), Input("group-analysis", "data"),
        State("analysis-editor", "value"), State("analysis-language", "value"), State("analysis-path", "value"),
        State("analysis-output", "value"), State("analysis-work", "value"), State("analysis-interpreter", "value"),
        State("analysis-source", "data"), State("output", "value"), State("analysis-opened", "data"),
        prevent_initial_call=True,
    )
    def edit(_open, _save, _update, _run, _stop, handoff, study, group, script, language, path, output, work, interpreter,
             source, derivatives, opened):
        unchanged = (no_update,) * 4

        def message(text, document=no_update):
            return (*unchanged, text, no_update, no_update, document)

        try:
            action = ctx.triggered_id
            if action == "tract-analysis" and handoff:
                if derivatives and not output:
                    root = Path(derivatives).expanduser().absolute()
                    output = str(root / "analysis" if root.parent == root else root.with_name(f"{root.name}-analysis"))
                label = f"{handoff['tract']} · {handoff['metric']} · {handoff['path']}"
                draft = tract_script(handoff["path"], handoff["tract"], handoff["metric"], handoff["statistic"])
                return draft, "r", "", output, "Review the generated script, then run it.", handoff, label, None
            if action in {"study-analysis", "group-analysis"}:
                selection = study if action == "study-analysis" else group
                if not selection:
                    return (no_update,) * 8
                manifest = Path(selection["path"])
                root = output or str(manifest.parent / "analyses")
                return (selection["script"], selection.get("language", "r"), "", root, "Review the script, then run it.",
                        {key: value for key, value in selection.items() if key != "script"}, manifest.name, None)
            if action == "analysis-open":
                path = script_path(path).resolve()
                if not path.is_file() or path.stat().st_size > 1_000_000:
                    raise ValueError("Choose a readable script file under 1 MB.")
                content = path.read_bytes()
                document = {"path": str(path), "sha256": hashlib.sha256(content).hexdigest()}
                lang = "r" if path.suffix.lower() == ".r" else "python"
                return content.decode("utf-8"), lang, str(path), no_update, f"Opened {path.name}.", None, "", document
            if action == "analysis-save":
                destination = script_path(path, language)
                save_script(destination, script or "")
                return message(f"Saved {destination}.")
            if action == "analysis-update":
                if not opened:
                    raise ValueError("Open an existing file before saving changes, or save a new copy.")
                destination = script_path(path, language)
                return message(f"Saved {destination}.", save_script(destination, script or "", opened))
            if action == "analysis-run":
                context = {**(source or {}), "script_file": opened["path"]} if opened else source
                runner.start(language, script, interpreter, work, output, context)
                return message("Script started.")
            if action == "analysis-stop":
                runner.stop()
                return message("")
        except FileExistsError:
            return message("Choose a new filename to save a copy.")
        except (OSError, ValueError, KeyError) as exc:
            return message(str(exc))
        return (no_update,) * 8

    @app.callback(
        Output("analysis-status", "children"), Output("analysis-location", "children"), Output("analysis-console", "children"),
        Output("analysis-directory", "data"), Output("analysis-result", "options"),
        Output("analysis-run", "disabled"), Output("analysis-stop", "disabled"),
        Input("analysis-poll", "n_intervals"), Input("analysis-message", "children"),
        State("analysis-directory", "data"), State("analysis-result", "options"),
    )
    def monitor(_tick, _message, previous_directory, previous_options):
        status, directory, active, log = runner.snapshot()
        location = str(directory) if directory else None
        options = []
        if directory and directory.is_dir() and not active:
            paths = (path for path in directory.iterdir()
                     if path.suffix.lower() in PREVIEWS and not path.is_symlink() and path.is_file())
            options = [{"label": path.name, "value": path.name} for path in sorted(islice(paths, 200))]
        return (status, location or "", log, no_update if previous_directory == location else location,
                no_update if previous_options == options else options, active, not active)

    @app.callback(Output("analysis-preview", "children"), Input("analysis-result", "value"),
                  Input("analysis-result", "options"), Input("analysis-directory", "data"))
    def preview(name, options, location):
        if not location or not options:
            return ""
        _, directory, active, _ = runner.snapshot()
        if not directory or active or str(directory) != location:
            return ""
        selected = name if any(option["value"] == name for option in options) else next(
            (option["value"] for option in options if Path(option["value"]).suffix.lower() in {".png", ".jpg", ".jpeg"}),
            options[0]["value"],
        )
        try:
            return preview_result(directory, selected)
        except (OSError, ValueError, csv.Error) as exc:
            return html.P(str(exc))

    @app.callback(Output("analysis-highlighted", "children"), Input("analysis-highlight", "n_clicks"),
                  State("analysis-editor", "value"), State("analysis-language", "value"), prevent_initial_call=True)
    def highlight(_, script, language):
        style = get_style_by_name("monokai")
        lexer = SLexer() if language == "r" else PythonLexer()
        return [html.Span(value, style={"color": f"#{color}"} if color else {}) for token, value in lex((script or "")[:16000], lexer)
                for color in [style.style_for_token(token)["color"]]]
