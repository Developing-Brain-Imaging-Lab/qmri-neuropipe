"""Desktop shell and native path selection for the local Workbench."""

import sys
from pathlib import Path
from threading import Thread

# Match existing Workbench fields so their processing callbacks remain shared by
# the desktop window and browser.
_PICKERS = {
    "bids": "folder", "output": "folder", "work": "folder", "models": "folder",
    "config": "yaml", "image": "file",
    "viewer-native-open": "images", "viewer-native-overlays": "images",
    "layer-lut": "lut",
    "yaml-source": "yaml", "yaml-destination": "save",
    "roi-location": "table", "roi-visit-table": "table",
    "qc-path": "table", "qc-source-image": "nifti", "tract-path": "table",
    "print-path": "mesh", "analysis-path": "script", "analysis-work": "folder",
    "analysis-output": "folder", "analysis-interpreter": "file",
    "study-bids": "folder", "study-root": "folder", "study-membership": "table",
    "study-ages": "table", "study-save-to": "save",
    "group-images": "table", "group-mask": "nifti", "group-cohort": "table",
    "group-visits": "table", "group-destination": "save", "group-result-folder": "folder",
    "tbss-derivatives": "folder", "tbss-template": "nifti", "tbss-search": "nifti",
    "tbss-config": "file", "tbss-destination": "save",
    "synthetic-t1": "nifti", "synthetic-t2": "nifti", "synthetic-m0": "nifti", "synthetic-adc": "nifti",
    "synthetic-save-path": "save",
}
_FILTERS = {
    # pywebview filters accept a single suffix per pattern. The viewer
    # validates the complete filename and image header after selection.
    "images": "Volume images (*.nii;*.gz;*.mgh;*.mgz;*.mif)", "nifti": "NIfTI images (*.nii;*.gz)",
    "yaml": "Pipeline configurations (*.yaml;*.yml;*.json)",
    "table": "Tables (*.tsv;*.csv)", "mesh": "Meshes (*.stl;*.obj)",
    "script": "Scripts (*.py;*.R;*.r;*.sh)",
    "lut": "Lookup tables (*.lut;*.txt;*.tsv)",
}


class FileDialogs:
    """Expose a native file dialog with Workbench's fixed picker types."""

    def __init__(self, webview):
        self._webview = webview
        self._window = None
        self._image_directory = ""

    def choose(self, field):
        kind = _PICKERS.get(field)
        if self._window is None or kind is None:
            return None
        # FileDialog is available in current pywebview. Retain its older
        # constants for existing Workbench environments.
        mode = {"folder": "FOLDER", "save": "SAVE"}.get(kind, "OPEN")
        fallback = {"FOLDER": "FOLDER_DIALOG", "SAVE": "SAVE_DIALOG", "OPEN": "OPEN_DIALOG"}
        dialogs = getattr(self._webview, "FileDialog", None)
        dialog = getattr(dialogs, mode) if dialogs else getattr(self._webview, fallback[mode])
        selected = self._window.create_file_dialog(
            dialog, allow_multiple=kind == "images",
            directory=self._image_directory if kind in {"images", "nifti"} else "",
            file_types=(_FILTERS[kind], "All files (*.*)") if kind in _FILTERS else (),
        )
        if not selected:
            return None
        paths = [selected] if isinstance(selected, str) else list(selected)
        if kind in {"images", "nifti"}:
            self._image_directory = str(Path(paths[0]).parent)
        return paths if kind == "images" else paths[0]


def add_native_pickers(app):
    from dash import Input, Output, dcc, html

    def decorate(component):
        if isinstance(component, (list, tuple)):
            return [decorate(child) for child in component]
        component_id = getattr(component, "id", None)
        if isinstance(component, (dcc.Input, dcc.Textarea)) and isinstance(component_id, str) and component_id in _PICKERS:
            key = component.id
            button = f"pick-{key}"
            app.clientside_callback(
                f"""async function(click) {{
                    if (!click || !window.pywebview?.api) return window.dash_clientside.no_update;
                    const selected = await window.pywebview.api.choose('{key}');
                    if (!selected) return window.dash_clientside.no_update;
                    return selected;
                }}""",
                Output(key, "value", allow_duplicate=True), Input(button, "n_clicks"),
                prevent_initial_call=True,
            )
            return html.Div([component, html.Button("Browse…", id=button)], className="file-picker")
        if hasattr(component, "children"):
            component.children = decorate(component.children)
        return component

    app.layout = decorate(app.layout)


def mac_dock_icon_setter(icon_path):
    """Show the qNeuro icon in the macOS Dock; returns a callable that re-applies it.

    A Workbench started from Python runs as the Python app, so macOS shows
    Python's Dock icon and swaps it back in when the app finishes launching,
    replacing an icon set earlier. The returned callable can be called from any
    thread (pywebview fires window events on a worker thread); it schedules the
    change on the main thread, where AppKit calls must run.
    """
    from AppKit import NSApplication, NSImage
    from PyObjCTools import AppHelper

    image = NSImage.alloc().initWithContentsOfFile_(str(icon_path))
    if image is None:
        return None

    def apply():
        NSApplication.sharedApplication().setApplicationIconImage_(image)

    apply()  # covers the moment before the window appears

    def apply_on_main_thread(*_):
        AppHelper.callAfter(apply)

    return apply_on_main_thread


def start_workbench(app, port, *, browser=False, title="qNeuro Workbench"):
    from werkzeug.serving import WSGIRequestHandler, make_server

    class RequestHandler(WSGIRequestHandler):
        def log_request(self, code="-", size="-"):
            if not str(code).startswith(("2", "3")):
                super().log_request(code, size)

    url = f"http://127.0.0.1:{port}"
    if browser:
        print(f"Open {url} in your browser.", flush=True)
        with make_server("127.0.0.1", port, app.server, threaded=True, request_handler=RequestHandler) as server:
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return

    import webview
    from webview.errors import WebViewException

    icon = str(Path(__file__).with_name("assets") / "qneuro_icon.png")
    set_dock_icon = None
    if sys.platform == "darwin":
        from AppKit import NSScreen

        if NSScreen.mainScreen() is None:
            raise RuntimeError("A macOS desktop session is required. Run from the Mac desktop or use --browser.")
        set_dock_icon = mac_dock_icon_setter(icon)

    dialogs = FileDialogs(webview)
    server = make_server("127.0.0.1", port, app.server, threaded=True, request_handler=RequestHandler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dialogs._window = webview.create_window(title, url, js_api=dialogs, width=1440, height=940,
                                                min_size=(820, 620), text_select=True)
        shown = getattr(getattr(dialogs._window, "events", None), "shown", None)
        if set_dock_icon is not None and shown is not None:
            # macOS resets the Dock icon to Python's when the app finishes launching,
            # so set ours again once the window is on screen.
            shown += set_dock_icon
        webview.start(icon=icon)
    except WebViewException as exc:
        raise RuntimeError(f"Could not open the desktop window. Use --browser or check the GUI backend. {exc}") from exc
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
