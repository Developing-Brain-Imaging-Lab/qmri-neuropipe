from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from qmri_neuropipe.core.layout import report_data_path, report_path_for_subject_dir

try:
    from jinja2 import Environment, FileSystemLoader
except ImportError:
    Environment = None

# WeasyPrint check
try:
    # On macOS, WeasyPrint might need help finding Pango if installed via Homebrew
    import os
    import sys
    if sys.platform == "darwin":
        # Add common Homebrew paths to DYLD_FALLBACK_LIBRARY_PATH if not already there
        brew_lib = "/opt/homebrew/lib"
        if os.path.exists(brew_lib):
            fallback = os.environ.get("DYLD_FALLBACK_LIBRARY_PATH", "")
            if brew_lib not in fallback:
                os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = f"{fallback}:{brew_lib}".strip(":")

    with open(os.devnull, 'w') as f, contextlib.redirect_stderr(f), contextlib.redirect_stdout(f):
        import weasyprint
except Exception as e:
    # Log the reason why valid import failed (e.g. missing libraries)
    logging.getLogger("ReportGenerator").warning(f"WeasyPrint import failed/unavailable (PDF generation will be disabled): {e}")
    weasyprint = None

class ReportGenerator:
    """
    Generates HTML and PDF reports using Jinja2 templates.
    Supports structured hierarchical data and persistence across runs.
    """

    def __init__(
        self,
        output_dir: Path,
        title: str = "QMRI-Neuropipe Report",
        *,
        report_path: Path | None = None,
        qc_dirs: Sequence[Path] = (),
        qc: bool = True,
        qc_root: Path | None = None,
    ):
        """
        Args:
            output_dir: Subject/session derivative folder; holds ``report_data.json``.
            title: Report title.
            report_path: Where the HTML goes. Defaults to the BIDS-Apps location
                ``<derivatives>/sub-01_ses-01.html`` when ``output_dir`` is a
                subject or session folder, else ``output_dir/report.html``.
            qc_dirs: More folders (for example the models folder) to search
                for motion tables and maps for the QC section.
            qc: Add the visual QC section (masks, registration, motion, maps).
            qc_root: Subject/session folder holding ``anat/`` and ``dwi/``;
                defaults to ``output_dir``.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        subject_report = Path(report_path) if report_path else report_path_for_subject_dir(self.output_dir)
        self.report_path = subject_report or self.output_dir / "report.html"
        # Subject reports keep their data beside them in reports/; anything
        # else keeps the older report_data.json in output_dir.
        self.legacy_data_file = self.output_dir / "report_data.json"
        self.data_file = report_data_path(subject_report) if subject_report else self.legacy_data_file
        self.qc_dirs = [Path(d) for d in qc_dirs if d]
        self.qc = qc
        self.qc_root = Path(qc_root) if qc_root else self.output_dir
        self.title = title
        self.logger = logging.getLogger("ReportGenerator")

        # Default Structured Data Storage
        self.data = {
            "header": {
                "title": title,
                "generated_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                "subject": "N/A",
                "session": "",
                "bids_dir": "N/A",
                "work_dir": "N/A"
            },
            "participant": {
                 "summary": "N/A",
                 "details": {}
            },
            "anat": {
                "inputs": [],
                "steps": [],
                "summary_table": None,
                "outputs": []
            },
            "dmri": {
                "inputs": {"summary": "", "figures": []},
                "steps": [],
                "summary_table": None,
                "outputs": []
            },
            "commands": []
        }

        # Load existing data if available
        self._load_data()

        # Always update generation time and title for new run
        self.data["header"]["generated_at"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.data["header"]["title"] = title

        # Template Setup
        if Environment:
            template_dir = Path(__file__).parent
            self.env = Environment(loader=FileSystemLoader(str(template_dir)))
            try:
                self.template = self.env.get_template("report_template.html")
            except Exception as e:
                self.logger.error(f"Failed to load report_template.html: {e}")
                self.template = None
        else:
            self.logger.error("Jinja2 not installed. Reporting will use fallback (not implemented) or fail.")
            self.template = None

    def _load_data(self):
        """Load data from JSON file if it exists (older runs: ``output_dir/report_data.json``)."""
        source = self.data_file if self.data_file.exists() else self.legacy_data_file
        if source.exists():
            try:
                with open(source) as f:
                    loaded_data = json.load(f)
                    # Deep merge or just update top-level keys?
                    # For a robust merge, we update keys that exist.
                    for key in loaded_data:
                        if key in self.data:
                            if isinstance(self.data[key], dict) and isinstance(loaded_data[key], dict):
                                self.data[key].update(loaded_data[key])
                            else:
                                self.data[key] = loaded_data[key]
                self.logger.info(f"Loaded existing report data from {source}")
            except Exception as e:
                self.logger.warning(f"Failed to load existing report data: {e}")

    def _save_data(self):
        """Save data to JSON file."""
        try:
            # We don't want to save the base64 images in the JSON?
            # If we don't, then re-runs won't have the images from previous runs.
            # But the JSON will become massive.
            # However, the user wants the information retained.
            # For now, let's save everything.
            # Note: Figures contain 'src' which is the base64 string.
            self.data_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.data_file, 'w') as f:
                json.dump(self.data, f, indent=4)
        except Exception as e:
            self.logger.warning(f"Failed to save report data: {e}")

    def set_header_info(self, subject: str, session: str | None = None, bids_dir: str = "", work_dir: str = ""):
        """Update header information."""
        self.data["header"]["subject"] = subject
        self.data["header"]["session"] = session or ""
        self.data["header"]["bids_dir"] = bids_dir
        self.data["header"]["work_dir"] = work_dir
        self._save_data()

    def set_participant_summary(self, summary: str, details: dict[str, Any] | None = None):
        """Set participant summary information."""
        self.data["participant"]["summary"] = summary
        if details:
            self.data["participant"]["details"].update(details)
        self._save_data()

    # --- Anatomical Reporting Methods ---

    def add_anat_input(self, modality: str, path: Path, figure_path: Path | None = None, caption: str = ""):
        """Add anatomical input image info."""
        # Avoid duplicates based on modality
        self.data["anat"]["inputs"] = [item for item in self.data["anat"]["inputs"] if item.get("modality") != modality]

        item = {
            "modality": modality,
            "path": str(path)
        }
        if figure_path and figure_path.exists():
            item["figure"] = self._create_figure_obj(figure_path, f"{modality} Input", caption)
        self.data["anat"]["inputs"].append(item)
        self._save_data()

    def add_anat_step(self, step_name: str, details: dict[str, Any], figures: list[dict[str, str]] = None, commands: list[dict[str, Any]] = None):
        """
        Add an anatomical processing step.
        figures: List of dicts with keys 'path', 'title', 'caption'
        """
        # Overwrite if step with same name and modality exists, else append
        existing = None
        modality = details.get("Modality")
        for s in self.data["anat"]["steps"]:
            if s["name"] == step_name:
                if modality and s.get("details", {}).get("Modality") == modality or not modality and not s.get("details", {}).get("Modality"):
                     existing = s
                     break

        step = {
            "name": step_name,
            "details": details,
            "figures": [],
            "commands": commands or []
        }
        if figures:
            for fig in figures:
                path = Path(fig["path"])
                if path.exists():
                    step["figures"].append(self._create_figure_obj(path, fig.get("title", ""), fig.get("caption", "")))

        if existing:
            existing.update(step)
        else:
            self.data["anat"]["steps"].append(step)

        self._save_data()

    def add_anat_summary(self, title: str, data: list[dict[str, str]]):
        """Add anatomical summary table."""
        if not data: return
        self.data["anat"]["summary_table"] = {
            "title": title,
            "columns": list(data[0].keys()),
            "rows": data
        }
        self._save_data()

    # --- dMRI Reporting Methods ---

    def set_dmri_input_summary(self, summary_text: str):
        self.data["dmri"]["inputs"]["summary"] = summary_text
        self._save_data()

    def add_dmri_input_figure(self, path: Path, caption: str):
        if path.exists():
             # Avoid duplicate figures based on caption or path?
             # Let's just append for now but maybe clear if it's the main input?
             self.data["dmri"]["inputs"]["figures"].append(self._create_figure_obj(path, "dMRI Input", caption))
        self._save_data()

    def add_dmri_step(self, step_name: str, details: dict[str, Any], figures: list[dict[str, str]] = None, tables: list[dict[str, Any]] = None, commands: list[dict[str, Any]] = None):
        """
        Add a dMRI processing step.
        tables: List of dicts {title: str, data: List[Dict]}
        """
        # Overwrite if step with same name exists?
        # For dMRI, sometimes we have multiple instances of same step (per image).
        # Actually PreprocessingWorkflow._report_step uses the step name.
        # But for per-image steps, the name is same.
        # If we overwrite, we only see the LAST image.
        # So we should only overwrite if it's a GLOBAL step.
        # Or better: check if step+details matches? Too complex.

        # Let's check if the user wants "all steps run".
        # If per-image, maybe we want to append.

        step = {
            "name": step_name,
            "details": details,
            "figures": [],
            "tables": [],
            "commands": commands or []
        }
        if figures:
            for fig in figures:
                path = Path(fig["path"])
                if path.exists():
                    step["figures"].append(self._create_figure_obj(path, fig.get("title", ""), fig.get("caption", "")))

        if tables:
            for tbl in tables:
                if tbl.get("data"):
                     step["tables"].append({
                         "title": tbl.get("title", ""),
                         "columns": list(tbl["data"][0].keys()),
                         "rows": tbl["data"]
                     })

        # Check if we should overwrite or append.
        # For now, if details has 'File' or 'Stem', it's per-image.
        # If it's a global step (like Topup), we overwrite.

        is_global = step_name in ["TopupStep", "ApplyTopupStep", "Synb0EstimationStep", "SyntheticReversePEStep", "MergeStep", "OptimalB0FirstStep", "DMRIReorientStep", "EddyQuadStep", "EddyCorrectionStep", "NativeDrbuddiStep"]

        if is_global:
            existing = None
            for s in self.data["dmri"]["steps"]:
                if s["name"] == step_name:
                    existing = s
                    break
            if existing:
                existing.update(step)
            else:
                self.data["dmri"]["steps"].append(step)
        else:
            # For per-image steps, we might want to avoid exact duplicates (same step, same file)
            file_ref = details.get("File") or details.get("Stem") or details.get("Image")
            if file_ref:
                existing = None
                for s in self.data["dmri"]["steps"]:
                    if s["name"] == step_name:
                        s_ref = s.get("details", {}).get("File") or s.get("details", {}).get("Stem") or s.get("details", {}).get("Image")
                        if s_ref == file_ref:
                            existing = s
                            break
                if existing:
                    existing.update(step)
                else:
                    self.data["dmri"]["steps"].append(step)
            else:
                self.data["dmri"]["steps"].append(step)

        self._save_data()

    def add_dmri_summary(self, title: str, data: list[dict[str, str]]):
        if not data: return
        self.data["dmri"]["summary_table"] = {
            "title": title,
            "columns": list(data[0].keys()),
            "rows": data
        }
        self._save_data()

    def set_dmri_outputs(self, outputs: list[dict[str, str]]):
        """Set final dMRI output files list."""
        self.data["dmri"]["outputs"] = outputs
        self._save_data()

    def set_anat_outputs(self, outputs: list[dict[str, str]]):
        """Set final anatomical output files list."""
        self.data["anat"]["outputs"] = outputs
        self._save_data()

    # --- Generic/Helpers ---

    def _create_figure_obj(self, path: Path, title: str, caption: str) -> dict[str, str]:
        """Read image and create base64 src object."""
        try:
            with open(path, "rb") as img_f:
                encoded = base64.b64encode(img_f.read()).decode('utf-8')
                mime = "image/png"
                if path.suffix.lower() in ['.jpg', '.jpeg']: mime = "image/jpeg"
                elif path.suffix.lower() == '.svg': mime = "image/svg+xml"
                src = f"data:{mime};base64,{encoded}"
                return {"src": src, "title": title, "caption": caption}
        except Exception as e:
            self.logger.warning(f"Failed to embed image {path}: {e}")
            return {"src": "", "title": "Error", "caption": "Image load failed"}

    def _qc_sections(self) -> list[dict[str, Any]]:
        """Visual QC sections; built at render time and not stored in report_data.json."""
        if not self.qc:
            return []
        try:
            from .qc import collect_qc_sections

            return collect_qc_sections([self.qc_root, *self.qc_dirs])
        except Exception as e:  # QC must never stop a report
            self.logger.warning(f"QC section skipped: {e}")
            return []

    def _render(self) -> str:
        self._refresh_command_history()
        return self.template.render(**self.data, qc=self._qc_sections())

    def generate(self, filename: str | None = None):
        """Generate the HTML report at ``report_path`` (or ``output_dir/filename``)."""
        if not self.template:
            self.logger.error("Template not loaded. Cannot generate report.")
            return None

        out_file = self.output_dir / filename if filename else self.report_path
        try:
            html_content = self._render()
            out_file.parent.mkdir(parents=True, exist_ok=True)
            out_file.write_text(html_content, encoding='utf-8')
            self.logger.info(f"Report generated: {out_file}")
            return out_file
        except Exception as e:
            self.logger.error(f"Failed to render report: {e}")
            return None

    def generate_pdf(self, filename: str | None = None):
        """Generate PDF report (requires weasyprint), beside the HTML report."""
        if not weasyprint:
            self.logger.debug("weasyprint not installed. Skipping PDF generation.")
            return None

        # Re-render to ensure latest data
        if not self.template: return None
        html_content = self._render()

        out_file = self.output_dir / filename if filename else self.report_path.with_suffix(".pdf")
        try:
            out_file.parent.mkdir(parents=True, exist_ok=True)
            weasyprint.HTML(string=html_content).write_pdf(out_file)
            self.logger.info(f"PDF Report generated: {out_file}")
            return out_file
        except Exception as e:
            self.logger.error(f"Failed to generate PDF: {e}")
            return None

    def _refresh_command_history(self):
        """Attach all commands captured during this process to report data."""
        try:
            from qmri_neuropipe.core.run import get_command_history
            self.data["commands"] = get_command_history()
            self._save_data()
        except Exception as e:
            self.logger.debug(f"Could not refresh command history for report: {e}")
