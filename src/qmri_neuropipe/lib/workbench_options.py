"""Pipeline option reference for the YAML Builder, generated from docs/options_reference.md.

The option reference in the documentation is the single source of truth. This
module turns its tables into full YAML paths so the YAML Builder can

- list every documented setting of a processing step, with type, default and
  description,
- insert those settings into the step editor as a commented template, and
- point out keys in a YAML file that the reference does not list (often a typo
  or a setting the pipeline does not read).

The parsed reference ships as ``assets/options_reference.json``. Regenerate it
after editing the documentation::

    python -m qmri_neuropipe.lib.workbench_options docs/options_reference.md

``tests/test_workbench_options.py`` fails when the two are out of step.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REFERENCE_FILE = Path(__file__).with_name("assets") / "options_reference.json"
WORKFLOW_STEPS = ("dmri.preprocessing", "anat.preprocessing", "relaxometry.preprocessing")
DMIPY_BLOCKS = ("dmri.modeling.noddi", "dmri.modeling.sandi", "dmri.modeling.microglia")
DESPOT_BLOCKS = tuple(f"relaxometry.modeling.{name}" for name in ("despot1", "despot2", "despot2fm", "mcdespot"))
ANALYSIS_BLOCKS = ("dmri.analysis", "relaxometry.analysis", "anat.segmentation")
ROOTS = ("anat", "dmri", "relaxometry", "qc", "fmriprep", "import", "gratio")

# Section heading -> path prefixes for keys written relative to that section.
# "" means keys are already full paths. Several prefixes repeat a shared table.
SECTION_PREFIXES = {
    "Global execution options": ("",),
    "Resampling and reorientation": WORKFLOW_STEPS,
    "Denoising": WORKFLOW_STEPS,
    "Gibbs unringing, bias correction, and sharpening": WORKFLOW_STEPS,
    "Brain masking": WORKFLOW_STEPS,
    "Coregistration": ("dmri.preprocessing", "anat.preprocessing"),
    "Input selection": ("",),
    "Input selection/2": ("",),
    "Anatomical normalization": ("anat.preprocessing.normalization",),
    "Diffusion preprocessing": ("dmri.preprocessing",),
    "Model-based motion correction": ("dmri.preprocessing.motion_correction",),
    "Synb0, T2w registration and DRBUDDI": ("dmri.preprocessing",),
    "TORTOISE v4": ("dmri.preprocessing",),
    "Eddy options": ("dmri.preprocessing.eddy.options",),
    "Gradient nonlinearity (GNL)": ("dmri.preprocessing",),
    "Tensor, kurtosis, MAP-MRI, and CSD": ("dmri.modeling",),
    "NODDI, SANDI, Microglia, and NEXI": ("dmri.modeling",),
    "NODDI, SANDI, Microglia, and NEXI/2": DMIPY_BLOCKS,  # second table: shared dmipy keys
    "Registry-driven dmipy models": ("dmri.modeling.dmipy.models.*",),
    "Tractography and tract analysis": ("dmri.modeling.tractography",),
    "TractSeg and pyAFQ": ("dmri.modeling.tractography.tractseg.options",),
    "TractSeg and pyAFQ/2": ("dmri.modeling.tractography.pyafq.options",),
    "Tract-specific analysis": ("dmri.modeling.tractography",),
    "Standard-space normalization": ("dmri.normalization", "relaxometry.normalization"),
    "Preprocessing": ("relaxometry",),
    "DESPOT-family fitting": ("relaxometry.modeling",),
    "Atlas/ROI analysis": ANALYSIS_BLOCKS,
    "Atlas/ROI analysis/2": tuple(f"{block}.atlases.*" for block in ANALYSIS_BLOCKS),
    "Aggregate g-ratio analysis": ("gratio",),
    "fMRI and import wrappers": ("",),
}
# Containers whose contents go to a backend unchanged: any key below is accepted.
PASSTHROUGH = {
    "options", "parameters", "solver_kwargs", "solver_options", "factory_kwargs", "registration_options",
    "registration_kwargs", "segmentation_params", "cleaning_params", "entities", "json_fields",
    "gradient_overrides", "metadata_overrides", "morphology",
}
# Keys every step or model block accepts (see "Reading the tables" and the model notes).
GENERIC_KEYS = {"enabled", "method", "nthreads", "options", "parameters", "rerun_from_step", "force_from_step",
                "start_at_step", "resume_from_step"}
# Blocks that accept another block's keys.
SAME_KEYS = {
    "dmri.preprocessing.tortoise_v4.synb0": "dmri.preprocessing.distcorr.synb0",
    "dmri.preprocessing.distcorr.skull_strip": "dmri.preprocessing.coregistration.skull_strip",
    "dmri.preprocessing.distcorr.synb0.skull_strip": "dmri.preprocessing.coregistration.skull_strip",
    "dmri.preprocessing.distcorr.registration.skull_strip": "dmri.preprocessing.coregistration.skull_strip",
    "dmri.preprocessing.tortoise_v4.synthetic_reverse_pe": "dmri.preprocessing.tortoise_v4.synthetic_reverse_pe",
    "dmri.preprocessing.motion_correction.reference_selection": "dmri.preprocessing.eddy.reference_selection",
    "dmri.preprocessing.tortoise_v4.reference_selection": "dmri.preprocessing.eddy.reference_selection",
    "dmri.modeling.tensor": "dmri.modeling.dti",
    "dmri.modeling.fwdti": "dmri.modeling.fwe_dti",
}
# In "`a` / `b`" key cells these second names are alternative spellings of the first
# (most "/" pairs are two different settings, such as minlength / maxlength).
SECOND_NAME_ALIASES = {"tensor", "fwdti", "5tt", "map_file", "td_path", "lowb_noisemap_file", "bundle_names", "file"}
# Unknown-key checks cover these parts of a file, where the reference is complete.
CHECKED_ROOTS = ("dmri.preprocessing", "dmri.modeling", "anat.input", "anat.preprocessing")


@dataclass(frozen=True)
class Option:
    path: str
    type: str
    default: str
    description: str
    section: str
    alias_of: str = ""  # set for an alternative spelling of another key


def _clean(cell):
    return cell.strip().replace("\\|", "|")


def _names(cell):
    """Key names in a table cell: `a` / `b`, `a`, `b`, `...x.y`."""
    names = re.findall(r"`([^`]+)`", cell)
    return [name for name in names if re.fullmatch(r"[A-Za-z0-9_.*\-]+|\.\.\.[A-Za-z0-9_.\-]+", name)]


def _expand(names, previous):
    """Resolve sibling shorthand: `x.a` / `b` -> x.a, x.b; `...x.y` -> the parent of x in the last full key."""
    expanded, parent = [], None
    for name in names:
        if name.startswith("..."):
            tail = name[3:]
            head = tail.split(".")[0]
            parts = (previous or "").split(".")
            base = parts[:parts.index(head)] if head in parts else parts[:-1]
            name = ".".join([*base, tail]) if base else tail
        elif parent is not None and "." not in name:
            name = f"{parent}.{name}"
        expanded.append(name)
        parent = name.rsplit(".", 1)[0] if "." in name else parent
    return expanded


def parse_reference(markdown):
    """Parse the option tables into full YAML paths."""
    options, section, tables_in_section, previous = [], "", 0, None
    in_table = False
    for line in markdown.splitlines():
        heading = re.match(r"#{2,3} (.+)", line)
        if heading:
            section, tables_in_section, in_table = heading.group(1).strip(), 0, False
            continue
        if not line.startswith("|"):
            in_table = False
            continue
        cells = [_clean(cell) for cell in line.strip().strip("|").split("|")]
        if not in_table:
            in_table, tables_in_section = True, tables_in_section + 1
            continue  # header row
        if set("".join(cells)) <= set("-: "):
            continue  # separator row
        key = section if tables_in_section == 1 else f"{section}/{tables_in_section}"
        prefixes = SECTION_PREFIXES.get(key)
        if prefixes is None or len(cells) < 3:
            continue
        # `block.*` rows only point to a shared table elsewhere.
        names = [name for name in _expand(_names(cells[0]), previous) if not name.endswith(".*")]
        if not names:
            continue
        canonical = {name: "" for name in names}
        for name in names[1:]:
            if name.rsplit(".", 1)[-1] in SECOND_NAME_ALIASES:
                canonical[name] = names[0]
        # "Alias: `x`" / "Aliases: `a`, `b`" in the description name accepted spellings.
        aliases = re.search(r"Alias(?:es)?: ((?:`[^`]+`(?:,? (?:or |and )?)?)+)", cells[-1])
        if aliases:
            parent = names[0].rsplit(".", 1)[0] if "." in names[0] else ""
            for alias in re.findall(r"`([A-Za-z0-9_]+)`", aliases.group(1)):
                full_alias = f"{parent}.{alias}" if parent else alias
                names.append(full_alias)
                canonical[full_alias] = names[0]
        previous = names[-1]
        kind, default = (cells[1], cells[2]) if len(cells) >= 4 else ("", cells[1])
        description = cells[-1]
        for name in names:
            for prefix in prefixes:
                full = name if (not prefix or name.split(".")[0] in ROOTS) else f"{prefix}.{name}"
                alias_of = canonical[name]
                if alias_of:
                    alias_of = alias_of if (not prefix or alias_of.split(".")[0] in ROOTS) else f"{prefix}.{alias_of}"
                if key == "DESPOT-family fitting" and "." not in name:
                    for block in DESPOT_BLOCKS:
                        options.append(Option(f"{block}.{name}", kind, default, description, section,
                                              f"{block}.{canonical[name]}" if canonical[name] else ""))
                    continue
                options.append(Option(full, kind, default, description, section, alias_of))
    unique = {}
    for option in options:
        unique.setdefault(option.path, option)
    return list(unique.values())


def write_reference(markdown_path, destination=REFERENCE_FILE):
    options = parse_reference(Path(markdown_path).read_text(encoding="utf-8"))
    payload = [option.__dict__ for option in options]
    Path(destination).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(payload)


@cache
def reference():
    return tuple(Option(**item) for item in json.loads(REFERENCE_FILE.read_text(encoding="utf-8")))


def _matches(pattern, path):
    pattern_parts, path_parts = pattern.split("."), path.split(".")
    return len(pattern_parts) == len(path_parts) and all(a in ("*", b) for a, b in zip(pattern_parts, path_parts, strict=True))


def step_options(step):
    """Documented settings of one block, as (relative key, Option), shortest keys first."""
    source = SAME_KEYS.get(step, step)
    rows = [(option.path[len(source) + 1:], option) for option in reference() if option.path.startswith(source + ".")]
    return sorted(rows, key=lambda row: (row[0].count("."), row[0]))


def plain(value):
    """Reference text without Markdown: links become their text; code and emphasis marks go."""
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    return value.replace("`", "").replace("*", "")


def _label(segment):
    return "<name>" if segment == "*" else segment


def step_template(step):
    """The step's documented settings as commented YAML, nested so lines can simply be uncommented."""
    rows = step_options(step)
    lines = [f"# All documented settings for {step}. Uncomment the lines you need,",
             "# replace descriptive defaults (such as 'global setting') with a value,",
             "# then choose Apply step settings."]
    written = set()
    for key, option in sorted(rows, key=lambda row: row[0]):
        parts = key.split(".")
        for depth in range(len(parts) - 1):
            parent = ".".join(parts[:depth + 1])
            if parent not in written:
                written.add(parent)
                lines.append(f"# {'  ' * depth}{_label(parts[depth])}:")
        if key in written:
            continue
        written.add(key)
        note = plain(f"{option.type}: {option.description}" if option.type else option.description)
        indent = "  " * (len(parts) - 1)
        if any(other.startswith(key + ".") for other, _ in rows):
            lines.append(f"# {indent}{_label(parts[-1])}:   # {note}")  # a block; its settings follow
            continue
        default = plain(option.default) or "null"
        default = "true" if default == "flag" else default  # Eddy-style switches
        lines.append(f"# {indent}{_label(parts[-1])}: {default}   # {note}")
    return "\n".join(lines) + "\n"


def _known(path):
    if path.split(".")[-1] in GENERIC_KEYS and any(path.startswith(root + ".") for root in CHECKED_ROOTS):
        return True
    for alias, target in SAME_KEYS.items():
        if path.startswith(alias + "."):
            path = target + path[len(alias):]
    return any(_matches(option.path, path) or option.path.startswith(path + ".") for option in reference())


def unknown_keys(data):
    """Paths in a parsed YAML mapping that the option reference does not list."""
    found = []

    def walk(node, path):
        for key, value in node.items():
            full = f"{path}.{key}" if path else str(key)
            if key in PASSTHROUGH:
                continue
            checked = any(full == root or full.startswith(root + ".") for root in CHECKED_ROOTS)
            if checked and full not in CHECKED_ROOTS and not _known(full):
                found.append(full)
                continue
            if isinstance(value, dict):
                walk(value, full)

    if isinstance(data, dict):
        walk(data, "")
    return found


if __name__ == "__main__":  # pragma: no cover - maintenance command
    count = write_reference(sys.argv[1] if len(sys.argv) > 1 else "docs/options_reference.md")
    print(f"Wrote {count} options to {REFERENCE_FILE}")
