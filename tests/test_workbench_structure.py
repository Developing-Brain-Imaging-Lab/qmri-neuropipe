"""Golden record of the Workbench app's structure.

For several ``create_workbench`` variants this records the page layout, the
HTML shell, every server-side callback (its inputs, outputs, state, initial
call flag and the source of its body), every client-side callback, and the
Flask routes. Refactoring ``create_workbench`` must leave all of it unchanged.

Regenerate only when a change is intended:

    QMRI_REGEN_WORKBENCH_GOLDEN=1 pytest tests/test_workbench_structure.py
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import textwrap
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

pytest.importorskip("dash")
from plotly.utils import PlotlyJSONEncoder  # noqa: E402

from qmri_neuropipe.lib.workbench import create_workbench  # noqa: E402

GOLDEN = Path(__file__).parent / "data" / "workbench_structure_golden.json"
REGEN = os.environ.get("QMRI_REGEN_WORKBENCH_GOLDEN") == "1"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _body_source(func) -> str:
    func = getattr(func, "__wrapped__", func)
    try:
        source = textwrap.dedent(inspect.getsource(func))
    except (OSError, TypeError):
        return "<no source>"
    # Drop decorator lines: they move with the callback but are recorded
    # separately as inputs/outputs/state.
    lines = source.splitlines()
    start = next(i for i, line in enumerate(lines) if line.lstrip().startswith("def "))
    return "\n".join(lines[start:])


def _variants(root: Path):
    image = root / "img" / "base.nii.gz"
    overlay = root / "img" / "overlay.nii.gz"
    image.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4), np.float32), np.eye(4)), image)
    nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), overlay)
    mesh = root / "img" / "brain.stl"
    mesh.write_text("solid x\nendsolid x\n")
    return {
        "default": {},
        "desktop": {"desktop": True},
        "standalone_viewer": {"images": [image, overlay]},
        "open_images": {"open_images": [image]},
        "print_meshes": {"print_meshes": [mesh]},
    }


def _describe(app, root: str) -> dict:
    home = str(Path.home())

    def norm(text: str) -> str:
        # Folder fields start in the home folder, which differs per machine.
        return text.replace(root, "<ROOT>").replace(f'"{home}"', '"<HOME>"').replace(f'"{home}/', '"<HOME>/')

    layout = norm(json.dumps(app.layout.to_plotly_json(), cls=PlotlyJSONEncoder, sort_keys=True))
    callbacks = {}
    for key, spec in sorted(app.callback_map.items()):
        func = spec.get("callback")
        callbacks[key] = {
            "inputs": spec.get("inputs"),
            "state": spec.get("state"),
            "prevent_initial_call": spec.get("prevent_initial_call"),
            "function": getattr(getattr(func, "__wrapped__", func), "__name__", None),
            "body_sha256": _sha(_body_source(func)) if func else None,
        }
    clientside = sorted(
        json.dumps(entry, sort_keys=True, default=str)
        for entry in getattr(app, "_callback_list", [])
        if entry.get("clientside_function")
    )
    routes = sorted(
        f"{rule.rule} {sorted(rule.methods - {'HEAD', 'OPTIONS'})} {rule.endpoint}"
        for rule in app.server.url_map.iter_rules()
    )
    return {
        "layout_sha256": _sha(layout),
        "layout_bytes": len(layout),
        "index_string_sha256": _sha(app.index_string),
        "title": app.title,
        "callbacks": callbacks,
        "clientside_sha256": [_sha(entry) for entry in clientside],
        "inline_scripts_sha256": [_sha(norm(s)) for s in getattr(app, "_inline_scripts", [])],
        "routes": routes,
    }


@pytest.fixture(scope="module")
def described(tmp_path_factory):
    root = tmp_path_factory.mktemp("wb")
    described = {
        name: _describe(create_workbench(**kwargs), str(root))
        for name, kwargs in _variants(root).items()
    }
    # Keep the golden file small: full callback detail for the default app,
    # a digest of the callback table for the other variants.
    for name, record in described.items():
        if name != "default":
            record["callbacks"] = {"sha256": _sha(json.dumps(record["callbacks"], sort_keys=True))}
    return described


def _library_versions() -> dict:
    import dash
    import plotly

    return {"dash": dash.__version__, "plotly": plotly.__version__}


def test_workbench_structure_matches_golden(described):
    if REGEN:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        record = {"_versions": _library_versions(), **described}
        GOLDEN.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        pytest.skip("golden regenerated")
    golden = json.loads(GOLDEN.read_text())
    versions = golden.pop("_versions", None)
    if versions != _library_versions():
        # Layout JSON and routes depend on the Dash/Plotly release.
        pytest.skip(f"golden recorded with {versions}; installed {_library_versions()}")
    assert sorted(described) == sorted(golden)
    for name in golden:
        got, want = described[name], golden[name]
        assert sorted(got["callbacks"]) == sorted(want["callbacks"]), name
        for key in want["callbacks"]:
            assert got["callbacks"][key] == want["callbacks"][key], (name, key)
        for field in ("layout_sha256", "index_string_sha256", "title", "clientside_sha256",
                      "inline_scripts_sha256", "routes"):
            assert got[field] == want[field], (name, field)


def test_roi_save_keeps_existing_mask_when_write_fails(tmp_path, monkeypatch):
    from qmri_neuropipe.lib import viewer_canvas

    base = tmp_path / "base.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((3, 3, 3), np.float32), np.eye(4)), base)
    drawing = nib.Nifti1Image(np.ones((3, 3, 3), np.uint8), np.eye(4)).to_bytes()
    target = tmp_path / "roi.nii.gz"
    path, voxels = viewer_canvas.save_roi(drawing, target, base)
    assert voxels == 27 and nib.load(path).shape == (3, 3, 3)
    before = target.read_bytes()

    def failing_save(image, filename):
        Path(filename).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(viewer_canvas.nib, "save", failing_save)
    with pytest.raises(OSError, match="disk full"):
        viewer_canvas.save_roi(drawing, target, base, overwrite=True)
    assert target.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["base.nii.gz", "roi.nii.gz"]
