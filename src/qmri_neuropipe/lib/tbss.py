"""Prepare native FA maps for TBSS while preserving cohort order and target space."""

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np

from ..io.bids import get_entities_from_path
from .group_analysis import (
    _image_ref,
    _load_ref,
    _match_grid,
    _select_manifest,
    _source,
)
from .study_analysis import KEYS, MISSING, _visit_export, cohort_visits

COMMANDS = ("fslmaths", "flirt", "fnirt", "applywarp", "fslmerge", "tbss_skeleton", "distancemap")


def plan_tbss(*, manifest=None, derivatives=None, cohort=None, pattern="*_FA.nii*", target=None,
              search_mask=None, fnirt_config=None, threshold=.2):
    """Resolve a native FA manifest or find one file for each selected NeuroSett visit."""
    if not 0 < float(threshold) < 1:
        raise ValueError("Enter a skeleton threshold between zero and one.")
    if manifest:
        source = Path(manifest).expanduser().resolve(strict=True)
        table = _select_manifest(_visit_export(source), cohort)
        candidates = [(sub, ses, source.parent / Path(image).expanduser() if image.lower() not in MISSING else None)
                      for sub, ses, image in table[[*KEYS, "image"]].itertuples(index=False, name=None)]
    else:
        if not derivatives or not cohort:
            raise ValueError("Choose a native FA manifest, or a derivatives folder and a NeuroSett cohort export.")
        root = Path(derivatives).expanduser().resolve(strict=True)
        if not root.is_dir() or not pattern or "/" in pattern or "\\" in pattern:
            raise ValueError("Choose a derivatives folder and a filename pattern without directories.")
        candidates = []
        for sub, ses in cohort_visits(None, cohort):
            directory = root / f"sub-{sub}"
            if ses:
                directory /= f"ses-{ses}"
            found = []
            for path in sorted(directory.rglob(pattern)):
                entities = get_entities_from_path(path)
                if (path.is_file() and path.name.endswith((".nii", ".nii.gz"))
                        and entities.get("sub") == sub and (entities.get("ses") or "") == ses
                        and (entities.get("space") or "").lower() in ("", "dwi", "native", "orig")):
                    found.append(path)
            if len(found) != 1:
                label = f"sub-{sub}" + (f"/ses-{ses}" if ses else "")
                raise ValueError(f"{label} has {len(found)} matching native FA maps. Refine the filename pattern or use a manifest.")
            candidates.append((sub, ses, found[0]))
    if len(candidates) < 2 or len({sub for sub, _, _ in candidates}) != len(candidates):
        raise ValueError("Give TBSS at least two participants with one visit each.")
    rows = []
    for sub, ses, path in candidates:
        if path is None:
            raise ValueError(f"Missing FA map for sub-{sub}.")
        ref = _image_ref(path)
        _load_ref(ref)
        rows.append({"participant_id": f"sub-{sub}", "session_id": f"ses-{ses}" if ses else "n/a", "image": ref})
    if len({row["image"]["path"] for row in rows}) != len(rows):
        raise ValueError("Use a different FA image for every participant.")
    if target:
        if not search_mask or not fnirt_config:
            raise ValueError("A custom FA template needs a matching projection search-rule mask and FNIRT configuration.")
    else:
        if search_mask or fnirt_config:
            raise ValueError("Choose a custom FA target when supplying a custom search-rule mask or configuration.")
        fsldir = os.environ.get("FSLDIR")
        if not fsldir:
            raise ValueError("Set FSLDIR to use the built-in FMRIB58 FA target.")
        standard = Path(fsldir) / "data" / "standard"
        target = standard / "FMRIB58_FA_1mm.nii.gz"
        search_mask = standard / "LowerCingulum_1mm.nii.gz"
        fnirt_config = Path(fsldir) / "etc" / "flirtsch" / "FA_2_FMRIB58_1mm.cnf"
    reference, search = _image_ref(target), _image_ref(search_mask)
    if not _match_grid(_load_ref(search), _load_ref(reference)):
        raise ValueError("The projection search-rule mask and FA target must share a voxel grid.")
    return {"version": 1, "rows": rows, "target": reference, "search_mask": search,
            "fnirt_config": _source(fnirt_config), "threshold": float(threshold)}


def run_tbss(plan, output):
    """Run FSL registration and skeleton projection in the chosen target grid."""
    if plan.get("version") != 1:
        raise ValueError("Unsupported TBSS plan.")
    output = Path(output).expanduser().resolve()
    tools = {name: shutil.which(name) for name in COMMANDS}
    if missing := [name for name, path in tools.items() if not path]:
        raise ValueError(f"FSL commands are missing from PATH: {', '.join(missing)}.")
    template = _load_ref(plan["target"])
    ref_data = np.asarray(template.dataobj)
    if not np.isfinite(ref_data).all() or ref_data.min() < 0 or ref_data.max() > 1.001 or not ref_data.any():
        raise ValueError("The registration target must contain finite FA values from 0 to 1.")
    search = _load_ref(plan["search_mask"])
    if not _match_grid(search, template) or not np.isin(np.asarray(search.dataobj), (0, 1)).all():
        raise ValueError("The search-rule mask must be binary and share the FA template grid.")
    config = plan["fnirt_config"]
    if _source(config["path"]) != config:
        raise ValueError("The FNIRT configuration changed since review.")
    output.mkdir(parents=True, exist_ok=False)
    (output / "preparation-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    shutil.copyfile(config["path"], output / "fnirt.cnf")
    nib.save(template, output / "target_FA.nii.gz")
    nib.save(search, output / "search_rule_mask.nii.gz")
    env = {**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}
    steps = []

    def run(name, *args):
        command = [tools[name], *map(str, args)]
        steps.append(command)
        (output / "commands.json").write_text(json.dumps(steps, indent=2), encoding="utf-8")
        subprocess.run(command, cwd=output, env=env, check=True)

    aligned = []
    for index, row in enumerate(plan["rows"]):
        print(f"Registering {row['participant_id']} / {row['session_id']}", flush=True)
        source = _load_ref(row["image"])
        data = np.asarray(source.dataobj)
        if min(source.shape) < 3 or not np.isfinite(data).all() or data.min() < 0 or data.max() > 1.001 or not data.any():
            raise ValueError(f"Expected a finite, nonempty FA image between 0 and 1: {row['image']['path']}")
        prefix = f"vol-{index:05d}"
        fa, affine = f"{prefix}_FA.nii.gz", f"{prefix}_affine.mat"
        weight, warp = f"{prefix}_weight.nii.gz", f"{prefix}_warp.nii.gz"
        x, y, z = (size - 2 for size in source.shape)
        run("fslmaths", row["image"]["path"], "-min", 1, "-ero", "-roi", 1, x, 1, y, 1, z, 0, 1, fa)
        run("fslmaths", fa, "-bin", weight)
        run("fslmaths", weight, "-dilD", "-dilD", "-sub", 1, "-abs", "-add", weight, weight, "-odt", "char")
        run("flirt", "-in", fa, "-ref", "target_FA.nii.gz", "-inweight", weight, "-omat", affine)
        run("fnirt", f"--in={fa}", "--ref=target_FA.nii.gz", f"--aff={affine}", "--config=fnirt.cnf", f"--cout={warp}")
        registered = f"{prefix}_registered_FA.nii.gz"
        run("applywarp", "-i", fa, "-r", "target_FA.nii.gz", "-w", warp, "-o", registered, "--rel")
        aligned.append(registered)
    print("Creating cohort FA skeleton and projecting the registered maps", flush=True)
    mask, stack = "mean_FA_mask.nii.gz", "all_FA.nii.gz"
    mean, skeleton, skel_mask = "mean_FA.nii.gz", "mean_FA_skeleton.nii.gz", "mean_FA_skeleton_mask.nii.gz"
    distance, projected = "skeleton_distance.nii.gz", "all_FA_skeletonised.nii.gz"
    run("fslmerge", "-t", stack, *aligned)
    run("fslmaths", stack, "-max", 0, "-Tmin", "-bin", mask, "-odt", "char")
    run("fslmaths", stack, "-mas", mask, stack)
    run("fslmaths", stack, "-Tmean", mean)
    run("tbss_skeleton", "-i", mean, "-o", skeleton)
    run("fslmaths", skeleton, "-thr", plan["threshold"], "-bin", skel_mask)
    if not np.asanyarray(nib.load(output / skel_mask).dataobj).any():
        raise ValueError("The thresholded skeleton is empty. Inspect the mean FA and choose a suitable threshold.")
    run("fslmaths", mask, "-mul", -1, "-add", 1, "-add", skel_mask, distance)
    run("distancemap", "-i", distance, "-o", distance)
    run("tbss_skeleton", "-i", mean, "-p", plan["threshold"], distance, "search_rule_mask.nii.gz", stack, projected)
    result = nib.load(output / projected)
    if result.shape != (*template.shape, len(plan["rows"])) or not np.allclose(
        result.affine, template.affine, atol=1e-4, rtol=0
    ):
        raise ValueError("Projected cohort has an unexpected volume count or grid.")
    with (output / "projected-images.tsv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow([*KEYS, "image"])
        for index, row in enumerate(plan["rows"]):
            name = f"vol-{index:05d}_projected_FA.nii.gz"
            nib.save(nib.Nifti1Image(np.asarray(result.dataobj[..., index]), template.affine), output / name)
            writer.writerow([*(row[key] for key in KEYS), name])
    print(f"Review registration and the skeleton before inference: {output}", flush=True)


def tbss_script(plan_path):
    return (
        "import json\nimport os\nfrom pathlib import Path\n"
        "from qmri_neuropipe.lib.tbss import run_tbss\n\n"
        f"plan = json.loads(Path({str(plan_path)!r}).read_text(encoding='utf-8'))\n"
        "run_tbss(plan, Path(os.environ.get('QNEURO_ANALYSIS_OUTPUT', '.')) / 'tbss-preparation')\n"
    )
