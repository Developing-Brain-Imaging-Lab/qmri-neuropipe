"""Review ordered group inputs and run FSL inference on prepared spatial maps."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pandas as pd

from .study_analysis import KEYS, MISSING, _visit_export, cohort_visits


METHODS = {"tbss": "TBSS", "vbm": "VBM", "gbss": "GBSS"}
TFCE = {"tbss": "2d", "vbm": "3d"}


def _source(path):
    path = Path(path).expanduser().resolve(strict=True)
    info = path.stat()
    if not path.is_file():
        raise ValueError(f"Not a regular input file: {path}")
    return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _image_ref(path):
    if str(path).lower().endswith((".nii", ".nii.gz")):
        return _source(path)
    raise ValueError(f"Use a NIfTI .nii or .nii.gz file: {path}")


def _load_ref(source):
    if _source(source["path"]) != source:
        raise ValueError(f"Input changed since review: {source['path']}")
    image = nib.load(source["path"])
    if len(image.shape) != 3 or not np.isfinite(image.affine).all():
        raise ValueError(f"Expected a 3D common-space image: {source['path']}")
    return image


def _match_grid(image, reference):
    return image.shape == reference.shape and np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0)


def _select_manifest(frame, membership=None):
    if "image" not in frame:
        raise ValueError("The image manifest needs participant_id, session_id, and image columns.")
    if frame.duplicated(KEYS).any():
        raise ValueError("The image manifest contains duplicate participant/session rows.")
    if membership:
        selected = set(cohort_visits(None, membership))
        present = set(frame[KEYS].itertuples(index=False, name=None))
        missing = selected - present
        if missing:
            examples = ", ".join(f"sub-{sub}/ses-{ses}" if ses else f"sub-{sub}" for sub, ses in sorted(missing)[:5])
            raise ValueError(f"{len(missing)} cohort visit(s) lack an image row: {examples}.")
        frame = frame.loc[[pair in selected for pair in frame[KEYS].itertuples(index=False, name=None)]].copy()
    if frame.empty or frame["participant_id"].duplicated().any():
        raise ValueError("Select one visit per participant for an independent group analysis.")
    return frame


def _review_rows(manifest, mask_ref, membership=None, phenotypes=None, group=None, covariates=()):
    source = Path(manifest).expanduser().resolve(strict=True)
    frame = _select_manifest(_visit_export(source), membership)
    columns = list(covariates) + ([group] if group else [])
    if len(columns) != len(set(columns)) or set(columns) & {*KEYS, "image", "intercept"}:
        raise ValueError("Group and covariate fields must be distinct from each other and the required manifest columns.")
    if phenotypes and columns:
        visits = _visit_export(phenotypes)
        if not set(columns).issubset(visits):
            raise ValueError("One or more design fields are missing from the NeuroSett or visit export.")
        keys = set(frame[KEYS].itertuples(index=False, name=None))
        visits = visits.loc[[pair in keys
                            for pair in visits[KEYS].itertuples(index=False, name=None)], KEYS + columns].copy()
        for key in covariates:
            visits[key] = pd.to_numeric(visits[key], errors="coerce")
        visits = visits.drop_duplicates()
        if visits.duplicated(KEYS).any():
            raise ValueError("The visit export contains conflicting values for a selected design field.")
        frame = frame.drop(columns=columns, errors="ignore").merge(visits, on=KEYS, how="left", sort=False,
                                                                    validate="one_to_one")
    if not set(columns).issubset(frame):
        raise ValueError("One or more design fields are missing from the image manifest.")
    frame = frame.fillna("")
    mask = _load_ref(mask_ref)
    mask_data = np.asarray(mask.dataobj)
    if not np.isin(mask_data, [0, 1]).all() or not mask_data.any():
        raise ValueError("Use a nonempty binary group mask with values 0 and 1.")
    rows = []
    for _, item in frame.iterrows():
        image_text = item["image"]
        if image_text.lower() in MISSING:
            raise ValueError(f"Missing image for sub-{item['participant_id']}.")
        image = _image_ref(source.parent / Path(image_text).expanduser())
        if not _match_grid(_load_ref(image), mask):
            raise ValueError(f"Image and mask grids differ: {Path(image['path']).name}.")
        rows.append({
            "participant_id": f"sub-{item['participant_id']}",
            "session_id": f"ses-{item['session_id']}" if item["session_id"] else "n/a",
            "image": image, "fields": {key: str(item[key]) for key in columns},
        })
    if len({row["image"]["path"] for row in rows}) != len(rows):
        raise ValueError("Each participant must have a distinct input image.")
    return rows


def group_design(rows, covariates=(), group=None, reference=None, comparison=None, effect=None):
    names = ["intercept"]
    vectors = [np.ones(len(rows))]
    if group:
        if (not reference or not comparison or reference == comparison
                or reference.lower() in MISSING or comparison.lower() in MISSING):
            raise ValueError("Enter distinct reference and comparison group labels.")
        levels = [row["fields"][group] for row in rows]
        if set(levels) != {reference, comparison} or any(levels.count(level) < 2 for level in (reference, comparison)):
            raise ValueError("The two named groups must account for all rows, with at least two participants per group.")
        names.append(group)
        vectors.append(np.asarray(levels) == comparison)
    for name in covariates:
        values = pd.to_numeric([row["fields"][name] for row in rows], errors="coerce").astype(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Covariate {name!r} requires a finite numeric value for every row.")
        names.append(name)
        vectors.append(values - values.mean())
    matrix = np.column_stack(vectors).astype(float)
    if len(rows) <= len(names) or np.linalg.matrix_rank(matrix) != len(names):
        raise ValueError("The design is rank-deficient or has no residual degrees of freedom.")
    effect = effect or group or "intercept"
    if effect not in names:
        raise ValueError("Choose intercept, the group field, or a numeric covariate as the effect.")
    contrast = [float(name == effect) for name in names]
    if effect == group:
        contrast_name = f"{comparison} > {reference}"
    elif effect == "intercept" and group:
        contrast_name = f"{reference} adjusted mean > 0"
    else:
        contrast_name = f"{effect} > 0"
    return names, matrix.tolist(), contrast, contrast_name


def make_plan(method, manifest, mask, membership=None, phenotypes=None, group=None, reference=None,
              comparison=None, covariates=(), effect=None, permutations=5000, tfce=None):
    if method not in METHODS or not manifest or not mask:
        raise ValueError("Choose a method, image manifest, and group mask.")
    if type(permutations) is not int or permutations < 1:
        raise ValueError("Choose a positive integer permutation count.")
    tfce = TFCE.get(method, tfce)
    if tfce not in {"2d", "3d"}:
        raise ValueError("Choose the TFCE mode specified by the GBSS protocol.")
    if isinstance(covariates, str):
        covariates = [value.strip() for value in covariates.split(",") if value.strip()]
    covariates = tuple(covariates or ())
    mask_ref = _image_ref(mask)
    rows = _review_rows(manifest, mask_ref, membership, phenotypes, group, covariates)
    names, matrix, contrast, contrast_name = group_design(rows, covariates, group, reference, comparison, effect)
    return {
        "version": 1, "method": method, "tfce": tfce, "permutations": permutations, "mask": mask_ref, "rows": rows,
        "columns": names, "design": matrix, "contrast": contrast, "contrast_name": contrast_name,
        "sources": {"image_manifest": _source(manifest), "neurosett_cohort": _source(membership) if membership else None,
                    "visit_export": _source(phenotypes) if phenotypes else None},
    }


def _write_vest(directory, plan):
    design = np.asarray(plan["design"], dtype=float)
    contrast = np.asarray(plan["contrast"], dtype=float)
    design_header = f"/NumWaves\t{design.shape[1]}\n/NumPoints\t{design.shape[0]}\n/Matrix"
    contrast_header = f"/NumWaves\t{design.shape[1]}\n/NumContrasts\t1\n/Matrix"
    np.savetxt(directory / "design.mat", design, header=design_header, comments="", fmt="%.12g")
    np.savetxt(directory / "design.con", contrast[None, :], header=contrast_header, comments="", fmt="%.12g")
    fields = list(plan["rows"][0]["fields"])
    with (directory / "image-order.tsv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["volume", *KEYS, "image", *fields])
        for index, row in enumerate(plan["rows"]):
            writer.writerow([index, *(row[key] for key in KEYS), row["image"]["path"],
                             *(row["fields"][field] for field in fields)])


def run_group_plan(plan, output):
    """Assemble the reviewed stack in manifest order and execute FSL randomise."""
    if plan.get("version") != 1 or plan.get("method") not in METHODS:
        raise ValueError("Unsupported group analysis plan.")
    randomise = shutil.which("randomise")
    if not randomise:
        raise ValueError("FSL randomise was not found on PATH.")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    mask = _load_ref(plan["mask"])
    inside = np.asarray(mask.dataobj, dtype=bool)
    (output / "group-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    _write_vest(output, plan)
    nib.save(nib.Nifti1Image(inside.astype(np.uint8), mask.affine), output / "mask.nii.gz")
    stack_path = output / "all_images.nii.gz"
    with TemporaryDirectory(dir=output, prefix=".stack-") as temp:
        stack = np.memmap(Path(temp) / "volumes.dat", mode="w+", dtype=np.float32,
                          shape=(*mask.shape, len(plan["rows"])), order="F")
        for index, row in enumerate(plan["rows"]):
            image = _load_ref(row["image"])
            if not _match_grid(image, mask):
                raise ValueError(f"Image and mask grids differ: {row['image']['path']}.")
            data = np.asarray(image.dataobj, dtype=np.float32)
            if not np.isfinite(data[inside]).all():
                raise ValueError(f"Nonfinite input values inside the mask: {row['image']['path']}.")
            stack[..., index] = np.where(inside, data, 0)
        nib.save(nib.Nifti1Image(stack, mask.affine), stack_path)
        del stack
    command = [randomise, "-i", "all_images.nii.gz", "-o", "group", "-m", "mask.nii.gz",
               "-t", "design.con", "-n", str(plan["permutations"]), "--T2" if plan["tfce"] == "2d" else "-T",
               "--seed=42"]
    if plan["columns"] == ["intercept"]:
        command += ["-1"]
    else:
        command += ["-d", "design.mat"]
    (output / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
    print(f"{METHODS[plan['method']]} · {len(plan['rows'])} participants · {plan['contrast_name']}", flush=True)
    subprocess.run(command, cwd=output, env={**os.environ, "FSLOUTPUTTYPE": "NIFTI_GZ"}, check=True)
    print(f"Group results: {output}", flush=True)


def group_script(plan_path):
    return (
        "import json\nimport os\nfrom pathlib import Path\n"
        "from qmri_neuropipe.lib.group_analysis import run_group_plan\n\n"
        f"plan_path = Path({str(plan_path)!r})\n"
        "plan = json.loads(plan_path.read_text(encoding='utf-8'))\n"
        "output = Path(os.environ.get('QNEURO_ANALYSIS_OUTPUT', '.')) / 'group-analysis'\n"
        "run_group_plan(plan, output)\n"
    )
