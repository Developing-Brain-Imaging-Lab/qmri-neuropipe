"""Characterization of CoregistrationStep.run (roadmap Phase 2).

Every external tool the step calls is replaced by a fake that records its
arguments and writes a plausible output. Each scenario's record (tool calls,
result, files written, context changes, or the error raised) is compared
with ``data/coregistration_golden.json``, which was generated from the code
before CoregistrationStep.run was split up.

Regenerate only on purpose, after an intended behavior change:

    QMRI_REGEN_COREG_GOLDEN=1 pytest tests/test_coregistration_characterization.py
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.config import PipelineConfig
from qmri_neuropipe.core.types import DWIFile, ImageFile
from qmri_neuropipe.interfaces import ants, c3d, freesurfer, fsl, mrtrix
from qmri_neuropipe.lib.common import registration
from qmri_neuropipe.lib.common.registration import CoregistrationStep

GOLDEN = Path(__file__).parent / "data" / "coregistration_golden.json"
REGEN = os.environ.get("QMRI_REGEN_COREG_GOLDEN") == "1"

ANAT_SHAPE, ANAT_AFFINE = (6, 7, 8), np.diag([2.0, 2.0, 2.0, 1.0])
DWI_SHAPE = (6, 7, 8, 3)
TARGET_SHAPE, TARGET_AFFINE = (10, 11, 12), np.diag([1.5, 1.5, 1.5, 1.0])


# ---------------------------------------------------------------- fake tools

class FakeTools:
    """Record tool calls and write outputs with plausible geometry."""

    def __init__(self, root: Path):
        self.root = root
        self.calls: list = []
        self.geometry: dict[str, tuple] = {}  # non-NIfTI images (.mif)

    # geometry helpers -------------------------------------------------
    def geom(self, path):
        path = getattr(path, "img", path)
        key = str(path)
        if key in self.geometry:
            return self.geometry[key]
        image = nib.load(key)
        return tuple(image.shape), image.affine

    def save(self, path, shape, affine):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".mif":
            self.geometry[str(path)] = (tuple(shape), affine)
            path.write_bytes(b"fake-mif")
            return
        nib.save(nib.Nifti1Image(np.ones(shape, dtype=np.float32), affine), str(path))

    def resample(self, source, reference, out):
        src_shape, _ = self.geom(source)
        ref_shape, ref_affine = self.geom(reference)
        self.save(out, tuple(ref_shape[:3]) + tuple(src_shape[3:]), ref_affine)

    def record(self, name, **kwargs):
        self.calls.append([name, kwargs])

    @staticmethod
    def write_matrix(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(path, np.eye(4))

    # fsl ----------------------------------------------------------------
    def flirt(self, in_file, ref_file, out_file=None, omat=None, dof=6, cost="corratio",
              extra_args="", extra_opts=None, force=False):
        self.record("fsl.flirt", in_file=in_file, ref_file=ref_file, out_file=out_file, omat=omat,
                    dof=dof, cost=cost, extra_args=extra_args, extra_opts=extra_opts)
        if out_file:
            self.resample(in_file, ref_file, out_file)
        if omat:
            self.write_matrix(omat)

    def apply_xfm_4d(self, in_file, ref_file, out_file, mat, interp="trilinear"):
        self.record("fsl.apply_xfm_4d", in_file=in_file, ref_file=ref_file, out_file=out_file,
                    mat=mat, interp=interp)
        self.resample(in_file, ref_file, out_file)

    def rotate_bvecs(self, bvecs, mat, out_bvecs):
        self.record("fsl.rotate_bvecs", bvecs=bvecs, mat=mat, out_bvecs=out_bvecs)
        shutil.copy(bvecs, out_bvecs)

    # ants ---------------------------------------------------------------
    def registration(self, fixed_file, moving_file, out_prefix, transform_type="Rigid",
                     interpolator="linear", nthreads=1, **kwargs):
        self.record("ants.registration", fixed_file=fixed_file, moving_file=moving_file,
                    out_prefix=out_prefix, transform_type=transform_type, nthreads=nthreads, **kwargs)
        affine = Path(str(out_prefix) + "0GenericAffine.mat")
        affine.parent.mkdir(parents=True, exist_ok=True)
        affine.write_text("itk-affine\n")
        warped = Path(str(out_prefix) + "Warped.nii.gz")
        self.resample(moving_file, fixed_file, warped)
        return str(warped), [str(affine)]

    def apply_transforms(self, fixed_file, moving_file, out_file, transforms, invert_transforms=None,
                         interpolator="linear", nthreads=1, **kwargs):
        self.record("ants.apply_transforms", fixed_file=fixed_file, moving_file=moving_file,
                    out_file=out_file, transforms=transforms, interpolator=interpolator,
                    nthreads=nthreads, **kwargs)
        self.resample(moving_file, fixed_file, out_file)

    # c3d ----------------------------------------------------------------
    def ants2fsl(self, ref_file, in_file, transform_file, out_file):
        self.record("c3d.ants2fsl", ref_file=ref_file, in_file=in_file,
                    transform_file=transform_file, out_file=out_file)
        self.write_matrix(out_file)

    def fsl2ants(self, ref_file, in_file, transform_file, out_file):
        self.record("c3d.fsl2ants", ref_file=ref_file, in_file=in_file,
                    transform_file=transform_file, out_file=out_file)
        Path(out_file).write_text("itk\n")

    # freesurfer ---------------------------------------------------------
    def mri_coreg(self, moving_file, reference_file, out_lta, *, dof=6, nthreads=1, force=False):
        self.record("freesurfer.mri_coreg", moving_file=moving_file, reference_file=reference_file,
                    out_lta=out_lta, dof=dof, nthreads=nthreads, force=force)
        Path(out_lta).write_text("lta\n")
        return Path(out_lta)

    def lta_to_fsl(self, in_lta, out_file, src=None, trg=None, invert=False, force=False):
        self.record("freesurfer.lta_to_fsl", in_lta=in_lta, out_file=out_file, src=src, trg=trg,
                    invert=invert, force=force)
        self.write_matrix(out_file)
        return Path(out_file)

    def bbregister(self, in_file, target_file, out_reg_file, contrast_type="t2",
                   fsl_mat_out=None, subjects_dir=None):
        self.record("freesurfer.bbregister", in_file=in_file, target_file=target_file,
                    out_reg_file=out_reg_file, contrast_type=contrast_type,
                    fsl_mat_out=fsl_mat_out, subjects_dir=subjects_dir)
        Path(out_reg_file).write_text("reg\n")
        if fsl_mat_out:
            self.write_matrix(fsl_mat_out)

    def mri_convert(self, in_file, out_file):
        self.record("freesurfer.mri_convert", in_file=in_file, out_file=out_file)
        shape, affine = self.geom(in_file)
        self.save(out_file, shape, affine)

    def mri_synthmorph_register(self, moving, target, transform_out, output_image=None,
                                inverse_transform_out=None, model="rigid", extra_args="",
                                overwrite=False):
        self.record("freesurfer.mri_synthmorph_register", moving=moving, target=target,
                    transform_out=transform_out, model=model, extra_args=extra_args,
                    overwrite=overwrite)
        Path(transform_out).write_text("lta\n")

    # mrtrix -------------------------------------------------------------
    def dwiextract(self, in_file, out_file, bzero=False, no_bzero=False, nthreads=1, force=False, **kwargs):
        self.record("mrtrix.dwiextract", in_file=in_file, out_file=out_file, bzero=bzero,
                    no_bzero=no_bzero, nthreads=nthreads, force=force)
        shape, affine = self.geom(in_file)
        self.save(out_file, tuple(shape[:3]) + (2,), affine)

    def mrmath(self, in_file, operation, out_file, axis=None, nthreads=1, force=False):
        self.record("mrtrix.mrmath", in_file=in_file, operation=operation, out_file=out_file,
                    axis=axis, nthreads=nthreads, force=force)
        shape, affine = self.geom(in_file)
        self.save(out_file, tuple(shape[:3]), affine)

    def mrconvert(self, in_file, out_file, in_bvec=None, in_bval=None, export_grad_fsl=None,
                  nthreads=1, force=False, **kwargs):
        self.record("mrtrix.mrconvert", in_file=in_file, out_file=out_file, in_bvec=in_bvec,
                    in_bval=in_bval, export_grad_fsl=export_grad_fsl, nthreads=nthreads,
                    force=force, **kwargs)
        shape, affine = self.geom(in_file)
        self.save(out_file, shape, affine)
        if export_grad_fsl:
            for grad in export_grad_fsl:
                Path(grad).write_text("0 1000 1000\n")

    def transformconvert(self, in_transform, out_mrtrix_transform, operation, ref_image=None,
                         in_image=None, force=False):
        self.record("mrtrix.transformconvert", in_transform=in_transform,
                    out_mrtrix_transform=out_mrtrix_transform, operation=operation,
                    ref_image=ref_image, in_image=in_image, force=force)
        self.write_matrix(out_mrtrix_transform)

    def mrtransform(self, in_file, out_file, linear_transform=None, template=None, interp=None,
                    nthreads=1, force=False, **kwargs):
        self.record("mrtrix.mrtransform", in_file=in_file, out_file=out_file,
                    linear_transform=linear_transform, template=template, interp=interp,
                    nthreads=nthreads, force=force, **kwargs)
        if template:
            self.resample(in_file, template, out_file)
        else:
            shape, affine = self.geom(in_file)
            self.save(out_file, shape, affine)

    # module helpers ----------------------------------------------------
    def strip_for_registration(self, config, logger, image, output_dir, role, cfg, nthreads, force=False):
        self.record("registration._strip_for_registration", image=image, role=role)
        out = Path(output_dir) / f"stripped_{role}.nii.gz"
        shape, affine = self.geom(image)
        self.save(out, shape, affine)
        return out


def _install(monkeypatch, tools: FakeTools):
    for module, names in (
        (fsl, ("flirt", "apply_xfm_4d", "rotate_bvecs")),
        (ants, ("registration", "apply_transforms")),
        (c3d, ("ants2fsl", "fsl2ants")),
        (freesurfer, ("mri_coreg", "lta_to_fsl", "bbregister", "mri_convert", "mri_synthmorph_register")),
        (mrtrix, ("dwiextract", "mrmath", "mrconvert", "transformconvert", "mrtransform")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(tools, name))
    monkeypatch.setattr(registration, "_strip_for_registration", tools.strip_for_registration)
    monkeypatch.setattr(registration, "_ants_affine_to_ras_matrix", lambda _path: np.eye(4))


# ---------------------------------------------------------------- scenarios

def _scenarios():
    scenarios = []
    methods = ("fsl", "ants", "synthmorph", "freesurfer")
    for method in methods:
        for kind in ("anat", "dwi"):
            for apply_method in ("native", "mrtrix"):
                for res in ("anatomical", "native", 2.0, "dwi-spacing"):
                    scenarios.append(dict(method=method, kind=kind, apply_method=apply_method,
                                          res=res, pair=method == "freesurfer", mask=True))
                scenarios.append(dict(method=method, kind=kind, apply_method=apply_method,
                                      res="anatomical", pair=True, mask=False))
                for res in ("anatomical", "native"):
                    scenarios.append(dict(method=method, kind=kind, apply_method=apply_method,
                                          res=res, pair=method == "freesurfer", mask=True, rerun=True))
                    scenarios.append(dict(method=method, kind=kind, apply_method=apply_method,
                                          res=res, pair=method == "freesurfer", mask=True,
                                          mode="header"))
            scenarios.append(dict(method=method, kind=kind, apply_method="native", res="anatomical",
                                  pair=method == "freesurfer", mask=True, strip=True))
            scenarios.append(dict(method=method, kind=kind, apply_method="native", res="anatomical",
                                  pair=method == "freesurfer", mask=True, struct_mask=True))
    for kind in ("anat", "dwi"):
        for apply_method in ("native", "mrtrix"):
            for target_modality in ("T1w", "b0"):
                scenarios.append(dict(method="freesurfer", kind=kind, apply_method=apply_method,
                                      res="anatomical", pair=False, mask=True, bbregister=True,
                                      target_modality=target_modality))
    scenarios.append(dict(method="ants", kind="dwi", apply_method="native", res="anatomical",
                          pair=False, mask=False, bare=True))
    for modality in ("T1w", "T2w"):
        scenarios.append(dict(method="fsl", kind="anat", apply_method="native", res="anatomical",
                              pair=False, mask=False, infer_target=True, target_modality=modality))
    for apply_method in ("native", "mrtrix"):
        scenarios.append(dict(method="ants", kind="dwi", apply_method=apply_method, res="anatomical",
                              pair=False, mask=True, timing=True))
    for bbr in ("ok", "fails"):
        scenarios.append(dict(method="fsl", kind="dwi", apply_method="native", res="anatomical",
                              pair=False, mask=False, bbr=bbr))
    scenarios.append(dict(method="ants", kind="anat", apply_method="native", res="anatomical",
                          pair=False, mask=False, mode="bogus"))
    scenarios.append(dict(method="bogus", kind="anat", apply_method="native", res="anatomical",
                          pair=False, mask=False))
    for scenario in scenarios:
        scenario.setdefault("mode", "resample")
        scenario.setdefault("target_modality", "T1w")
        scenario["id"] = "-".join(
            f"{key}={scenario[key]}" for key in sorted(scenario)
            if key != "id" and scenario[key] not in (False, None)
        )
    return scenarios


SCENARIOS = _scenarios()


def _make_inputs(root: Path, scenario):
    bids = root / "bids"
    anat_dir = bids / "sub-01" / "anat"
    anat_dir.mkdir(parents=True)
    target = anat_dir / "sub-01_T1w.nii.gz"
    nib.save(nib.Nifti1Image(np.ones(TARGET_SHAPE, np.float32), TARGET_AFFINE), str(target))
    if scenario.get("struct_mask"):
        nib.save(nib.Nifti1Image(np.ones(TARGET_SHAPE, np.uint8), TARGET_AFFINE),
                 str(anat_dir / "sub-01_T1w_mask.nii.gz"))

    if scenario["kind"] == "dwi":
        d = bids / "sub-01" / "dwi"
        d.mkdir(parents=True)
        img = d / "sub-01_dwi.nii.gz"
        nib.save(nib.Nifti1Image(np.ones(DWI_SHAPE, np.float32), ANAT_AFFINE), str(img))
        (d / "sub-01_dwi.bval").write_text("0 1000 1000\n")
        (d / "sub-01_dwi.bvec").write_text("0 1 0\n0 0 1\n0 0 0\n")
        (d / "sub-01_dwi.json").write_text(json.dumps({"RepetitionTime": 3.0}))
        timing = {}
        if scenario.get("timing"):
            (d / "sub-01_dwi.bigdelta").write_text("40 40 40\n")
            (d / "sub-01_dwi.delta").write_text("10 10 10\n")
            timing = dict(Delta=d / "sub-01_dwi.bigdelta", delta=d / "sub-01_dwi.delta")
        image = DWIFile(img=img, bval=d / "sub-01_dwi.bval", bvec=d / "sub-01_dwi.bvec",
                        json=d / "sub-01_dwi.json", entities={"sub": "01", "suffix": "dwi"}, **timing)
    else:
        img = anat_dir / "sub-01_T2w.nii.gz"
        nib.save(nib.Nifti1Image(np.ones(ANAT_SHAPE, np.float32), ANAT_AFFINE), str(img))
        image = ImageFile(img=img, entities={"sub": "01", "suffix": "T2w"})

    options = {"apply_method": scenario["apply_method"], "output_resolution": scenario["res"],
               "application_mode": scenario["mode"]}
    if scenario.get("pair"):
        proxies = root / "proxies"
        proxies.mkdir()
        moving, fixed = proxies / "moving_proxy.nii.gz", proxies / "fixed_proxy.nii.gz"
        nib.save(nib.Nifti1Image(np.ones(ANAT_SHAPE, np.float32), ANAT_AFFINE), str(moving))
        nib.save(nib.Nifti1Image(np.ones(TARGET_SHAPE, np.float32), TARGET_AFFINE), str(fixed))
        options.update(registration_moving=str(moving), registration_fixed=str(fixed),
                       application_fixed=str(target))
    if scenario.get("strip"):
        options["skull_strip"] = {"enabled": True, "method": "fsl"}
    if scenario.get("bbregister"):
        subjects = root / "freesurfer"
        mri = subjects / "sub-01" / "mri"
        mri.mkdir(parents=True)
        nib.save(nib.MGHImage(np.ones(TARGET_SHAPE, np.float32), TARGET_AFFINE), str(mri / "orig.mgz"))
        options.update(subjects_dir=str(subjects), subject_id="sub-01")
    if scenario["method"] == "synthmorph":
        options["synthmorph_model"] = "rigid"
    if scenario.get("bbr"):
        options["cost"] = "bbr"

    context = None
    if not scenario.get("bare"):
        context = {"current_image": image, "t1w_files": [ImageFile(img=target, entities={"sub": "01", "suffix": "T1w"})]}
        if scenario.get("infer_target"):
            t2w = anat_dir / "sub-01_acq-ref_T2w.nii.gz"
            nib.save(nib.Nifti1Image(np.ones(TARGET_SHAPE, np.float32), TARGET_AFFINE), str(t2w))
            context["t2w_files"] = [ImageFile(img=t2w, entities={"sub": "01", "acq": "ref", "suffix": "T2w"})]
        if scenario.get("mask"):
            mask = img.parent / "sub-01_desc-brain_mask.nii.gz"
            nib.save(nib.Nifti1Image(np.ones(ANAT_SHAPE, np.uint8), ANAT_AFFINE), str(mask))
            context["current_mask"] = ImageFile(img=mask, entities={"sub": "01", "desc": "brain", "suffix": "mask"})
    return image, target, options, context


# ---------------------------------------------------------------- snapshot

def _normalize(value, root: Path):
    text_root = str(root)
    if isinstance(value, (Path, str)):
        return str(value).replace(text_root, "<tmp>")
    if isinstance(value, (ImageFile, DWIFile)):
        fields = {"type": type(value).__name__}
        for name in ("img", "bvec", "bval", "json", "Delta", "delta"):
            if hasattr(value, name):
                fields[name] = _normalize(getattr(value, name), root)
        fields["entities"] = dict(sorted((getattr(value, "entities", {}) or {}).items()))
        return fields
    if isinstance(value, dict):
        return {_normalize(str(k), root): _normalize(v, root) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize(v, root) for v in value]
    if isinstance(value, np.ndarray):
        return np.round(value, 6).tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _files(root: Path):
    listing = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() and not path.is_symlink():
            continue
        rel = str(path.relative_to(root))
        if rel.startswith(("bids/", "proxies/")) and "work" not in rel:
            continue
        entry = "file"
        if path.name.endswith((".nii", ".nii.gz", ".mgz")):
            try:
                entry = [int(n) for n in nib.load(str(path)).shape]
            except Exception:
                entry = "unreadable"
        elif path.suffix == ".json":
            entry = _normalize(json.loads(path.read_text()), root)
        listing[rel] = entry
    return listing


def _snapshot(scenario, tmp_path: Path, monkeypatch):
    tools = FakeTools(tmp_path)
    _install(monkeypatch, tools)
    image, target, options, context = _make_inputs(tmp_path, scenario)
    config = PipelineConfig(bids_dir=tmp_path / "bids", output_dir=tmp_path / "derivatives")
    step = CoregistrationStep(config, logging.getLogger("coreg-characterization"),
                              method=scenario["method"])
    first_arg = context if context is not None else image
    if scenario.get("bbr"):
        from qmri_neuropipe.lib.anat import segmentation

        def fake_wm(target_image, out_dir, method="fast", nthreads=1, gpu=False):
            tools.record("segmentation.generate_wm_segmentation", target=target_image, method=method)
            if scenario["bbr"] == "fails":
                raise RuntimeError("FAST unavailable")
            out = Path(out_dir) / "wmseg.nii.gz"
            tools.save(out, TARGET_SHAPE, TARGET_AFFINE)
            return out

        monkeypatch.setattr(segmentation, "generate_wm_segmentation", fake_wm)
    if scenario.get("infer_target"):
        target = None
    run_kwargs = dict(target=target, options=dict(options), target_modality=scenario["target_modality"],
                      force=not scenario.get("rerun"), nthreads=2)

    def run_once():
        try:
            out = step.run(first_arg, tmp_path / "work", **run_kwargs)
        except Exception as exc:  # the error is part of the behavior
            return {"error": type(exc).__name__, "message": _normalize(str(exc), tmp_path)}
        if isinstance(out, dict):
            return {"context": _normalize(
                {k: v for k, v in out.items() if k in {"current_image", "current_mask",
                                                       "spatial_transform", "gnl_transform_map"}},
                tmp_path)}
        return {"result": _normalize(out, tmp_path)}

    record = {"first": run_once(), "calls": _normalize(tools.calls, tmp_path)}
    if scenario.get("rerun"):
        tools.calls.clear()
        if context is not None:
            context["current_image"] = image
        record["second"] = run_once()
        record["second_calls"] = _normalize(tools.calls, tmp_path)
    record["files"] = _files(tmp_path)
    return record


_golden_cache = {}


def _golden():
    if not _golden_cache and GOLDEN.exists():
        _golden_cache.update(json.loads(GOLDEN.read_text()))
    return _golden_cache


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_coregistration_matches_golden(scenario, tmp_path, monkeypatch):
    record = json.loads(json.dumps(_snapshot(scenario, tmp_path, monkeypatch)))
    if REGEN:
        golden = dict(_golden())
        golden[scenario["id"]] = record
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(dict(sorted(golden.items())), indent=1) + "\n")
        _golden_cache.clear()
        return
    assert scenario["id"] in _golden(), "No golden record; regenerate deliberately."
    assert record == _golden()[scenario["id"]]
