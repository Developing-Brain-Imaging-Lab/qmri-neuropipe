import json

import nibabel as nib
import numpy as np
import pytest

from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.interfaces import fsl
from qmri_neuropipe.io.dmri.bids import (
    bids_find_epi_fieldmaps,
    find_reversed_phase_groups,
)


def _image(directory, name, pe, *, shift=0, **metadata):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.nii.gz"
    sidecar = directory / f"{name}.json"
    affine = np.eye(4)
    affine[0, 3] = shift
    nib.save(nib.Nifti1Image(np.zeros((4, 4, 4, 2)), affine), path)
    sidecar.write_text(json.dumps({
        "PhaseEncodingDirection": pe, "TotalReadoutTime": 0.07, **metadata
    }))
    return path, sidecar


@pytest.mark.parametrize("link_kind", ["identifier", "intended_for"])
def test_dedicated_epi_is_linked_only_to_its_target(tmp_path, monkeypatch, link_kind):
    session = tmp_path / "sub-01" / "ses-01"
    name = "sub-01_ses-01_acq-test_dir-AP_dwi"
    target_meta = {"B0FieldSource": ["reverse"]} if link_kind == "identifier" else {}
    fmap_meta = (
        {"B0FieldIdentifier": "reverse"} if link_kind == "identifier"
        else {"IntendedFor": f"bids::sub-01/ses-01/dwi/{name}.nii.gz"}
    )
    img, sidecar = _image(session / "dwi", name, "j", **target_meta)
    bval = img.with_name(f"{name}.bval")
    bval.write_text("0 1000\n")
    target = DWIFile({"sub": "01", "acq": "test"}, img, sidecar, bval)
    other_img, other_json = _image(session / "dwi", "sub-01_ses-01_acq-other_dwi", "j")
    other = DWIFile({"sub": "01", "acq": "other"}, other_img, other_json)
    _image(session / "fmap", "sub-01_ses-01_dir-PA_epi", "j-", **fmap_meta)

    epis = bids_find_epi_fieldmaps(session / "fmap")
    groups = find_reversed_phase_groups([target, other], epi_files=epis)
    assert len(groups) == 1
    assert groups[0]["targets"] == [target]
    assert groups[0]["inputs"] == [target, *epis]

    monkeypatch.setattr(fsl, "run_cmd", lambda *args, **kwargs: None)
    fsl.topup(groups[0]["inputs"], tmp_path / "topup")
    assert (tmp_path / "topup_topup_datain.txt").read_text().splitlines() == [
        "0 1 0 0.070000", "0 -1 0 0.070000", "0 -1 0 0.070000",
    ]


def test_inferred_groups_require_matching_acquisition_and_grid(tmp_path):
    dwis = []
    for label, acq, pe, shift in [
        ("target", "test", "j", 0),
        ("valid", "test", "j-", 0),
        ("other_protocol", "other", "j-", 0),
        ("other_grid", "test", "j-", 2),
    ]:
        img, sidecar = _image(tmp_path, label, pe, shift=shift)
        dwis.append(DWIFile({"sub": "01", "acq": acq}, img, sidecar))
    assert find_reversed_phase_groups(dwis) == [{"inputs": dwis[:2], "targets": dwis[:2]}]


@pytest.mark.parametrize("rotated", [None, "0 nan\n0 0\n0 1\n", "0 1\n0 0\n0 0\n"])
def test_eddy_requires_fresh_valid_rotated_gradients(tmp_path, monkeypatch, rotated):
    img, sidecar = _image(tmp_path, "input_dwi", "j")
    bval = tmp_path / "input_dwi.bval"
    bvec = tmp_path / "input_dwi.bvec"
    bval.write_text("0 1000\n")
    bvec.write_text("0 0\n0 1\n0 0\n")
    dwi = DWIFile({}, img, sidecar, bval, bvec)
    corrected = tmp_path / "corrected.nii.gz"
    consumed = tmp_path / "corrected.bvec"
    original = tmp_path / "corrected.eddy_rotated_bvecs"
    corrected.write_bytes(b"old output")
    consumed.write_bytes(bvec.read_bytes())
    monkeypatch.setattr(fsl, "_check_eddy_supports_nthr", lambda _: False)

    def fake_eddy(*args, **kwargs):
        if rotated is not None:
            original.write_text(rotated)

    monkeypatch.setattr(fsl, "run_cmd", fake_eddy)
    if rotated is None or "nan" in rotated:
        with pytest.raises(RuntimeError, match="valid rotated gradient"):
            fsl.eddy(dwi, corrected, mask=img, cuda=False)
        assert not consumed.exists()
    else:
        result = fsl.eddy(dwi, corrected, mask=img, cuda=False)
        assert result.bvec.read_text() == rotated
        assert fsl.eddy_gradients_verified(result.bvec, bval)


def test_cross_run_dwi_can_only_be_an_explicit_topup_reference(tmp_path):
    img, sidecar = _image(tmp_path, "run-01", "j")
    rev_img, rev_json = _image(tmp_path, "run-02", "j-", B0FieldIdentifier="reverse")
    target = DWIFile({"run": "01"}, img, sidecar)
    reference = DWIFile({"run": "02"}, rev_img, rev_json)

    assert find_reversed_phase_groups([target], reference_dwis=[reference]) == []

    sidecar.write_text(json.dumps({"PhaseEncodingDirection": "j", "B0FieldSource": "reverse"}))
    assert find_reversed_phase_groups([target], reference_dwis=[reference]) == [
        {"targets": [target], "inputs": [target, reference]}
    ]


def test_eddy_recovers_acquired_synb0_row_when_dwi_metadata_is_missing(tmp_path, monkeypatch):
    img, _ = _image(tmp_path, "gibbs_dwi", "j-")
    bval = tmp_path / "gradcheck.bval"
    bvec = tmp_path / "gradcheck.bvec"
    bval.write_text("0 1000\n")
    bvec.write_text("0 0\n0 1\n0 0\n")
    dwi = DWIFile({}, img, None, bval, bvec)
    base = tmp_path / "topup_group0"
    datain = tmp_path / "topup_group0_topup_datain.txt"
    datain.write_text("0 -1 0 0.071\n0 -1 0 0\n")
    corrected = tmp_path / "corrected.nii.gz"
    monkeypatch.setattr(fsl, "_check_eddy_supports_nthr", lambda _: False)

    def fake_eddy(command, **kwargs):
        assert "--topup=" in command
        corrected.touch()
        (tmp_path / "corrected.eddy_rotated_bvecs").write_text(bvec.read_text())

    monkeypatch.setattr(fsl, "run_cmd", fake_eddy)
    fsl.eddy(dwi, corrected, mask=img, topup_base=str(base), cuda=False)
    support = tmp_path / "eddy_support"
    assert list(map(float, (support / "gibbs_dwi_synb0_acqp.txt").read_text().split())) == [0, -1, 0, 0.071]
    assert (support / "gibbs_dwi_synb0_index.txt").read_text() == "1\n1\n"

    datain.write_text("0 -1 0 0.071\n0 1 0 0.071\n")
    with pytest.raises(RuntimeError, match="Check PhaseEncodingDirection"):
        fsl.eddy(dwi, corrected, mask=img, topup_base=str(base), cuda=False, force=True)


@pytest.mark.parametrize("restore_saved_cache", [False, True])
def test_eddy_reuses_cache_with_current_topup_before_mask_generation(
    tmp_path, monkeypatch, restore_saved_cache
):
    import logging
    import os

    from qmri_neuropipe.core.config import PipelineConfig
    from qmri_neuropipe.lib.dmri.eddy import EddyCorrectionStep
    from qmri_neuropipe.utils.execution_engine import ExecutionEngine
    from qmri_neuropipe.workflows.pipelines.integrated_preprocessing_workflow import (
        PreprocessingWorkflow,
    )

    img, sidecar = _image(tmp_path, "sub-01_dwi", "j")
    bval = tmp_path / "input.bval"
    bvec = tmp_path / "input.bvec"
    bval.write_text("0 1000\n")
    bvec.write_text("0 1\n0 0\n0 0\n")
    dwi = DWIFile({"sub": "01", "suffix": "dwi"}, img, sidecar, bval, bvec)
    base = tmp_path / "topup_group0"
    field = tmp_path / "topup_group0_fieldcoef.nii.gz"
    field.touch()
    (tmp_path / "topup_group0_movpar.txt").touch()
    config = PipelineConfig(bids_dir=tmp_path, output_dir=tmp_path)
    step = EddyCorrectionStep(config, logging.getLogger(__name__), None, method="eddy")
    work_dir = tmp_path / "work"
    output_dir = tmp_path / "derivatives"
    cache_root = output_dir / "intermediate" if restore_saved_cache else work_dir
    folder = step.get_step_output_dir(cache_root)
    corrected, _ = _image(folder, "sub-01_desc-eddycorrected_dwi", "j")
    (folder / "sub-01_desc-eddycorrected_dwi.bvec").write_text(bvec.read_text())
    (folder / "sub-01_desc-eddycorrected_dwi.eddy_rotated_bvecs").write_text(bvec.read_text())

    def unexpected(*args, **kwargs):
        pytest.fail("Eddy or mask generation ran despite a complete cache")

    monkeypatch.setattr(step, "check_output_validity", lambda _: True)
    monkeypatch.setattr(fsl, "eddy", unexpected)
    monkeypatch.setattr(fsl, "bet", unexpected)
    if restore_saved_cache:
        workflow = PreprocessingWorkflow(config, logging.getLogger(__name__), None)
        assert not work_dir.exists()
        workflow.recover_intermediates(work_dir, output_dir)

    restored = work_dir / corrected.relative_to(cache_root)
    assert restored.stat().st_mtime_ns == corrected.stat().st_mtime_ns

    downstream_inputs = []

    def next_step(context, **kwargs):
        downstream_inputs.append(context["current_image"].img)
        return context

    context = {"dwi_files": [dwi], "topup_map": {img: str(base)}, "masks": [img]}
    result = ExecutionEngine(config, step.logger).execute_steps(
        [step, next_step], context, work_dir
    )
    assert downstream_inputs == [restored]
    assert result["preprocessed_dwis"][0].img == restored

    newer = restored.stat().st_mtime_ns + 1_000_000_000
    os.utime(field, ns=(newer, newer))
    assert "fieldcoef" in fsl.eddy_cache_issue(dwi, restored, topup_base=base)
