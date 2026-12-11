import json
from pathlib import Path

import nibabel as nib
import numpy as np

from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.io.dmri.bids import (
    build_acqp_index,
    fsl_phase_encoding_direction_to_vector,
    infer_fsl_phase_encoding_direction,
    phase_encoding_transform_matrix,
    transform_acqparams_file,
    transform_phase_encoding_direction,
)
from qmri_neuropipe.lib.dmri.reorient import (
    DMRIReorientStep,
    normalize_target_orientation,
)


def test_phase_encoding_direction_follows_axis_permutation():
    source_affine = np.eye(4)
    target_affine = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    assert transform_phase_encoding_direction("i", source_affine, target_affine) == "j-"
    assert transform_phase_encoding_direction("j-", source_affine, target_affine) == "i-"


def test_reorient_step_honors_explicit_orientation_and_rotates_bvecs(tmp_path: Path):
    source_path = tmp_path / "source_dwi.nii.gz"
    source_json = tmp_path / "source_dwi.json"
    source_bval = tmp_path / "source_dwi.bval"
    source_bvec = tmp_path / "source_dwi.bvec"
    source_affine = np.array(
        [
            [0.0, 0.0, 2.0, -4.0],
            [2.0, 0.0, 0.0, -2.0],
            [0.0, 2.0, 0.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 2)), source_affine), source_path)
    source_json.write_text('{"PhaseEncodingDirection": "i"}\n')
    source_bval.write_text("0 1000\n")
    source_bvec.write_text("1 0\n0 1\n0 0\n")
    source = DWIFile(
        img=source_path,
        json=source_json,
        bval=source_bval,
        bvec=source_bvec,
        entities={"suffix": "dwi"},
    )
    step = DMRIReorientStep({}, target_orientation="LAS")

    result = step.run(source, tmp_path / "output")

    result_image = nib.load(result.img)
    assert "".join(nib.aff2axcodes(result_image.affine)) == "LAS"
    transform = phase_encoding_transform_matrix(source_affine, result_image.affine)
    np.testing.assert_allclose(np.loadtxt(result.bvec), transform @ np.loadtxt(source_bvec))


def test_reorientation_rejects_invalid_or_repeated_axes():
    for value in ("RA", "XYZ", "RRS"):
        with np.testing.assert_raises_regex(Exception, "orientation|axis code"):
            normalize_target_orientation(value)


def test_phase_encoding_direction_follows_axis_flip():
    source_affine = np.eye(4)
    target_affine = np.diag([-1.0, 1.0, 1.0, 1.0])

    assert transform_phase_encoding_direction("i", source_affine, target_affine) == "i-"
    assert transform_phase_encoding_direction("j", source_affine, target_affine) == "j"


def test_acqparams_rows_follow_reorientation(tmp_path: Path):
    source_affine = np.eye(4)
    target_affine = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    source = tmp_path / "acqparams.txt"
    destination = tmp_path / "reoriented_acqparams.txt"
    source.write_text("1 0 0 0.050000\n0 -1 0 0.075000\n", encoding="utf-8")

    transform_acqparams_file(
        source,
        destination,
        phase_encoding_transform_matrix(source_affine, target_affine),
    )

    assert destination.read_text() == "0 -1 0 0.050000\n-1 0 0 0.075000\n"


def test_fsl_acqparams_prefers_in_plane_dir_entity_for_through_plane_json(tmp_path: Path):
    dwi = tmp_path / "sub-01_dir-AP_dwi.nii.gz"
    sidecar = tmp_path / "sub-01_dir-AP_dwi.json"
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 2)), np.eye(4)), dwi)
    sidecar.write_text('{"PhaseEncodingDirection": "k", "TotalReadoutTime": 0.08}\n', encoding="utf-8")

    assert infer_fsl_phase_encoding_direction(json_path=sidecar, entities={"dir": "AP"}) == "j"

    acqp, index = build_acqp_index(sidecar, dwi, entities={"dir": "AP"}, support_dir=tmp_path)

    assert acqp is not None
    assert index is not None
    assert acqp.read_text() == "0 1 0 0.080000\n"
    assert index.read_text() == "1\n1\n"


def test_fsl_acqparams_rejects_through_plane_phase_encoding():
    try:
        fsl_phase_encoding_direction_to_vector("k")
    except ValueError as exc:
        assert "third phase-encoding vector component to be zero" in str(exc)
    else:
        raise AssertionError("Expected through-plane FSL acqparams direction to fail")


def test_reorient_step_updates_sidecar_and_pipeline_context(tmp_path: Path):
    source_affine = np.eye(4)
    target_affine = np.array(
        [
            [0.0, -1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    source_img = tmp_path / "source.nii.gz"
    target_img = tmp_path / "target.nii.gz"
    source_json = tmp_path / "source.json"
    target_json = tmp_path / "target.json"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2)), source_affine), source_img)
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2)), target_affine), target_img)
    source_json.write_text('{"PhaseEncodingDirection": "i"}\n', encoding="utf-8")
    target_json.write_text("{}\n", encoding="utf-8")

    source = DWIFile(img=source_img, json=source_json, entities={})
    target = DWIFile(img=target_img, json=target_json, entities={})
    step = DMRIReorientStep(config={})
    step._update_output_phase_encoding(source, target)

    assert json.loads(target_json.read_text())["PhaseEncodingDirection"] == "j-"

    acqparams = tmp_path / "original_acqparams.txt"
    acqparams.write_text("1 0 0 0.050000\n", encoding="utf-8")
    context = {
        "acqp": acqparams,
        "merged_acqp": acqparams,
        "topup_groups": [{"acqp": acqparams}],
        "merge_source_info": [{"phase_encoding_direction": "i"}],
    }
    output_dir = tmp_path / "reorient"
    output_dir.mkdir()
    step._update_context_phase_encoding(context, [target], output_dir)

    expected_acqparams = output_dir / "acqparams.txt"
    assert context["acqp"] == expected_acqparams
    assert context["merged_acqp"] == expected_acqparams
    assert context["topup_groups"][0]["acqp"] == expected_acqparams
    assert expected_acqparams.read_text() == "0 -1 0 0.050000\n"
    assert context["merge_source_info"][0]["phase_encoding_direction"] == "j-"


def test_reorient_step_updates_slice_axis_for_slice_to_volume_correction(
    tmp_path: Path,
):
    source_affine = np.eye(4)
    # Target voxel axes correspond to source k, i, j respectively.
    target_affine = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    source_img = tmp_path / "source.nii.gz"
    target_img = tmp_path / "target.nii.gz"
    source_json = tmp_path / "source.json"
    target_json = tmp_path / "target.json"
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 2)), source_affine), source_img)
    nib.save(nib.Nifti1Image(np.zeros((4, 2, 3, 2)), target_affine), target_img)
    source_json.write_text(
        json.dumps(
            {
                "PhaseEncodingDirection": "i-",
                "SliceEncodingDirection": "k",
                "SliceTiming": [0.0, 0.1, 0.2, 0.3],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    target_json.write_text("{}\n", encoding="utf-8")
    source = DWIFile(img=source_img, json=source_json, entities={})
    target = DWIFile(img=target_img, json=target_json, entities={})
    step = DMRIReorientStep(config={})

    step._update_output_phase_encoding(source, target)

    payload = json.loads(target_json.read_text())
    assert payload["PhaseEncodingDirection"] == "j-"
    assert payload["SliceEncodingDirection"] == "i"
    assert payload["SliceTiming"] == [0.0, 0.1, 0.2, 0.3]


def test_reorient_step_infers_unique_slice_axis_from_slice_timing(tmp_path: Path):
    source_img = tmp_path / "source.nii.gz"
    target_img = tmp_path / "target.nii.gz"
    source_json = tmp_path / "source.json"
    target_json = tmp_path / "target.json"
    target_affine = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 2)), np.eye(4)), source_img)
    nib.save(nib.Nifti1Image(np.zeros((4, 2, 3, 2)), target_affine), target_img)
    source_json.write_text(
        '{"PhaseEncodingDirection": "i", "SliceTiming": [0, 1, 2, 3]}\n',
        encoding="utf-8",
    )
    target_json.write_text("{}\n", encoding="utf-8")
    source = DWIFile(img=source_img, json=source_json, entities={})
    target = DWIFile(img=target_img, json=target_json, entities={})
    step = DMRIReorientStep(config={})

    step._update_output_phase_encoding(source, target)

    assert json.loads(target_json.read_text())["SliceEncodingDirection"] == "i"


def test_acqparams_resolve_phase_encoding_axis_with_matching_dir_label(tmp_path):
    dwi = tmp_path / "sub-01_dir-PA_dwi.nii.gz"
    sidecar = tmp_path / "sub-01_dir-PA_dwi.json"
    nib.save(nib.Nifti1Image(np.zeros((2, 3, 4, 2)), np.eye(4)), dwi)
    sidecar.write_text(json.dumps({"PhaseEncodingAxis": "j", "TotalReadoutTime": 0.072}))

    assert build_acqp_index(sidecar, dwi, support_dir=tmp_path) == (None, None)
    assert infer_fsl_phase_encoding_direction(json_path=sidecar, entities={"dir": "LR"}) is None
    acqp, index = build_acqp_index(sidecar, dwi, entities={"dir": "PA"}, support_dir=tmp_path)
    assert acqp.read_text() == "0 -1 0 0.072000\n"
    assert index.read_text() == "1\n1\n"


def test_signed_phase_encoding_axis_and_explicit_direction_precedence(tmp_path):
    sidecar = tmp_path / "dwi.json"
    sidecar.write_text(json.dumps({"PhaseEncodingAxis": "j-"}))
    assert infer_fsl_phase_encoding_direction(json_path=sidecar) == "j-"
    sidecar.write_text(json.dumps({"PhaseEncodingAxis": "j-", "PhaseEncodingDirection": "i"}))
    assert infer_fsl_phase_encoding_direction(json_path=sidecar) == "i"


def test_reorient_rebuilds_cached_image_with_missing_bvals_after_filtering(tmp_path):
    img = tmp_path / "sub-01_dwi.nii.gz"
    bval = tmp_path / "sub-01_dwi.bval"
    bvec = tmp_path / "sub-01_dwi.bvec"
    dwi = DWIFile({"sub": "01", "suffix": "dwi"}, img, bval=bval, bvec=bvec)
    step = DMRIReorientStep({"skip_existing": True})
    work = tmp_path / "work"
    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 3)), np.eye(4)), img)
    bval.write_text("0 1000 1000\n")
    bvec.write_text("0 1 0\n0 0 1\n0 0 0\n")
    original = step.run(dwi, work)
    original.bval.unlink()

    nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 2)), np.eye(4)), img)
    bval.write_text("0 1000\n")
    bvec.write_text("0 1\n0 0\n0 0\n")
    result = step.run(dwi, work)
    assert nib.load(result.img).shape == (2, 2, 2, 2)
    np.testing.assert_array_equal(np.loadtxt(result.bval), [0, 1000])
    assert np.loadtxt(result.bvec).shape == (3, 2)
