from qmri_neuropipe.core.types import DWIFile
from qmri_neuropipe.utils.execution_engine import ExecutionEngine


def test_intermediate_copy_failure_preserves_one_output_per_input(tmp_path, monkeypatch):
    inputs = [
        DWIFile(img=tmp_path / f"run-{run}_dwi.nii.gz", entities={"run": run})
        for run in ("1", "2")
    ]
    outputs = [
        DWIFile(img=tmp_path / f"run-{run}_desc-corrected_dwi.nii.gz", entities={"run": run})
        for run in ("1", "2")
    ]
    masks = [tmp_path / f"run-{run}_mask.nii.gz" for run in ("1", "2")]

    def correct(context, **kwargs):
        index = inputs.index(context["current_image"])
        return {"current_image": outputs[index], "current_mask": masks[index]}

    def copy_intermediate(output_dir, context, result):
        if result["current_image"] == outputs[0]:
            raise PermissionError("shared output directory is read-only")

    engine = ExecutionEngine(config={"save_intermediates": True}, logger=None)
    monkeypatch.setattr(engine, "_save_image_intermediate", copy_intermediate)

    result = engine.execute_steps([correct], {"dwi_files": inputs}, tmp_path)

    assert result["preprocessed_dwis"] == outputs
    assert [mask.img for mask in result["preprocessed_masks"]] == masks
