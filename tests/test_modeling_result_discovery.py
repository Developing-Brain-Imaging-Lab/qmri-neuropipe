from pathlib import Path
from types import SimpleNamespace

from qmri_neuropipe.lib.dmri.fitting import (
    FWDTIFittingStep,
    MAPMRIFittingStep,
    NODDIFittingStep,
    collect_model_derivatives,
)
from qmri_neuropipe.workflows.pipelines.integrated_modeling_workflow import (
    ModelingWorkflow,
)


def _touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"nifti")
    return path


def test_collect_model_derivatives_preserves_compound_metric_names(tmp_path):
    model_dir = tmp_path / "mapmri"
    ng_par = _touch(model_dir / "sub-01_model-MAPMRI_NG_PAR.nii.gz")
    ng_perp = _touch(model_dir / "sub-01_model-MAPMRI_NG_PERP.nii.gz")

    assert collect_model_derivatives(model_dir, "MAPMRI") == {
        "NG_PAR": ng_par,
        "NG_PERP": ng_perp,
    }


def test_cached_results_include_every_noddi_and_mapmri_derivative(tmp_path):
    noddi_dir = tmp_path / "NODDI"
    expected_noddi = {
        metric: _touch(noddi_dir / f"sub-01_model-NODDI_{metric}.nii.gz")
        for metric in ("ODI", "ICVF", "EXVF", "FISO")
    }
    mapmri_dir = tmp_path / "mapmri"
    expected_mapmri = {
        metric: _touch(mapmri_dir / f"sub-01_model-MAPMRI_{metric}.nii.gz")
        for metric in (
            "RTOP", "RTAP", "RTPP", "QIV", "MSD", "NG",
            "NG_PAR", "NG_PERP", "PEAKS",
        )
    }
    sandi_dir = tmp_path / "sandi"
    expected_sandi = {
        metric: _touch(sandi_dir / f"sub-01_model-SANDI_{metric}.nii.gz")
        for metric in ("fsoma", "fneurite", "fextra", "Rsoma", "d_in", "d_ec")
    }
    dmipy_dir = tmp_path / "dmipy-ball"
    dmipy_md = _touch(dmipy_dir / "sub-01_model-Ball_MD.nii.gz")

    context = {}
    workflow = object.__new__(ModelingWorkflow)
    dwi = SimpleNamespace(entities={"sub": "01"})
    workflow._populate_modeling_results_from_cache([dwi], tmp_path, context)

    assert context["modeling_results"]["NODDI"] == expected_noddi
    assert context["modeling_results"]["MAPMRI"] == expected_mapmri
    assert context["modeling_results"]["SANDI"] == expected_sandi
    assert context["modeling_results"]["dmipy:ball"] == {"MD": dmipy_md}


def test_pipeline_cache_requires_all_outputs_for_each_enabled_model(tmp_path):
    workflow = object.__new__(ModelingWorkflow)
    noddi = object.__new__(NODDIFittingStep)
    noddi.kwargs = {}
    mapmri = object.__new__(MAPMRIFittingStep)
    mapmri.kwargs = {"metrics": ["rtop", "ng_parallel"]}
    workflow.steps = [noddi, mapmri]
    dwi = SimpleNamespace(entities={"sub": "01"})

    for metric in ("ODI", "ICVF", "FISO"):
        _touch(tmp_path / "NODDI" / f"sub-01_model-NODDI_{metric}.nii.gz")
    _touch(tmp_path / "mapmri" / "sub-01_model-MAPMRI_RTOP.nii.gz")

    assert not workflow._check_all_outputs_exist([dwi], tmp_path)

    _touch(tmp_path / "mapmri" / "sub-01_model-MAPMRI_NG_PAR.nii.gz")
    assert workflow._check_all_outputs_exist([dwi], tmp_path)


def test_pipeline_cache_requires_outputs_for_each_run(tmp_path):
    workflow = object.__new__(ModelingWorkflow)
    workflow.steps = [object.__new__(NODDIFittingStep)]
    runs = [
        SimpleNamespace(entities={"sub": "01", "run": run})
        for run in ("01", "02")
    ]
    for metric in ("ODI", "ICVF", "FISO"):
        _touch(tmp_path / "NODDI" / f"sub-01_run-01_model-NODDI_{metric}.nii.gz")

    assert workflow._check_all_outputs_exist(runs[:1], tmp_path)
    assert not workflow._check_all_outputs_exist(runs, tmp_path)


def test_fwe_dti_partial_cache_does_not_skip_refit(tmp_path):
    step = object.__new__(FWDTIFittingStep)
    step.config = {}
    dwi = SimpleNamespace(entities={"sub": "01", "run": "02"})
    fa = _touch(tmp_path / "FWE_DTI" / "sub-01_run-02_model-FWDTI_FA.nii.gz")
    fa.write_bytes(b"0" * 200)

    assert not step.should_skip({"current_image": dwi}, tmp_path)

    (fa.parent / "sub-01_run-02_model-FWDTI_F.nii.gz").write_bytes(b"0" * 200)
    assert step.should_skip({"current_image": dwi}, tmp_path)


def test_analysis_discovers_existing_sandi_for_current_run(tmp_path):
    from qmri_neuropipe.lib.dmri.normalization import NormalizationStep

    sandi = tmp_path / "SANDI"
    current = _touch(sandi / "sub-01_run-01_model-sandi_d_in.nii.gz")
    _touch(sandi / "sub-01_run-02_model-sandi_d_in.nii.gz")
    fa = _touch(tmp_path / "DTI" / "sub-01_run-01_model-DTI_FA.nii.gz")
    context = {"modeling_results": {"DTI": {"FA": fa}}}
    dwi = SimpleNamespace(entities={"sub": "01", "run": "01"})

    ModelingWorkflow.discover_cached_metrics([dwi], tmp_path, context)
    assert context["modeling_results"] == {"DTI": {"FA": fa}, "SANDI": {"d_in": current}}

    step = object.__new__(NormalizationStep)
    step.space_entity = "Study"
    name = step._normalized_metric_path(current, "SANDI", tmp_path).name
    assert "space-Study" in name
    assert name.endswith("_d_in.nii.gz")
