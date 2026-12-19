"""PyAFQ wrapper passes pipeline options through to ParticipantAFQ (pyAFQ mocked)."""

import sys
import types

import pytest

from qmri_neuropipe.interfaces import pyafq


@pytest.fixture
def fake_afq(monkeypatch):
    created = []

    class ParticipantAFQ:
        def __init__(self, dwi_data_file, bval_file, bvec_file, t1_file, output_dir, **kwargs):
            self.args = dict(dwi=dwi_data_file, t1=t1_file, out=output_dir, **kwargs)
            self.exports = []
            created.append(self)

        def export(self, name):
            self.exports.append(name)

    class ImageFile:
        def __init__(self, path=None):
            self.path = path

    modules = {
        "AFQ": types.ModuleType("AFQ"),
        "AFQ.api": types.ModuleType("AFQ.api"),
        "AFQ.api.participant": types.SimpleNamespace(ParticipantAFQ=ParticipantAFQ),
        "AFQ.api.bundle_dict": types.SimpleNamespace(baby_bd=lambda: "BABY_BUNDLES"),
        "AFQ.definitions": types.ModuleType("AFQ.definitions"),
        "AFQ.definitions.image": types.SimpleNamespace(ImageFile=ImageFile),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["AFQ"].definitions = sys.modules["AFQ.definitions"]
    sys.modules["AFQ.definitions"].image = sys.modules["AFQ.definitions.image"]
    sys.modules["AFQ"].api = sys.modules["AFQ.api"]
    sys.modules["AFQ.api"].bundle_dict = sys.modules["AFQ.api.bundle_dict"]
    return created


def test_run_afq_maps_options(tmp_path, fake_afq):
    out = pyafq.run_afq(
        "dwi.nii.gz", "dwi.bval", "dwi.bvec", tmp_path / "afq",
        brain_mask="mask.nii.gz", profile="baby", tractography_method="deterministic",
        segmentation_params={"nb_points": 100}, cleaning_params={"distance_threshold": 3},
        n_cpus=4, t1_file="t1.nii.gz", exports=["bundles", "profiles"], odf_model="DTI",
    )
    assert out == tmp_path / "afq" and out.is_dir()
    (afq,) = fake_afq
    args = afq.args
    assert args["t1"] == "t1.nii.gz"
    assert args["tracking_params"] == {"directions": "det"}
    assert args["segmentation_params"] == {"nb_points": 100, "cleaning_params": {"distance_threshold": 3}}
    assert args["brain_mask_definition"].path == "mask.nii.gz"
    assert args["bundle_info"] == "BABY_BUNDLES"
    assert args["reg_template_spec"] == "pediatric"
    assert args["numba_n_threads"] == 4
    assert args["odf_model"] == "DTI"
    assert afq.exports == ["bundles", "profiles"]


def test_explicit_pyafq_kwargs_win(tmp_path, fake_afq):
    pyafq.run_afq(
        "d", "b", "v", tmp_path, profile="baby", t1_file="t1",
        tracking_params={"directions": "prob", "n_seeds": 2}, bundle_info="MINE",
        reg_template_spec="mni_T2",
    )
    args = fake_afq[0].args
    assert args["tracking_params"] == {"directions": "prob", "n_seeds": 2}
    assert args["bundle_info"] == "MINE"
    assert args["reg_template_spec"] == "mni_T2"
    assert fake_afq[0].exports == ["bundles"]


def test_pyafq3_requires_t1(tmp_path, fake_afq):
    with pytest.raises(ValueError, match="T1w"):
        pyafq.run_afq("d", "b", "v", tmp_path)


def test_unknown_tractography_method_is_rejected(tmp_path, fake_afq):
    with pytest.raises(ValueError, match="tractography_method"):
        pyafq.run_afq("d", "b", "v", tmp_path, t1_file="t1", tractography_method="ifod2")


def test_overwrite_clears_previous_outputs(tmp_path, fake_afq):
    out = tmp_path / "afq"
    out.mkdir()
    (out / "old.trk").write_text("x")
    pyafq.run_afq("d", "b", "v", out, t1_file="t1", overwrite=True)
    assert not (out / "old.trk").exists()


def test_step_passes_coregistered_t1(tmp_path, monkeypatch):
    from qmri_neuropipe.lib.dmri.tractography import PyAFQStep

    seen = {}
    monkeypatch.setattr(pyafq, "run_afq", lambda **kw: seen.update(kw) or kw["output_dir"])
    dwi = types.SimpleNamespace(img=tmp_path / "dwi.nii.gz", bval="b", bvec="v")
    context = {"current_image": dwi, "preprocessed_anat_coreg": tmp_path / "t1_coreg.nii.gz",
               "preprocessed_t1w": tmp_path / "t1.nii.gz"}
    step = PyAFQStep({"n_cpus": 2}, None, None, profile="baby", exports=["profiles"])
    step.run(context, output_dir=tmp_path)
    assert seen["t1_file"] == tmp_path / "t1_coreg.nii.gz"
    assert seen["profile"] == "baby" and seen["n_cpus"] == 2 and seen["exports"] == ["profiles"]
    assert context["segmentations"]["PyAFQ"] == tmp_path / "PyAFQ"
