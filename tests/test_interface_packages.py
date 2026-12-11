"""interfaces/dipy.py and interfaces/dmipy*.py became packages; old import paths still work."""

import ast
import importlib
from pathlib import Path

import pytest

DMIPY_MODULES = ("backend", "capabilities", "derivatives", "generic", "jax_gnl", "jax_initialization",
                 "manifest", "microglia", "models", "sandi_jax")


@pytest.mark.parametrize("name", DMIPY_MODULES)
def test_old_dmipy_module_paths_are_the_new_modules(name):
    old = importlib.import_module(f"qmri_neuropipe.interfaces.dmipy_{name}")
    new = importlib.import_module(f"qmri_neuropipe.interfaces.dmipy.{name}")
    assert old is new


def test_dmipy_package_keeps_the_former_module_names():
    from qmri_neuropipe.interfaces import dmipy

    tree = ast.parse(Path(dmipy.fitting.__file__).read_text())
    defined = [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))]
    assert defined and all(getattr(dmipy, name) is getattr(dmipy.fitting, name) for name in defined)
    assert dmipy.DmipyRuntime is importlib.import_module("qmri_neuropipe.interfaces.dmipy.backend").DmipyRuntime


def test_dipy_package_keeps_the_former_module_names():
    from qmri_neuropipe.interfaces import dipy

    for name in ("fit_dti", "fit_dki", "fit_mapmri", "fit_fwe_dti", "patch2self", "mppca", "nlmeans",
                 "gibbs_unring", "synb0_estimation", "_parallel_fit_driver", "_fit_model_params_with_voxel_fallback",
                 "_normalize_dki_fit_method", "_mapmri_peaks_from_fit", "_MAPMRI_METRIC_ALIASES", "_execute_gnl_fit",
                 "_load_timings", "_tensor_matrices_to_fsl_components"):
        assert hasattr(dipy, name), name
    # One logger name for the package, as before the split.
    assert {importlib.import_module(f"qmri_neuropipe.interfaces.dipy.{m}").logger.name
            for m in ("dti", "dki", "mapmri", "parallel", "gnl")} == {"qmri_neuropipe.interfaces.dipy"}
