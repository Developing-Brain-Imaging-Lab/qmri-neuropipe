"""The HTCondor helpers moved to qmri_neuropipe.hpc.condor; the old paths still work."""

import subprocess
import sys

import pytest

MODULES = ("qneuro_condor", "run_qneuro_condor", "package_and_submit_qneuro", "push_package_and_submit_qneuro")


@pytest.mark.parametrize("name", MODULES)
def test_old_import_path_gives_the_new_module(name):
    import importlib

    old = importlib.import_module(f"qmri_neuropipe.examples.condor.{name}")
    new = importlib.import_module(f"qmri_neuropipe.hpc.condor.{name}")
    assert old is new


def test_old_from_import_and_python_m_still_work():
    from qmri_neuropipe.examples.condor import qneuro_condor
    from qmri_neuropipe.hpc.condor import qneuro_condor as moved

    assert qneuro_condor is moved
    result = subprocess.run([sys.executable, "-m", "qmri_neuropipe.examples.condor.qneuro_condor", "--help"],
                            capture_output=True, text=True, check=False)
    assert result.returncode == 0 and "submit-staged" in result.stdout
