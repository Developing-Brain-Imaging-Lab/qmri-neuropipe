"""Moved to :mod:`qmri_neuropipe.hpc.condor.push_package_and_submit_qneuro`; kept for old imports and ``python -m``."""

import importlib
import runpy
import sys

_TARGET = "qmri_neuropipe.hpc.condor.push_package_and_submit_qneuro"

if __name__ == "__main__":
    runpy.run_module(_TARGET, run_name="__main__", alter_sys=True)
else:
    # Importers get the real module (same object, same __file__), not a copy.
    sys.modules[__name__] = importlib.import_module(_TARGET)
