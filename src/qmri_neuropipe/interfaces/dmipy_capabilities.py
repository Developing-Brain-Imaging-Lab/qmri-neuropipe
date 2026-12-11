"""Moved to :mod:`qmri_neuropipe.interfaces.dmipy.capabilities`; kept so old imports keep working."""

import importlib
import sys

# Importers get the real module (same object), so patches and isinstance checks still apply.
sys.modules[__name__] = importlib.import_module("qmri_neuropipe.interfaces.dmipy.capabilities")
