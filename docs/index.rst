Welcome to qmri-neuropipe's documentation!
============================================

`qmri-neuropipe` is a BIDS-native processing pipeline for quantitative MRI:
diffusion MRI (dMRI), relaxometry (DESPOT/mcDESPOT), anatomical and functional
data.

New users: start with :doc:`GETTING_STARTED`.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   GETTING_STARTED
   installation
   data_organization
   usage
   CLI_USAGE_GUIDE
   workbench
   reproducibility
   real_subject_check

.. toctree::
   :maxdepth: 2
   :caption: Workflows

   workflows/anatomical
   workflows/diffusion
   workflows/relaxometry
   workflows/fmri
   registration
   workflows/tractography
   models/tractseg
   workflows/tract_extraction
   workflows/tractometry
   analysis
   study_tracker

.. toctree::
   :maxdepth: 2
   :caption: Diffusion models

   modeling
   models/dti
   models/fwe_dti
   models/dki
   models/noddi
   models/nexi
   models/mapmri
   models/sandi
   models/csd
   models/pyafq
   dmipy2
   dmipy2_migration

.. toctree::
   :maxdepth: 2
   :caption: Reference

   configuration_reference
   options_reference
   tool_reference
   source/user_guide/cli_tools
   source/user_guide/advanced_usage
   QMRI_NEUROPIPE_SOP_SOURCE
   MIGRATION_GUIDE
   changelog

.. toctree::
   :maxdepth: 2
   :caption: API

   modules/core
   modules/interfaces
   modules/lib
   modules/workflows

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
