# Configuration file for the Sphinx documentation builder.
import os
import sys
# Point to the source code (assuming this directory is moved to repo/docs)
sys.path.insert(0, os.path.abspath('../src'))

from qmri_neuropipe import __version__

# Mock heavy dependencies to avoid installation on RTD
autodoc_mock_imports = [
    'ants', 
    'antspyx',
    'dipy', 
    'dmipy_fit',
    'nibabel', 
    'numpy', 
    'scipy', 
    'pandas', 
    'matplotlib', 
    'rich', 
    'typer', 
    'pydantic',
    'yaml',
    'jinja2' 
]

# -- Project information -----------------------------------------------------
project = 'qmri-neuropipe'
copyright = '2025, Developing Brain Imaging Lab'
author = 'Developing Brain Imaging Lab'
release = __version__

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',    # Support Google-style docstrings
    'sphinx.ext.viewcode',    # Add links to highlighted source code
    'sphinx.ext.todo',
    'myst_parser',            # Support Markdown files
]

# Document dataclass fields once (from the Attributes section), not twice.
napoleon_use_ivar = True

# Give Markdown headings GitHub-style anchors so in-page "#7-..." links resolve.
myst_heading_anchors = 4

templates_path = ['_templates']
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']

# -- Options for HTML output -------------------------------------------------
html_theme = 'sphinx_rtd_theme'
html_logo = '_static/qneuro_logo.svg'
html_favicon = '_static/favicon.ico'
html_static_path = [p for p in ['_static'] if os.path.isdir(os.path.join(os.path.dirname(__file__), p))]
