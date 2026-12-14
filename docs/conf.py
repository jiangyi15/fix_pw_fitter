"""Sphinx configuration for the Markdown documentation in ``docs/``.

The sources are the SAME ``.md`` files the repository has always used: MyST
parses GitHub-flavoured Markdown directly, so there is no RST copy to drift.
``docs/index.md`` is the landing page and carries the ``{toctree}``; the
design/implementation map lives in ``docs/README.md`` (guides/ vs design/).

Build::

    pip install -e .[docs]
    sphinx-build -b html docs docs/_build      # or: make -C docs html
"""

import re
import sys
from pathlib import Path

_DOCS = Path(__file__).resolve().parent
_ROOT = _DOCS.parent
sys.path.insert(0, str(_DOCS / "_ext"))

# The version has ONE source (`src/tabpwa/_version.py`); read it as text
# rather than importing the package (Sphinx must not need the native kernels).
_text = (_ROOT / "src" / "tabpwa" / "_version.py").read_text()
_match = re.search(r'__version__\s*=\s*"([^"]+)"', _text)
if _match is None:                              # pragma: no cover - config guard
    raise RuntimeError("docs/conf.py: cannot read __version__ from "
                       "src/tabpwa/_version.py")
version = release = _match.group(1)

project = "tabpwa"
copyright = "tabpwa contributors"
author = "tabpwa contributors"

extensions = [
    "myst_parser",
    "model_index",                  # docs/_ext: models from the registries
    "sphinx.ext.mathjax",
    # API pages are a later pass: enabling autodoc/autosummary needs `.rst`
    # stubs (source_suffix) and the optional backends mocked.  No intersphinx:
    # the docstring :class:/:func: roles have no Python-domain targets (they
    # render as plain code spans), and intersphinx would make the build (and a
    # `-W` gate) depend on network access.
]

source_suffix = {".md": "myst"}
master_doc = "index"                # docs/index.md: landing + toctree
exclude_patterns = ["_build"]

myst_enable_extensions = [
    "dollarmath",
    "amsmath",
    "colon_fence",
    "deflist",
    "fieldlist",
    "tasklist",
]
myst_heading_anchors = 3            # stable anchors for cross-page links

# The docs' code fences are ILLUSTRATIVE (C/JSON snippets with `...` and
# `<placeholder>` tokens), so Pygments falls back to plain text; that fallback
# is expected, not a documentation defect.
suppress_warnings = ["misc.highlighting_failure"]

html_theme = "furo"
html_title = "tabpwa"
nitpicky = False
