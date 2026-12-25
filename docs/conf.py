"""Shared Sphinx settings for the two editions."""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))


def link_gallery(app, docname, source):
    """Link tracked scripts on GitHub and their rendered examples in Sphinx."""
    prefix = "../" * docname.count("/")
    source[0] = source[0].replace("](../gallery/)", "](examples/index.rst)")
    source[0] = re.sub(
        rf"\]\({re.escape(prefix)}\.\./gallery/(plot_\w+)\.py\)",
        rf"]({prefix}examples/\1.rst)",
        source[0],
    )


def setup(app):
    app.connect("source-read", link_gallery)


project = "pyAFS"
author = "Yifan Wang"
os.environ["MPLBACKEND"] = "Agg"
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx_gallery.gen_gallery",
    "zh_docs",
]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3
autodoc_typehints = "none"
autodoc_member_order = "bysource"
templates_path = ["_templates"]
html_theme = "pydata_sphinx_theme"
html_sidebars = {"**": ["guide-nav.html"]}
html_theme_options = {
    "navbar_center": ["search-field"],
    "navbar_persistent": [],
    "github_url": "https://github.com/fengshun124/pyAFS",
    "navbar_end": ["language-switch", "theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
}
html_title = "pyAFS"
html_show_sourcelink = False
html_static_path = ["_static"]
html_css_files = ["pyafs.css"]
sphinx_gallery_conf = {
    "examples_dirs": "../gallery",
    "gallery_dirs": "examples",
    "abort_on_example_error": True,
    "show_signature": False,
    "download_all_examples": False,
    "filename_pattern": r"plot_",
}
