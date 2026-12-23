"""Shared Sphinx settings for the two editions."""

import os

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
]
myst_enable_extensions = ["dollarmath"]
myst_heading_anchors = 3
autodoc_typehints = "none"
autodoc_member_order = "bysource"
templates_path = ["_templates"]
html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "github_url": "https://github.com/fengshun124/pyAFS",
    "navbar_end": ["language-switch", "theme-switcher", "navbar-icon-links"],
    "show_toc_level": 2,
}
html_title = "pyAFS"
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
