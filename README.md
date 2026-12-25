# pyAFS: continuum fitting for échelle spectra

[![English documentation](https://img.shields.io/badge/docs-English-0072B2)](https://fengshun124.github.io/pyAFS/)
[![简体中文文档](https://img.shields.io/badge/docs-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0072B2)](https://fengshun124.github.io/pyAFS/zh-cn/)
[![Documentation build and deployment](https://github.com/fengshun124/pyAFS/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/fengshun124/pyAFS/actions/workflows/docs.yml)

pyAFS is a Python package for continuum fitting of échelle spectra.
It works on one order at a time: you provide observed wavelengths and spectral flux, and pyAFS estimates the smooth continuum and returns the normalized spectrum.

It implements both methods from [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47): AFS for a science order alone and ALSFS for an order with a matching laboratory spectrum.

pyAFS is an independent Python implementation, separate from the [original R project](https://github.com/xinxuyale/AFS).

## Installation

The examples use pyAFS 1.0 and require Python 3.10 or later.
To install this revision directly, run `python -m pip install .` from the repository root.
Use this option if your package index does not have version 1.0.
To install or upgrade to 1.0 from PyPI, use:

```sh
python -m pip install --upgrade "pyafs-astro>=1.0"
```

For 0.2 scripts, install `.[legacy]` locally or `pyafs-astro[legacy]>=1.0` from PyPI and import `afs` from `pyafs.legacy`.
The `legacy` extra provides `alphashape` and `shapely`.
Legacy outlier removal and LOESS smoothing both need `loess`, which is not installed automatically because its license permits noncommercial use only and prohibits redistribution of its code.
Review its license and install `loess` manually before using the legacy defaults.
Legacy runs can emit NumPy deprecation warnings from `alphashape`; see the [migration guide](https://fengshun124.github.io/pyAFS/migration.html) for details.

## Quick start

This synthetic order is available offline. Wavelengths are in angstroms.

```python
from pyafs import afs, alsfs
from pyafs.datasets import load_example

order = load_example()
fit = afs(order.wvl, order.flux, order.flux_err)
calibrated = alsfs(
    order.wvl, order.flux, order.flux_err, lab_flux=order.lab_flux, lab_wvl=order.wvl
)
print(fit.algorithm, fit.version, fit.config)
normalized_flux = fit.norm_flux
continuum = fit.blaze
fit.plot_process().savefig("process.pdf")
```

The default call uses the classical AFS method.
The third positional argument always contains science uncertainties. Pass the laboratory flux by name (`lab_flux`). The input flux may be in calibrated or arbitrary instrumental units. Both methods default to classic mode.

v1 uses spectral flux terminology throughout (`flux`, `flux_err`, `lab_flux`, `norm_flux`, `norm_flux_err`). The 0.2 `intensity` vocabulary is retained only in `pyafs.legacy`. Experimental `mode="enhanced"` improved continuum recovery for separated simulated lines but performed worse on crowded spectra. Classic fits better preserved equivalent-width changes in the line-injection tests.

## Documentation

- [User guide](https://fengshun124.github.io/pyAFS/user-guide.html) · [API](https://fengshun124.github.io/pyAFS/api.html) · [Migration](https://fengshun124.github.io/pyAFS/migration.html)
- [Benchmark results and limitations](https://fengshun124.github.io/pyAFS/enhanced-framework.html) · [Executable examples](https://fengshun124.github.io/pyAFS/examples/index.html)

If you find this package useful, please cite [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
The BibTeX entry is in [Project information](https://fengshun124.github.io/pyAFS/project.html#citation).
