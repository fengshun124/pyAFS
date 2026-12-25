# pyAFS: continuum fitting for échelle spectra

pyAFS is a Python package for continuum fitting of échelle spectra.
It works on one order at a time: you provide observed wavelengths and spectral flux, and pyAFS estimates the smooth continuum and returns the normalized spectrum.

It implements both methods from [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47): AFS for a science order alone and ALSFS for an order with a matching laboratory spectrum.

[English documentation](https://github.com/fengshun124/pyAFS/blob/main/docs/en/index.md) · [简体中文](https://github.com/fengshun124/pyAFS/blob/main/docs/zh-cn/index.md)

pyAFS is an independent Python implementation, separate from the [original R project](https://github.com/xinxuyale/AFS).

## Installation

`pyAFS` requires Python 3.10 or later.

The examples below require 1.0. For a local release candidate, run `python -m pip install .` from the repository root. Once 1.0 is published, use:

```sh
python -m pip install "pyafs-astro>=1.0"
```

For 0.2 scripts, install `.[legacy]` locally or `pyafs-astro[legacy]>=1.0` from PyPI and import `afs` from `pyafs.legacy`.
The `legacy` extra provides `alphashape` and `shapely`.
Legacy outlier removal and LOESS smoothing both need `loess`, which is not installed automatically because its license permits noncommercial use only and prohibits redistribution of its code.
Review its license and install `loess` manually before using the legacy defaults.
Legacy runs can emit NumPy deprecation warnings from `alphashape`; see the [migration guide](https://github.com/fengshun124/pyAFS/blob/main/docs/en/migration.md) for details.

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

- [User guide](https://github.com/fengshun124/pyAFS/blob/main/docs/en/user-guide.md) · [API](https://github.com/fengshun124/pyAFS/blob/main/docs/en/api.rst) · [Migration](https://github.com/fengshun124/pyAFS/blob/main/docs/en/migration.md)
- [Benchmark results and limitations](https://github.com/fengshun124/pyAFS/blob/main/docs/en/enhanced-framework.md) · [Executable examples](https://github.com/fengshun124/pyAFS/tree/main/docs/gallery)

If you find this package useful, please cite [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
The BibTeX entry is in [Project information](https://github.com/fengshun124/pyAFS/blob/main/docs/en/project.md#citation).
