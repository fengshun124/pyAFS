# pyAFS: continuum fitting for échelle spectra

[![English documentation](https://img.shields.io/badge/docs-English-0072B2)](https://fengshun124.github.io/pyAFS/)
[![简体中文文档](https://img.shields.io/badge/docs-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-0072B2)](https://fengshun124.github.io/pyAFS/zh-cn/)
[![Original paper: Xu et al. (2019)](https://img.shields.io/badge/paper-Xu%20et%20al.%20%282019%29-79529E)](https://doi.org/10.3847/1538-3881/ab1b47)

pyAFS fits the continuum of an échelle spectrum one order at a time. Give it wavelengths and observed flux, and it returns the fitted continuum and normalized flux on the original wavelength grid.

Choose between two methods from [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47):

- **AFS** uses the science spectrum alone.
- **ALSFS** uses a laboratory reference spectrum on the same wavelength grid to constrain the continuum shape.

pyAFS is an independent Python implementation of the [original R methods](https://github.com/xinxuyale/AFS).

## Installation

pyAFS 1.0 requires **Python 3.11 or later** and includes plotting support.
To install or upgrade from PyPI, run:

```sh
python -m pip install --upgrade "pyafs-astro>=1.0"
```

To install from source, run `python -m pip install .` from the repository root.

**Upgrading from 0.2?** The default fit and return type have changed. See the [migration guide](https://fengshun124.github.io/pyAFS/migration.html) before rerunning an existing analysis.

## Quick start

Try both methods on a synthetic order with a known continuum. The example runs offline and uses wavelengths in angstroms.

```python
from pyafs import afs, alsfs
from pyafs.datasets import load_example

order = load_example()
fit = afs(order.wvl, order.flux, order.flux_err)
calibrated = alsfs(
    order.wvl, order.flux, order.flux_err, lab_flux=order.lab_flux, lab_wvl=order.wvl
)
print(fit.norm_flux[:5])
print(calibrated.norm_flux[:5])
fit.plot_process().savefig("process.pdf")
```

Open `process.pdf` to see which pixels AFS selected. Compare `fit.blaze` and `calibrated.blaze` with `order.continuum` to see how closely each fit recovered the known continuum.

For your own data, pass wavelengths in increasing order and flux in calibrated or instrumental units. The optional third argument, `flux_err`, gives the uncertainty in the science flux. Always pass the laboratory flux by name (`lab_flux`).

## Choosing a mode

Both methods default to `mode="classic"`. In simulations, experimental `mode="enhanced"` reduced continuum errors for well-separated lines but increased them in crowded spectra. On the observed order from Xu et al., classic fits recovered changes in equivalent width more accurately at both tested line widths. Check the [benchmarks and limitations](https://fengshun124.github.io/pyAFS/enhanced-framework.html) before choosing a mode for your data.

## Running 0.2 scripts

Install the `legacy` extra with `python -m pip install ".[legacy]"` from the repository root or `python -m pip install "pyafs-astro[legacy]>=1.0"` from PyPI. Import `afs` from `pyafs.legacy` to keep the original `intensity` arguments and dictionary result.

Legacy outlier removal and LOESS smoothing require a separate installation of `loess`. Its [license](https://pypi.org/project/loess/) permits noncommercial use only and prohibits redistribution of its code. Review the terms before installing it.

## Documentation

[![Documentation build and deployment](https://github.com/fengshun124/pyAFS/actions/workflows/docs.yml/badge.svg?branch=main)](https://github.com/fengshun124/pyAFS/actions/workflows/docs.yml)

- [User guide](https://fengshun124.github.io/pyAFS/user-guide.html) · [API](https://fengshun124.github.io/pyAFS/api.html) · [Migration](https://fengshun124.github.io/pyAFS/migration.html)
- [Executable examples](https://fengshun124.github.io/pyAFS/examples/index.html)

If you find this package useful, please cite [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
The BibTeX entry is in [Project information](https://fengshun124.github.io/pyAFS/project.html#citation).
