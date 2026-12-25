# pyAFS

pyAFS is a Python package for continuum fitting of échelle spectra.
An échelle spectrum is recorded as a sequence of orders, each covering a narrow wavelength range.
pyAFS fits one order at a time: you provide observed wavelengths and spectral flux, and pyAFS estimates the smooth continuum and divides the observed flux by it.

Continuum normalization brings the continuum close to 1 across an order.
This makes line profiles, equivalent widths, and weak features easier to compare and measure.

## What a fit returns

A fit returns an `AFSResult` on the same wavelength grid as the input:

- `fit.blaze`: the fitted continuum in the same units as the observed flux.
- `fit.norm_flux`: the normalized flux, equal to the observed flux divided by the continuum.
- masks identifying valid pixels, rejected spikes, and pixels used in the final fit.
- diagnostic arrays and plots for checking the fit.

## Methods and modes

pyAFS provides two methods:

- **AFS** uses the science order alone.
- **ALSFS** uses a matching smooth laboratory spectrum to provide the continuum shape, while the science order determines its offset, scale, and slope.

Each method has two modes:

- **Classic** reproduces the method of [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) and is the default.
- **Enhanced** is experimental. It rejects narrow spikes and aims to reduce the bias that arises when the fit favors high-flux pixels.
  In [simulations](enhanced-framework.md), both methods gave smaller continuum errors for well-separated lines in enhanced mode, but larger errors in crowded spectra.

## Choose a starting point

- Use [classical AFS](afs/classic.md) for a science order on its own.
- Use [classical ALSFS](alsfs/classic.md) when you have a matching laboratory spectrum.
- Use [enhanced AFS](afs/enhanced.md) or [enhanced ALSFS](alsfs/enhanced.md) to reduce selection bias and check spike handling.

## Installation

pyAFS 1.0 requires **Python 3.11 or later** and includes plotting support.
To install from source, run this command from the repository root:

```sh
python -m pip install .
```

To install from PyPI, run `python -m pip install "pyafs-astro>=1.0"`. If your package index only offers 0.2, install from source.
If you already use 0.2, see the [migration guide](migration.md) before rerunning your analysis. The default fit and return type have changed.

## Quick start

With pyAFS 1.0 installed, you can run both methods offline on a synthetic order:

```python
from pyafs import afs, alsfs
from pyafs.datasets import load_example

d = load_example()
science = afs(d.wvl, d.flux, d.flux_err)
calibrated = alsfs(d.wvl, d.flux, d.flux_err, lab_flux=d.lab_flux)
print(science.algorithm, calibrated.algorithm, science.version)
```

Compare either fitted `blaze` with `d.continuum`, the known input continuum.

### Reproduce the observed example

Run the following from the repository root after saving the upstream observed [example spectrum](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) to `examples/data/` as described in [Example data](project.md#example-data).
The `wv` column contains wavelengths in angstroms and `intens` contains the observed flux.

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
fit = afs(order.wv, order.intens)
print(fit)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

The classic fit selects **304 of 6,200 pixels** to define the continuum.
`fit.blaze` gives the fitted continuum and `fit.norm_flux` gives the normalized flux at all 6,200 wavelengths.
For example, a normalized flux of 0.9 means the observed flux is 10% below the fitted continuum.

Inspect how the fit was built:

```python
fit.plot_process().savefig("continuum.pdf")
```

The [shared user guide](user-guide.md) explains each panel and covers masks, comparisons, export, and troubleshooting.

## Documentation

- **Shared usage:** [prepare data, inspect fits, compare and export results](user-guide.md).
- **AFS:** [overview](afs/index.md), [classical AFS](afs/classic.md), [enhanced AFS](afs/enhanced.md).
- **ALSFS:** [overview](alsfs/index.md), [classical ALSFS](alsfs/classic.md), [enhanced ALSFS](alsfs/enhanced.md).
- **Enhanced fitting:** [shared framework](enhanced-framework.md), [enhanced AFS](afs/enhanced.md), [enhanced ALSFS](alsfs/enhanced.md).
- **Reference:** [examples](../gallery/), [migration from 0.2](migration.md), [API reference](api.rst), [project information](project.md).

```{toctree}
:hidden:
:maxdepth: 2

User guide <user-guide>
AFS <afs/index>
ALSFS <alsfs/index>
Enhanced framework <enhanced-framework>
Examples <examples/index>
Migration <migration>
API reference <api>
Project <project>
```
