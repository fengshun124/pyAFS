# AFS overview

AFS fits the continuum of a science order without a laboratory reference.
Use it when you have only the observed spectrum.
For a matching laboratory spectrum, use [ALSFS](../alsfs/index.md) instead.

## Fit an order

Run this example from the repository root after saving the upstream observed [example order](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) to `examples/data/` as described in [Example data](../project.md#example-data).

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

The classic fit selects **304 of 6,200 pixels** to fit the continuum.
`fit.blaze` gives the continuum in the original flux units.
`fit.norm_flux` gives the dimensionless ratio `flux / fit.blaze`.
For example, a normalized flux of 0.9 means the observed flux is 10% below the fitted continuum.

## Choose a mode

- [Classical AFS](classic.md) reproduces the AFS algorithm of [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
  It follows the alpha-shape envelope, window quantile selection, and local regression fit from the paper.
  Start here when reproducing existing analyses or comparing with the original implementation.
- [Enhanced AFS](enhanced.md) is an experimental extension for reducing the bias from selecting bright pixels.
  It adds spike rejection, noise-aware selection, probabilistic reweighting, and Whittaker smoothing.

## Workflow

1. Prepare the wavelength array, flux array, and optional mask as described in the [shared user guide](../user-guide.md).
2. Fit with `pyafs.afs` using the settings in [Classical AFS](classic.md) or [Enhanced AFS](enhanced.md).
3. Inspect, compare, and export the result using the [shared user guide](../user-guide.md).

```{toctree}
:hidden:
:maxdepth: 2

Classical AFS <classic>
Enhanced AFS <enhanced>
```
