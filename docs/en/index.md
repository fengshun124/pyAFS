# Continuum fitting with pyAFS

pyAFS estimates the continuum of one échelle order. It divides each observed intensity by the fitted continuum and preserves the wavelength grid.
For an order with wavelengths `wvl` in angstroms and observed intensities `intensity`, run:

```python
from pyafs import afs

fit = afs(wvl, intensity)
flux = fit.norm_flux
fit.plot_process().savefig("continuum.pdf")
```

[Fit the example order](user-guide.md) to see which pixels determine the continuum.
The [gallery](examples/index.rst) shows how the fit changes when you adjust the quantile or reject a spike.

## Installation

Use Python 3.10 or later. For the API in this documentation, install the same revision of the repository.
Run this command from the repository root:

```sh
python -m pip install .
```

For scripts that depend on pyAFS 0.2, see [Migration](migration.md).

```{toctree}
:hidden:
:maxdepth: 2

User guide <user-guide>
Migration <migration>
Algorithm <algorithm>
Examples <examples/index>
API reference <api>
Project <project>
```
