# ALSFS overview

Use `alsfs` when you have a smooth laboratory spectrum of the same échelle order.
The laboratory spectrum supplies the shape of the continuum.
The science spectrum determines its offset, scale, and slope.
If you have only the science spectrum, use [AFS](../afs/index.md).

## Fit the example order

Run this example from the repository root after saving the upstream observed [science order](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) and [laboratory reference](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv) to `examples/data/` as described in [Example data](../project.md#example-data).

```python
import pandas as pd
from pyafs import alsfs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
lab = pd.read_csv("examples/data/LabSource.csv")
classic = alsfs(order.wv, order.intens, lab_flux=lab.intens, lab_wvl=lab.wv)
print(classic)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=223)
```

The fit uses **223 pixels** to estimate three coefficients.
`classic.blaze` gives the continuum in science flux units.
`classic.norm_flux` gives the normalized flux at all 6,200 wavelengths.

```{warning}
Use a smooth, positive reference on the science wavelength grid.
Pass `lab_wvl` to check alignment.
If you omit it, `alsfs` assumes the arrays already align.
It does not resample or smooth the reference.
A spike in the reference can appear as an absorption feature in the normalized spectrum.
```

## Choose a mode

- [Classical ALSFS](classic.md) follows the original ALSFS algorithm and is the starting point for reproducing the authors' example.
- [Enhanced ALSFS](enhanced.md) is an experimental extension that adds spike rejection, noise-aware selection, probabilistic refinement, and robust regression of the laboratory model.

See [Classical ALSFS](classic.md) for the selection rules and objective, and [Enhanced ALSFS](enhanced.md) for the modified method and reported results.

## Inspect the coefficients

```python
a, b, c = classic.diagnostics.lab_coefficients
continuum = a + b * lab.intens + c * order.wv
```

The fit needs at least three selected pixels.
A constant reference or one that varies linearly with wavelength cannot determine all three coefficients.
Check the reference and mask, or lower `quantile` if too few pixels qualify.
`quantile` defaults to 0.95 and must be between 0.5 and 1.

Pass science uncertainties as `flux_err`.
Both modes return `norm_flux_err = flux_err / blaze`.
This excludes uncertainty in the fitted continuum and laboratory reference.
See [Classical ALSFS](classic.md) for the classic objective and [Enhanced ALSFS](enhanced.md) for the robust objective.

## Workflow

1. Prepare the science arrays, laboratory array, and optional mask using the [shared user guide](../user-guide.md).
2. Fit with `pyafs.alsfs` using [Classical ALSFS](classic.md) or [Enhanced ALSFS](enhanced.md).
3. Inspect, compare, and export the result using the [shared user guide](../user-guide.md).

```{toctree}
:hidden:
:maxdepth: 2

Classical ALSFS <classic>
Enhanced ALSFS <enhanced>
```
