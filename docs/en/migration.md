# Migrate from pyAFS 0.2

pyAFS 1.0 requires Python 3.11 or later. To keep the 0.2 interface, install the `legacy` extra:

- From the repository root: `python -m pip install ".[legacy]"`
- From PyPI: `python -m pip install "pyafs-astro[legacy]>=1.0"`

The `legacy` extra provides `alphashape` and `shapely`.
Legacy outlier removal and LOESS smoothing both use the optional `loess` package.
Its [license](https://pypi.org/project/loess/) permits noncommercial use only and prohibits redistribution of its code. Review the terms before installing it manually with `python -m pip install loess`.
To run without `loess`, set `is_remove_outliers=False`, `primitive_blaze_smoothing="spline"` and `final_blaze_smoothing="spline"` together. These settings change the fit.
The compatibility interface keeps the old arguments, defaults, and dictionary result; numerical work runs through pyAFS's core modules.

## Using the 1.0 API

Both `afs` and `alsfs` take the uncertainty in the observed flux as their third positional argument. Pass the laboratory flux by name: `alsfs(x, y, err, lab_flux=lab)`.
The 1.0 API uses `flux`, `flux_err` and `lab_flux`. Only `pyafs.legacy` retains the 0.2 `intensity` names.
To repeat a fit, keep the original input arrays and mask and pass `config=result.config`.

## Preserve an existing analysis

Before updating, save a representative order, its settings, and the continuum and normalized flux from your current installation.
Record the package and dependency versions.
To run the original algorithm in this version, change only the import:

```python
from pyafs.legacy import afs
```

Keep your existing arguments.
The legacy function returns a dictionary and retains the old defaults, plotting behavior, and debug columns.
Use this path when reproducing a published analysis.
Check the saved results before processing the remaining orders.

```{warning}
The 0.2 compatibility path can emit NumPy `PendingDeprecationWarning` messages from `alphashape`, which uses the deprecated `numpy.matrix` interface.
pyAFS 1.0 leaves these legacy dependency calls unchanged and does not suppress the warnings.
These warnings are known for v1.0; replacing the deprecated NumPy operations is deferred to a future legacy-maintenance release.
Use the current API when a warning-free run is required.
```

## Adopt the current interface

The default `pyafs.afs` call now runs classic AFS.
Even a script that still runs can produce a different continuum.
The default radius changed from one tenth to one sixth of the wavelength range.
Classic mode disables automatic spike rejection, includes ties at the quantile threshold, and evaluates the final regression directly on the input grid.

Pass only `wvl`, `flux`, and `flux_err` positionally.
Use keywords for the other arguments.

| Legacy option | Current option | What to check |
| --- | --- | --- |
| `alpha_radius` | `alpha_radius` | Supply the old numerical radius to hold the geometry scale fixed. |
| `continuum_filter_quantile` | `quantile` | A shared endpoint qualifies if either window selects it. |
| `primitive_blaze_smoothing` | `initial_smoothing` | Choose `"loess"`, `"spline"`, or `"whittaker"`. |
| `final_blaze_smoothing` | `final_smoothing` | Inspect the fit near each edge. |
| `primitive_smooth_frac`, `final_smooth_frac` | `span` or separate `LoessConfig` objects | A single `span` applies to both LOESS stages. |
| `*_smooth_degree`, `*_smooth_k`, `*_smooth_s` | `LoessConfig(degree=...)` or `SplineConfig(degree=..., s=...)` | Set the degree and smoothing factor explicitly when comparing splines. |
| `is_remove_outliers=False` | `outlier_method=None` | Classic mode already disables the filter. |
| `is_remove_outliers=True`, `outlier_rolling_*`, `outlier_max_iterations` | `outlier_method="hampel"` or `HampelConfig` | The detection rules differ. Review `outlier_mask` before adopting the filter. |
| `is_include_intersections=True` | `include_vertices=True` | Legacy code required both conditions. The new option adds all vertices to the selected set. |
| `plot="figures"` | `plot="figures"` | The new call writes one process figure. Use individual plot methods for separate files. |

Spike rejection and vertex selection can change which pixels enter the final regression.
No combination of new settings guarantees the legacy results.

## Compare the same order

This example follows the legacy notebook with outlier removal disabled.
Fetch the upstream observed files into `examples/data/` as described in [Example data](project.md#example-data) before running it.
Replace its settings with those of your analysis.

```python
import numpy as np
import pandas as pd
from pyafs import afs
from pyafs.legacy import afs as legacy_afs

data = pd.read_csv("examples/data/ExampleSpectrum.csv")
x, y = data.wv, data.intens
old = legacy_afs(x, y, is_remove_outliers=False)
new = afs(x, y, mode="classic")
delta = new.norm_flux - old["norm_intensity"]
print("Flux RMS difference:", np.sqrt(np.mean(delta**2)))
print(
    "Peak continuum difference (%):",
    np.max(np.abs(100 * (new.blaze / old["blaze"] - 1))),
)
```

On the example order, the normalized flux difference has an RMS of 0.0111.
The largest absolute continuum difference is 6.18% of the legacy continuum at that pixel.
These values describe this order and these settings.
Set tolerances for your own measurements.

Use arrays for this comparison.
`new.compare()` requires another `AFSResult` on the same grid.
Check line depths, equivalent widths, and order edges against the tolerances for your analysis.
Compare enhanced mode separately so you can distinguish the effects of its filters.

## Update downstream code

| Dictionary access | Preferred attribute |
| --- | --- |
| `old["norm_intensity"]` | `new.norm_flux` |
| `old["blaze"]` | `new.blaze` |
| `old["norm_intensity_err"]` | `new.norm_flux_err`, which is `None` without input uncertainties |
| `old["debug"]` | `new.diagnostics` or `new.to_dataframe(include_diagnostics=True)` |

The modern result exposes `norm_flux`, `blaze`, and `norm_flux_err` (when uncertainties are supplied) as both attributes and mapping keys. The `debug` mapping key returns `to_dataframe(include_diagnostics=True)`; use the `diagnostics` attribute for intermediate arrays. The 0.2 dictionary keeps its original keys only in `pyafs.legacy`.
Review any code that reads the debug table.
The [exported columns](user-guide.md#save-the-results) use original flux units for both continua.

To set different spans, pass a configuration instead of individual algorithm keywords:

```python
from pyafs.config import AFSConfig, LoessConfig

settings = AFSConfig(
    initial_smoothing=LoessConfig(span=0.30),
    final_smoothing=LoessConfig(span=0.20),
)
trial = afs(x, y, config=settings)
new.plot_comparison(trial, labels=("Classic", "Separate spans"))
```
