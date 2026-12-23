# Normalize an échelle order with pyAFS

Use `pyafs.afs` to fit one order at a time. The fit returns a continuum estimate and a normalized spectrum on the original wavelength grid.
Start with the classic fit when you need to reproduce the [R implementation](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R).
Use the experimental enhanced fit to investigate the effects of spike rejection and noise on continuum selection.

## Fit the example spectrum

Install pyAFS from [this checkout](../README.md#installation). Run the Python examples in order from the repository root.

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
wvl = order["wv"]
intensity = order["intens"]
classic = afs(wvl, intensity)
print(classic)
```

For the [example order](../examples/data/ExampleSpectrum.csv), `print(classic)` reports the fit mode and three pixel counts:

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

Of the 6,200 input pixels, the classic fit identifies 73 envelope vertices and selects 304 continuum pixels.
The vertices define the windows where pyAFS selects pixels for the final fit.

`classic.blaze` gives the fitted continuum in the original intensity units.
`classic.norm_flux` gives the dimensionless ratio `intensity / classic.blaze`.
For example, a normalized flux of 0.9 means the observed intensity is 10% below the fitted continuum.

## Prepare your data

Supply one-dimensional arrays of equal length. Use the same pixel order for every array.

| Argument | Requirements |
| --- | --- |
| `wvl` | Supply finite wavelengths in Å in strictly increasing order. Remove duplicate wavelengths before fitting. |
| `intensity` | Supply the observed intensities. The fit needs at least four usable pixels and a positive maximum. |
| `intensity_err` | Optional. Supply positive, finite uncertainties in the same units as the intensities for all unmasked, finite observations. |
| `mask` | Optional. Set `True` to exclude a pixel from the fit. A mask cannot exclude an invalid wavelength. |

If wavelengths decrease along the order, reverse all arrays together. Short orders may need more than four pixels for the selected smoother.

### Exclude a wavelength interval

The example below excludes 5005 to 5006 Å to show how a mask affects the fit.
Choose intervals from your own quality flags or knowledge of the spectrum.

```python
exclude = (wvl >= 5005) & (wvl <= 5006)
masked = afs(wvl, intensity, mask=exclude)
usable_flux = masked.norm_flux[masked.valid_mask]
usable_wvl = masked.wvl[masked.valid_mask]
```

**A mask changes the fit but preserves the output grid.** A masked spike can still appear in `norm_flux` because pyAFS divides the original intensity by the fitted continuum.
Use `valid_mask` to omit excluded pixels from subsequent measurements.

| Result attribute | Meaning of `True` |
| --- | --- |
| `valid_mask` | The pixel has finite intensity and passed the input mask and spike filter. |
| `outlier_mask` | The spike filter rejected the pixel. |
| `vertex_mask` | The pixel defines a vertex of the upper envelope. |
| `continuum_mask` | The final fit uses the observed intensity at this pixel. |

When you supply `intensity_err`, pyAFS returns `norm_flux_err = intensity_err / blaze`.
This estimate treats the fitted continuum as exact. Without input uncertainties, `norm_flux_err` is `None`, even when pyAFS estimates noise for pixel selection.

## Inspect the fit

```python
classic.plot_process().savefig("classic.pdf")
classic.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

The plots use the stored result. `xlim` limits the wavelength interval shown in each panel.
To choose a filename, call `savefig` as shown above. The `plot` argument to `afs` accepts a directory path.
For example, `plot="figures"` writes `figures/afs_process.png` and replaces any existing file at that path.

Use the stage names below to select panels in `plot_process(stages=[...])`.

| Stage | What to check |
| --- | --- |
| `preprocessing` | Compare rejected spikes with nearby line profiles. This panel appears by default only when a filter runs. |
| `envelope` | Check whether isolated peaks or broad absorption features determine the upper boundary. |
| `initial` | Compare the upper envelope with the initial continuum. |
| `selection` | Check which pixels meet the threshold between adjacent vertices. Look for windows where all candidates lie in absorption lines. |
| `continuum` | Check the final fit near each edge and across gaps in the selected pixels. |
| `normalization` | Compare the initial and final normalized spectra. Check whether the fit changes the wings of broad lines. |

The classic fit follows the R convention at the last vertex. On the example order, `classic.diagnostics.alpha_envelope[-2]` is `NaN`.
The initial regression omits this sample and predicts the continuum at every wavelength.

### Adjust the classic fit

Change one parameter at a time. This example lowers the selection threshold while keeping both LOESS spans fixed.

```python
lower = afs(wvl, intensity, quantile=0.90)
print(classic.continuum_mask.sum(), lower.continuum_mask.sum())
classic.plot_comparison(lower, labels=("q = 0.95", "q = 0.90")).savefig("quantile.pdf")
```

| Parameter | Default | Effect |
| --- | --- | --- |
| `alpha_radius` | Wavelength range divided by 6 | Sets the radius in the scaled wavelength and intensity plane. A larger radius admits more triangles. |
| `quantile` | `0.95` | Sets the quantile within each window. Lower values admit more candidates, including possible absorption features. The range is 0 to 1 inclusive. |
| `span` | `0.25` | Sets the fraction of available samples in each LOESS neighborhood. Larger values smooth over more samples. Use a value greater than 0 and at most 1. |
| `include_vertices` | `False` | Set `True` to include every upper vertex in the final fit, even below the threshold. |

Each window includes both endpoints. If either adjacent window selects a shared endpoint, the final fit uses that pixel once.
The initial continuum determines the selection ratio. The final fit uses the original intensities at the selected pixels.

## Evaluate the enhanced fit

```python
enhanced = afs(wvl, intensity, mode="enhanced")
enhanced.plot_outliers().savefig("spikes.pdf")
comparison = classic.compare(enhanced)
comparison.plot().savefig("comparison.pdf")
print(comparison.continuum_rms, comparison.flux_rms)
```

The enhanced preset checks positive peaks against the local median and median absolute deviation (MAD).
The default width limit is 1.8 pixels. If you supply `resolving_power`, the limit becomes 0.8 times the local resolution element in pixels.
Inspect `outlier_mask` before measuring narrow emission lines.

The `noise_aware` method lowers each window's threshold according to the estimated noise.
Without measurement uncertainties, pyAFS estimates a single noise level from third differences of adjacent intensities.
It uses first differences if fewer than three valid third differences remain.
Noise that varies across an order can make a single estimate unsuitable.

The final Whittaker fit penalizes changes in slope across detector pixels.
With `intensity_err`, the enhanced fit weights selected pixels in proportion to the inverse variance.
By default, neither mode applies a denoising filter. Set `denoise_method="savgol"` to smooth the working spectrum before constructing the envelope.

### Interpret differences

In `classic.compare(enhanced)`, the classic fit is the reference. Both fits must use exactly the same wavelength grid.

| Attribute | Definition |
| --- | --- |
| `continuum_difference` | `100 * (enhanced.blaze / classic.blaze - 1)` at each pixel, in percent |
| `continuum_rms` | Root mean square of the continuum differences over the entire grid, in percent |
| `flux_difference` | `enhanced.norm_flux - classic.norm_flux` at each pixel |
| `flux_rms` | Root mean square of the flux differences over mutually valid pixels, or `NaN` if none remain |
| `mask_agreement` | Fraction of pixels where both fits select the pixel or both omit it from the final fit |

A positive continuum difference means the enhanced continuum is higher. For the same positive intensity, this gives a lower normalized flux.
The comparison measures agreement between fits. To assess accuracy, use a spectrum with a known continuum.

## Save the results

```python
table = enhanced.to_dataframe(include_diagnostics=True)
table.to_csv("normalized.csv", index=False)
print(enhanced.config)
```

The table contains one row per input pixel. By default, `to_dataframe()` exports the following columns:

| Columns | Contents |
| --- | --- |
| `wvl` | Wavelength in Å |
| `intensity`, `blaze` | Observed intensity and final continuum in the input intensity units |
| `norm_intensity` | Dimensionless normalized flux, also available as `enhanced.norm_flux` |
| `valid_mask`, `outlier_mask`, `vertex_mask`, `continuum_mask` | Boolean flags for [pixel selection](#exclude-a-wavelength-interval) |
| `intensity_err`, `norm_intensity_err` | Input and normalized uncertainties. Both columns appear only when you supply `intensity_err`. |

`include_diagnostics=True` adds nine columns. For the example order, this gives 17 columns in total.

| Additional columns | Contents |
| --- | --- |
| `working_intensity` | Intensity after gap filling and any optional filtering, in input units |
| `noise` | Noise estimate in input units. With `intensity_err`, pyAFS uses the supplied uncertainties and interpolates across input exclusions. |
| `alpha_envelope`, `initial_blaze` | Upper envelope and initial continuum in input units |
| `initial_norm_intensity` | Observed intensity divided by the initial continuum |
| `continuum_weights` | Dimensionless weights for the final fit. Unselected pixels have zero weight. |
| `final_blaze`, `continuum` | Both columns repeat `blaze`. |
| `final_norm_intensity` | This column repeats `norm_intensity`. |

`enhanced.diagnostics.quantile_thresholds` contains one value per window, so the table omits it.
Use successive entries in `enhanced.diagnostics.vertex_indices` to locate each window.
Keep the input mask and the settings with the exported table to reproduce the fit.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Wavelengths fail the strictly increasing check | Check for nonfinite values and duplicates. If the entire order runs backwards, reverse every input array together. |
| Empty alpha shape | Increase `alpha_radius`. Check the wavelength units and inspect the input for isolated spikes. |
| Too few samples for the final fit | Check the mask. Reduce `quantile` if too few pixels qualify. |
| Nonpositive continuum | Inspect the input intensities and the selected pixels near the order edges. Check the smoothing settings. |
| Unexpected keyword from a 0.2 script | Use `from pyafs.legacy import afs` to retain the [legacy interface](../examples/afs.ipynb). |

For the full comparison with the bundled R example, see [Testing](../README.md#testing).
