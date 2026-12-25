# Work with pyAFS results

This page covers the workflow shared by [AFS](afs/index.md) and [ALSFS](alsfs/index.md): input arrays, masks, result fields, plots, comparisons, export, and troubleshooting.
Method-specific formulations and settings are in the AFS and ALSFS sections.

## Choose a fit for your measurement

Start with classic AFS for a single science order. If you have a matching laboratory exposure, try classic ALSFS as well. Keep the same wavelength grid and mask when comparing modes.

- **Separated absorption lines:** try enhanced mode if positive noise peaks pull the continuum upward. Inspect the [residuals against a known continuum](../gallery/plot_noise.py).
- **Broad or crowded features:** compare both modes over the line and its wings. [Both enhanced fits lost accuracy in crowded simulations](enhanced-framework.md#does-refinement-preserve-line-strengths). If the continuum is hidden, check an overlapping order or an independent template.
- **Equivalent widths:** repeat the [line injection test](../gallery/plot_injection.py) at the target wavelength and width. Compare the recovered change with your measurement tolerance. `norm_flux_err` excludes continuum placement uncertainty.

## Prepare your data

Supply one-dimensional arrays of equal length.
Use the same pixel order for every array.

pyAFS uses `flux` for the extracted one-dimensional spectral flux. It may be in calibrated flux units or arbitrary instrumental units; `flux` and `flux_err` must use the same units. The continuum-normalized output `norm_flux` is dimensionless. The 0.2 legacy interface retains its original `intensity` names.

| Argument | Requirements |
| --- | --- |
| `wvl` | Supply finite wavelengths in Å in strictly increasing order. Remove duplicate wavelengths before fitting. |
| `flux` | Supply the observed flux. The fit needs at least four usable pixels and a positive maximum. |
| `flux_err` | Optional. Supply positive, finite uncertainties in the same units as `flux` for all unmasked, finite observations. |
| `mask` | Optional. Set `True` to exclude a pixel from the fit. A mask cannot exclude an invalid wavelength. |

If wavelengths decrease along the order, reverse all arrays together.
Short orders may need more than four pixels for the selected smoother.

### Exclude a wavelength interval

The example below excludes 5005 to 5006 Å to show how a mask affects the fit.
Choose intervals from your own quality flags or knowledge of the spectrum.

```python
exclude = (wvl >= 5005) & (wvl <= 5006)
masked = afs(wvl, flux, mask=exclude)
usable_flux = masked.norm_flux[masked.valid_mask]
usable_wvl = masked.wvl[masked.valid_mask]
```

```{tip}
A masked spike can still appear in `norm_flux` because pyAFS divides the original flux by the fitted continuum.
Use `valid_mask` to omit excluded pixels from subsequent measurements.
```

| Result attribute | Meaning of `True` |
| --- | --- |
| `valid_mask` | The pixel has finite flux and passed the input mask and spike filter. |
| `outlier_mask` | The spike filter rejected the pixel. |
| `vertex_mask` | The pixel defines a vertex of the upper envelope. |
| `continuum_mask` | The final fit uses the observed flux at this pixel. |

When you supply `flux_err`, pyAFS returns `norm_flux_err = flux_err / blaze`.
This estimate treats the fitted continuum as exact.
Without input uncertainties, `norm_flux_err` is `None`, even when pyAFS estimates noise for pixel selection.

## Inspect the fit

```python
fit.plot_process().savefig("process.pdf")
fit.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

The plots use the stored result.
`xlim` limits the wavelength interval shown in each panel.
To choose a filename, call `savefig` as shown above.
The `plot` argument to `afs` and `alsfs` accepts a directory path.

```{warning}
`plot="figures"` overwrites `figures/afs_process.png` or `figures/alsfs_process.png`.
To keep several fits, give each figure a different filename with `savefig`.
```

Use the stage names below to select panels in `plot_process(stages=[...])`.

| Stage | What to check |
| --- | --- |
| `preprocessing` | Compare rejected spikes with nearby line profiles. This panel appears by default only when a filter runs. |
| `envelope` | Check whether isolated peaks or broad absorption features determine the upper boundary. |
| `initial` | Compare the upper envelope with the initial continuum. |
| `selection` | Compare the selected pixels with the window thresholds. In probabilistic fits, the lines mark the initial thresholds and the points show the final selection. |
| `continuum` | Check the final fit near each edge and across gaps in the selected pixels. |
| `normalization` | Compare the initial and final normalized spectra. Check whether the fit changes the wings of broad lines. |

## Compare fits

In `classic.compare(enhanced)`, the classic fit is the reference.
Both fits must use exactly the same wavelength grid.

| Attribute | Definition |
| --- | --- |
| `continuum_difference` | `100 * (enhanced.blaze / classic.blaze - 1)` at each pixel, in percent |
| `continuum_rms` | Root mean square of the continuum differences over the entire grid, in percent |
| `norm_flux_difference` | `enhanced.norm_flux - classic.norm_flux` at each pixel |
| `norm_flux_rms` | Root mean square of the normalized-flux differences over mutually valid pixels, or `NaN` if none remain |
| `mask_agreement` | Fraction of pixels where both fits select the pixel or both omit it from the final fit |

A positive continuum difference means the enhanced continuum is higher.
For the same positive flux, this gives a lower normalized flux.
The comparison measures agreement between fits.
To assess accuracy, use a spectrum with a known continuum.

## Save the results

```python
table = fit.to_dataframe(include_diagnostics=True)
table.to_csv("normalized.csv", index=False)
print(fit.config)
```

The table contains one row per input pixel.
By default, `to_dataframe()` exports the following columns:

| Columns | Contents |
| --- | --- |
| `wvl` | Wavelength in Å |
| `flux`, `blaze` | Observed flux and final continuum in the input flux units |
| `norm_flux` | Dimensionless normalized flux, also available as `fit.norm_flux` |
| `valid_mask`, `outlier_mask`, `vertex_mask`, `continuum_mask` | Boolean flags for [pixel selection](#exclude-a-wavelength-interval) |
| `flux_err`, `norm_flux_err` | Input and normalized uncertainties. Both columns appear only when you supply `flux_err`. |

`include_diagnostics=True` adds nine common columns.
Probabilistic fits add two more, for a total of 19 on the example order without supplied uncertainties.

| Additional columns | Contents |
| --- | --- |
| `working_flux` | Flux after gap filling and any optional filtering, in input units |
| `noise` | Noise estimate in input units. With `flux_err`, pyAFS uses the supplied uncertainties and interpolates across input exclusions. |
| `alpha_envelope`, `initial_blaze` | Upper envelope and initial continuum in input units |
| `initial_norm_flux` | Observed flux divided by the initial continuum |
| `continuum_weights` | Dimensionless weights for the final fit. Unselected pixels have zero weight. |
| `seed_mask`, `continuum_probability` | Initial selection and the probability used in the last update. Only present for probabilistic fits. |
| `final_blaze`, `continuum` | Both columns repeat `blaze`. |
| `final_norm_flux` | This column repeats `norm_flux`. |

`fit.diagnostics.quantile_thresholds` contains one value per window, so the table omits it.
Use successive entries in `fit.diagnostics.vertex_indices` to locate each window.
Keep the input mask and the settings with the exported table to reproduce the fit.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Wavelengths fail the strictly increasing check | Check for nonfinite values and duplicates. If the entire order runs backwards, reverse every input array together. |
| Empty alpha shape | Increase `alpha_radius`. Check the wavelength units and inspect the input for isolated spikes. |
| Too few samples for the final fit | Check the mask. Reduce `quantile` if too few pixels qualify. |
| Nonpositive continuum | Inspect the input flux and the selected pixels near the order edges. Check the smoothing settings. |
| Enhanced refinement reaches the update limit | Inspect the selection plot and broad features. Compare with `selection_method="noise_aware"`. |
| Unexpected keyword from a 0.2 script | Use `from pyafs.legacy import afs` to retain the [legacy interface](migration.md). |
