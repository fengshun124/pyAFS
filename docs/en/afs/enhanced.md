# Enhanced AFS

Enhanced AFS is an experimental extension of [classical AFS](classic.md).
It reduces the bias from selecting bright pixels by estimating noise, reconsidering all usable pixels, and weighting the final Whittaker fit.
The shared derivation is in the [enhanced fitting framework](../enhanced-framework.md).

## How enhanced AFS fits

After spike rejection, the alpha envelope and initial regression give the starting continuum.
Enhanced AFS builds on the shared noise-aware initial selection described in [the framework](../enhanced-framework.md#2-fit-an-initial-set-of-pixels).
The first fit $B^{(0)}$ already uses the final Whittaker smoother with inverse-variance weights and probability one on the seed pixels.
With `selection_method="noise_aware"`, the fit stops after $B^{(0)}$ and `diagnostics.seed_mask` is `None`.
The default, `"probabilistic"`, records the seed mask and continues with probability updates.

For each update, enhanced AFS uses the continuum probability from [the framework](../enhanced-framework.md#3-estimate-the-probability-of-continuum).
It minimizes the weighted objective with $\rho(z)=z^2$ and a [Whittaker penalty](classic.md#alternative-smoothers) on second differences by default.
Each retained pixel's relative weight in the data term is $p_i v_i$.
The stopping rule is described in [the framework](../enhanced-framework.md#4-update-and-check-convergence).

## Use enhanced AFS

```python
enhanced = afs(wvl, flux, mode="enhanced")
enhanced.plot_outliers().savefig("spikes.pdf")
comparison = classic.compare(enhanced)
comparison.plot().savefig("comparison.pdf")
print(comparison.continuum_rms, comparison.norm_flux_rms)
```

Enhanced mode enables a spike filter, noise-aware selection followed by probabilistic refinement, and Whittaker smoothing for the final fit.
It does not denoise the working spectrum by default.

The spike filter checks positive peaks against the local median and median absolute deviation (MAD).
The default width limit is 1.8 pixels.
If you supply `resolving_power`, the limit becomes 0.8 times the local resolution element in pixels.

```{warning}
The spike filter can reject narrow emission lines.
Check `outlier_mask` against the observed spectrum before measuring those lines.
```

The enhanced fit estimates noise locally from third differences unless you supply `flux_err`.
It uses noise-adjusted thresholds for the first fit, then reassesses each usable pixel.
A pixel below the initial threshold can still contribute to the final continuum.

```python
d = enhanced.diagnostics
print(d.refinement_iterations, d.refinement_converged)
print(d.seed_mask.sum(), enhanced.continuum_mask.sum())
```

If the iteration limit is reached, inspect the selection plot and compare with `selection_method="noise_aware"` to see the fit before refinement.
The final Whittaker fit penalizes changes in slope across detector pixels.
Each selected pixel's weight depends on its continuum probability and noise variance.

The table below lists the main settings.
Method-specific arguments can be passed directly for one fit or grouped in a reusable configuration; `result.config` records the resolved settings.

| Setting | Enhanced default | Purpose |
| --- | --- | --- |
| `outlier_method` | `"hampel"` | Reject narrow positive spikes. Set `None` to disable it. |
| `denoise_method` | `None` | Set `"savgol"` to filter the working spectrum only. |
| `selection_method` | `"probabilistic"` | Set `"noise_aware"` to stop after the initial enhanced fit. |
| `initial_smoothing` | `"loess"` | Smooth the upper envelope. `"spline"` and `"whittaker"` are also available. |
| `final_smoothing` | `"whittaker"` | Fit the final continuum. `"loess"` and `"spline"` are also available. |
| `include_vertices` | `False` | Set `True` to add all envelope vertices to the selected pixels. |
| `resolving_power` | `None` | Use the local resolution element instead of the 1.8-pixel width limit. |

Use `AFSConfig` to reuse filter and smoother configurations across orders instead of algorithm keywords.

```python
from pyafs.config import AFSConfig, HampelConfig, LoessConfig, WhittakerConfig

config = AFSConfig(
    mode="enhanced",
    outlier=HampelConfig(window=11, sigma=6),
    initial_smoothing=LoessConfig(span=0.25),
    final_smoothing=WhittakerConfig(smoothness=1e6, order=2),
)
fit = afs(wvl, flux, config=config)
```

## What the tests show

The [noise example](../../gallery/plot_noise.py) shows the effect of reweighting with the same Whittaker smoother in both fits. The [broad and blended lines example](../../gallery/plot_blends.py) shows where reweighting fails. Neither experiment isolates the effect of changing the smoother.

The example results below use the original observed example files from Xu et al., which are not redistributed with pyAFS.
See [Example data](../project.md#example-data) to fetch them into `examples/data/`.
With default settings on that order, the enhanced AFS fit converges.
The table reports the selected pixel counts and the continuum RMS difference defined in the [shared user guide](../user-guide.md#compare-fits).

| Fit | Classic selected | Enhanced seed | Enhanced final | Updates | Continuum RMS vs classic |
| --- | ---: | ---: | ---: | ---: | ---: |
| AFS | 304 | 1,403 | 2,593 | 45 | 1.73% |

These percentages measure how far the enhanced continuum moves from the classic fit on this order.
The [mode comparison](../../gallery/plot_modes.py) shows where the differences occur.

The simulated benchmark uses 800 pixels per case, 20 independent noise realizations, supplied uncertainties, and a simulated continuum that follows the laboratory model.
The table gives the mean per-order RMS of $100(\hat B/B-1)$, in percent.
Each pair compares the noise-aware seed with the probabilistic refit.
All 20 probabilistic refits in every case met the convergence criterion, including the last case where the refit is worse than the seed.

| Spectrum | S/N | AFS: seed → refit |
| --- | ---: | ---: |
| No lines | 50 | 0.613 → 0.243 |
| No lines | 150 | 0.201 → 0.085 |
| No lines | 300 | 0.111 → 0.063 |
| One broad line | 100 | 8.734 → 2.465 |
| 12 non-blended lines | 100 | 0.221 → 0.154 |
| 100 blended lines | 100 | 24.316 → 25.560 |

[Xu et al. (2019)](https://arxiv.org/abs/1904.10065) show how a broad absorption line can pull the alpha envelope down even when the normalized spectrum looks plausible (§2.4.2, Fig. 10).
In the single broad line simulation, the refit gives little weight to pixels far below the estimated continuum. The RMS error falls from 8.734% to 2.465%. With 12 non-blended lines, the gaps between lines help constrain the continuum locally, and the refit reaches 0.154% RMS error.

```{warning}
In the last case every pixel lies in absorption.
The seed fit and the refit both give a continuum that is too low, and refinement increases the error.
See [When the continuum is hidden](../enhanced-framework.md#when-the-continuum-is-hidden) for ways to constrain the fit with additional data.
```

## Limitations

In [20 crowded simulations](../enhanced-framework.md#does-refinement-preserve-line-strengths), enhanced AFS reduced equivalent-width error relative to classic AFS in only 4 orders.
On the observed example order (available from the upstream examples linked in [Example data](../project.md#example-data)), the [broad line injection](../../gallery/plot_injection.py) gave a median relative error of 35.3% in the recovered change, compared with 26.2% for classic AFS.

- The benchmark covers simulated continua and one observed example order.
  Test representative science orders before adopting enhanced mode for a full survey.
- Convergence means the iterative update stopped changing the continuum.
  It does not show that the continuum is correct.
- The probabilities use fixed priors and widths.
  They are fitting weights, not calibrated confidence intervals.
- Correlated noise from resampling violates the third-difference variance estimate.
  Supply measured `flux_err` when available.
- The spike filter can reject narrow emission lines.
  Check `outlier_mask` before measuring those lines.

For the common derivation and assumptions, see [Enhanced fitting framework](../enhanced-framework.md).
