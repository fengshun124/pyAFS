# Enhanced ALSFS

Enhanced ALSFS is an experimental extension of [classical ALSFS](classic.md).
It uses the shared noise estimation and probability model from the [enhanced fitting framework](../enhanced-framework.md), adds an order-wide cutoff to the seed selection, and fits the laboratory model with a robust loss.

## How enhanced ALSFS fits

[Škoda et al. (2008)](https://arxiv.org/abs/1112.4012) found residual blaze structure after dividing échelle orders by a flat field. These residuals matter especially for broad, shallow lines.
Both ALSFS modes fit the laboratory reference to the science order with a scale, offset and wavelength slope. Enhanced ALSFS changes how much each science pixel influences those coefficients.

Enhanced ALSFS rejects narrow positive spikes before constructing the envelope.
Its initial thresholds combine the shared noise-aware window thresholds from [the framework](../enhanced-framework.md#2-fit-an-initial-set-of-pixels) with the order-wide cutoff $Q_{2q-1}$ used by classical ALSFS.
The first fit $B^{(0)}$ already uses the laboratory model with the robust soft-L1 objective and probability one on the seed pixels.
With `selection_method="noise_aware"`, the fit stops after $B^{(0)}$ and `diagnostics.seed_mask` is `None`.
The default, `"probabilistic"`, records the seed mask and continues with probability updates.

For each update, enhanced ALSFS computes the continuum probability from [the framework](../enhanced-framework.md#3-estimate-the-probability-of-continuum).
It uses the laboratory model from [classical ALSFS](classic.md#continuum-model-and-objective) with $R=0$ and $\rho(z)=2(\sqrt{1+z^2}-1)$.
Since $\rho'(z)=2z/\sqrt{1+z^2}$, the effective weights are $p_i v_i/\sqrt{1+z_i^2}$.
The stopping rule is described in [the framework](../enhanced-framework.md#4-update-and-check-convergence).

## Use enhanced ALSFS

```python
enhanced = alsfs(
    order.wv, order.intens, lab_flux=lab.intens, lab_wvl=lab.wv, mode="enhanced"
)
classic.plot_comparison(enhanced).savefig("alsfs-comparison.pdf")
enhanced.plot_selection(show_windows=True).savefig("alsfs-selection.pdf")
print(enhanced.diagnostics.seed_mask.sum(), enhanced.continuum_mask.sum())
print(
    enhanced.diagnostics.refinement_iterations,
    enhanced.diagnostics.refinement_converged,
)
```

Check both ends of the order in the [comparison plot](../../gallery/plot_alsfs.py).
Where the fits diverge, check the selected pixels and `enhanced.outlier_mask` for narrow emission lines.
Set `selection_method="noise_aware"` to stop after the initial robust fit instead of refining.
Supply `resolving_power` to limit the spike width by the local resolution element.

The spike filter, laboratory reference requirements, and shared result fields are described in the [ALSFS overview](index.md) and [shared user guide](../user-guide.md).

## What the tests show

The simulations below assume the laboratory model can reproduce the true continuum. In a [separate mismatch test](../enhanced-framework.md#does-refinement-preserve-line-strengths), adding a sinusoidal variation of amplitude 2.5% raised the enhanced ALSFS continuum RMS error from 0.062% to 1.945%. Robust weighting cannot fit a wavelength dependence missing from the model.

The example results below use the original observed example files from Xu et al., which are not redistributed with pyAFS.
See [Example data](../project.md#example-data) to fetch them into `examples/data/`.
With default settings on that order, the enhanced ALSFS fit converges.
The table reports the selected pixel counts and the continuum RMS difference defined in the [shared user guide](../user-guide.md#compare-fits).

| Fit | Classic selected | Enhanced seed | Enhanced final | Updates | Continuum RMS vs classic |
| --- | ---: | ---: | ---: | ---: | ---: |
| ALSFS | 223 | 598 | 2,188 | 48 | 2.27% |

These percentages measure how far the enhanced continuum moves from the classic fit on this order.
The [ALSFS comparison](../../gallery/plot_alsfs.py) shows where the differences occur.

The simulated benchmark uses 800 pixels per case, 20 independent noise realizations, supplied uncertainties, and a laboratory reference that matches the simulated continuum model.
The table gives the mean per-order RMS of $100(\hat B/B-1)$, in percent.
Each pair compares the noise-aware seed with the probabilistic refit.
All 20 probabilistic refits in every case met the convergence criterion, including the last case where the refit is worse than the seed.

| Spectrum | S/N | ALSFS: seed → refit |
| --- | ---: | ---: |
| No lines | 50 | 3.297 → 0.170 |
| No lines | 150 | 1.105 → 0.045 |
| No lines | 300 | 0.553 → 0.022 |
| One broad line | 100 | 1.407 → 0.393 |
| 12 non-blended lines | 100 | 1.488 → 0.112 |
| 100 blended lines | 100 | 23.196 → 25.592 |

The line-free case at S/N 50 isolates the effect of [selecting bright pixels](../enhanced-framework.md#why-reconsider-pixels-below-the-threshold).
Both fits use the same laboratory model and robust loss. Allowing pixels below the initial cutoff to re-enter with probability weights reduces the RMS error from 3.297% to 0.170%.

```{warning}
In the last case every pixel lies in absorption.
The seed fit and the refit both give a continuum that is too low, and refinement increases the error.
A matching laboratory shape alone cannot determine the absolute level.
Before measuring line strengths, consider [constraints from overlapping orders or a stellar model](../enhanced-framework.md#when-the-continuum-is-hidden).
```

## Limitations

In [20 crowded simulations](../enhanced-framework.md#does-refinement-preserve-line-strengths), enhanced ALSFS reduced equivalent-width error relative to classic ALSFS in only 6 orders. In the [injection example](../../gallery/plot_injection.py), compare errors at individual wavelengths before relying on the median.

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
- A smooth laboratory reference fixes the continuum shape, not its absolute level.

For the common derivation and assumptions, see [Enhanced fitting framework](../enhanced-framework.md).
