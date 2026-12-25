# Enhanced fitting framework

Enhanced AFS and enhanced ALSFS share noise estimation, spike rejection, noise-aware initial selection, and iterative continuum probabilities.
This page derives those shared steps.
The method-specific selection detail, final objective, usage, and reported effects are in [Enhanced AFS](afs/enhanced.md) and [Enhanced ALSFS](alsfs/enhanced.md).

## Where does enhanced fitting help?

The clearest gain was on simulated orders with non-blended absorption lines. **Crowding reversed the result:** both enhanced methods gave larger mean equivalent-width errors than their classic counterparts, even though every fit converged.

| Question | Answer and evidence |
| --- | --- |
| Does selecting bright pixels bias the fit? | Yes. In the [line-free simulation](../gallery/plot_noise.py) at S/N 50, the mean continuum RMS error was 0.613% after the initial fit and 0.243% after refinement over 20 trials. This compares two stages of enhanced AFS. |
| Can I estimate noise from the order? | Yes, when the noise is approximately independent. On [non-blended lines](#does-refinement-preserve-line-strengths), enhanced AFS reached 0.118% RMS with estimated noise and 0.116% with supplied errors. Correlated noise violates the variance calculation below. |
| What happens to spikes? | Narrow positive spikes are rejected. The [single-spike test](../gallery/plot_spike.py) excluded the injected pixel. Check narrow emission lines for false rejection. |
| Can I measure broad or blended lines? | Results are mixed. The [broad-line simulation](../gallery/plot_blends.py) improved after refinement, but in the [injection test](../gallery/plot_injection.py) on the observed example order from Xu et al., classic mode preserved the added signal more closely at both widths. |
| Can ALSFS correct a mismatched reference? | Only within the laboratory model: with a 2.5% sinusoidal mismatch, enhanced ALSFS still had [1.945% continuum RMS error](#does-refinement-preserve-line-strengths). The laboratory model limits which shapes it can fit. |
| Do the error bars include continuum placement? | No. `norm_flux_err` propagates supplied flux errors through a fixed continuum. Neither mode estimates uncertainty in that continuum. |

## Why reconsider pixels below the threshold?

[Cretignier et al. (2020)](https://arxiv.org/abs/2006.13098) describe how an alpha shape can trace the upper envelope of the noise at low S/N (Appendix C).
RASSINE smooths the spectrum before locating peaks. Enhanced pyAFS addresses the bias at the fitting stage: after the first fit, pixels on either side of the estimated continuum can contribute.

Suppose a region contains only continuum and Gaussian noise.
Write the observed flux as $y=B+\sigma Z$, where $B$ is the true continuum and $Z$ is standard normal.
Selecting the brightest 10% of pixels means keeping $Z>t$, with $t=\Phi^{-1}(0.9)$.
Here $\Phi$ and $\phi$ are the standard normal distribution and density functions.

Since $\phi'(z)=-z\phi(z)$, the mean noise among selected pixels is

$$
E[y-B\mid Z>t]
=\sigma\frac{\int_t^\infty z\phi(z)\,dz}{1-\Phi(t)}
=\sigma\frac{\phi(t)}{1-\Phi(t)}
\approx 1.755\sigma.
$$

At $B/\sigma=50$, that is **3.51% above the continuum**.
This simplified example illustrates the effect of the default ALSFS global cutoff.
Actual fits also depend on the initial continuum, local thresholds and absorption.
Robust regression alone cannot recover the missing lower half of the noise distribution.

## 1. Estimate local noise

[Xu et al. (2019)](https://arxiv.org/abs/1904.10065) show how the choice of quantile depends on S/N and absorption (§2.3, Fig. 7). They suggest adapting the quantile within each window (footnote 2).
Enhanced pyAFS keeps the requested quantile and adjusts the threshold by the local noise scale. This lets a noisier window admit a wider range of flux values below its quantile.

If supplied, `flux_err` sets $\sigma_i$.
Otherwise, take third differences of consecutive valid pixels:

$$
d_i=y_{i+3}-3y_{i+2}+3y_{i+1}-y_i.
$$

The difference cancels a quadratic trend in pixel index.
For independent noise of nearly constant variance within four pixels, the variance of $d_i$ is $(1+9+9+1)\sigma^2$.
The Gaussian median absolute deviation (MAD) therefore gives

$$
\hat\sigma=\frac{1.4826}{\sqrt{20}}\operatorname{median}|d_i-\operatorname{median}(d)|.
$$

pyAFS samples blocks of up to 128 differences every 32 pixels.
It skips blocks with fewer than 32 valid differences or zero scale, takes a three-point running median of the estimates, then interpolates in pixel index.
With fewer than two usable blocks it uses the order-wide estimate.
With fewer than three valid third differences it uses first differences and a divisor of $\sqrt 2$.

Correlated noise from resampling can invalidate the variance calculation.
Use measured uncertainties when available.

## 2. Fit an initial set of pixels

After spike rejection, the [alpha envelope and initial regression](afs/classic.md) give $B_1$.
In each window, compute $r_i=y_i^{\rm work}/B_{1,i}$.
For a window of $n$ valid pixels, start with

$$
t_j=Q_q(r)-[\Phi^{-1}(q_*)+1]\operatorname{median}(\sigma_i/B_{1,i}),
\quad q_*=\operatorname{clip}(q,0.5,1-0.5/n).
$$

For Gaussian noise, subtracting the normal quantile moves the cutoff toward the continuum.
The extra noise unit admits pixels below it.
Clipping keeps the correction finite in small samples.
Enhanced ALSFS also requires $r_i\ge Q_{2q-1}$ across the order; see [Enhanced ALSFS](alsfs/enhanced.md).
The first fit $B^{(0)}$ already uses each method's final smoother or robust objective with probability one on the seed pixels.
With `selection_method="noise_aware"`, the fit stops after $B^{(0)}$ and `diagnostics.seed_mask` is `None`.
The enhanced default, `"probabilistic"`, records the seed mask and uses these thresholds only once.

## 3. Estimate the probability of continuum

[Hogg et al. (2010)](https://arxiv.org/abs/1008.4686) use a mixture model to estimate how likely a measurement is to belong to the fitted population (§2, Eq. 17).
pyAFS separates absorption from other contamination because absorption lowers the flux. A negative residual can therefore carry less weight than a positive residual of the same magnitude.

For every usable pixel, form $z_i=(y_i-B_i)/\sigma_i$ from the **original** flux and the current fit.
Model the residual as one of three populations:

| Population | Prior | Standardized residual |
| --- | ---: | --- |
| Continuum | 0.80 | $Z$ |
| Absorption | 0.19 | $Z-d_i^\ast\lvert U\rvert$, with $d_i^\ast=0.1B_i/\sigma_i$ |
| Contamination | 0.01 | $10Z$ |

$Z$ and $U$ are independent standard normal variables.
Absorption subtracts a nonnegative depth.
For a given $u=\lvert U\rvert$, the density at $z$ is $\phi(z+d_i^\ast u)$.
Average over all possible depths:

$$
f_A(z)=2\int_0^\infty \phi(u)\phi(z+d_i^\ast u)\,du.
$$

Write $d=d_i^\ast$ and $s_i=\sqrt{1+d^2}$.
Completing the square gives $u^2+(z+du)^2=s_i^2(u+zd/s_i^2)^2+z^2/s_i^2$.
Integrating the resulting Gaussian tail gives the middle expression below:

$$
f_C=\phi(z),\qquad f_A=\frac{2}{s_i}\phi(z/s_i)\Phi(-zd_i^\ast/s_i),
\qquad f_O=\phi(z/10)/10.
$$

Bayes' rule gives the probability used in the next fit:

$$
p_i=\frac{0.80 f_C}{0.80 f_C+0.19 f_A+0.01 f_O}.
$$

The priors and widths are fixed modeling choices.
The probabilities depend on the current continuum and are not calibrated confidence intervals.
Masked and rejected pixels always receive zero.
For AFS, `include_vertices=True` forces the envelope vertices to one.

## 4. Update and check convergence

If continuum membership were known, an indicator $I_i$ would switch each pixel's loss on or off.
For the next update, replace that indicator by its conditional mean, $E[I_i\mid z_i]=p_i$.
With probabilities held fixed, the fitting objective becomes

$$
\sum_i p_i\,\rho\left(\frac{y_i-B_i}{\sigma_i}\right)+R(B).
$$

Only the continuum component contributes to this update.
Absorption and contamination affect the probabilities.
This is an iterative reweighting scheme; it does not maximize the full mixture likelihood.

Keep pixels with $p_i\ge10^{-4}$.
Let $v_i=(\operatorname{median}(\sigma)/\sigma_i)^2$, using the retained pixels for the median.
A small numerical floor of $\sqrt{\epsilon_{\rm machine}}\max(y_{\rm valid})$ prevents division by zero.

The two methods differ in the loss and penalty:

- [Enhanced AFS](afs/enhanced.md) uses $\rho(z)=z^2$ and a [Whittaker penalty](afs/classic.md#alternative-smoothers) on second differences by default, with relative data weights $p_i v_i$.
- [Enhanced ALSFS](alsfs/enhanced.md) uses the [laboratory model](alsfs/classic.md#continuum-model-and-objective) with $R=0$ and $\rho(z)=2(\sqrt{1+z^2}-1)$, giving effective weights $p_i v_i/\sqrt{1+z_i^2}$.

Recompute probabilities from all usable pixels after each fit.
Stop when the largest fractional change in the continuum falls below $10^{-5}$, or after 80 updates.
`continuum_probability` records the probabilities used for the last update.
The returned `continuum_mask` marks pixels with nonzero fitting weight.

## Shared and method-specific steps

| Step | Enhanced AFS | Enhanced ALSFS |
| --- | --- | --- |
| Initial selection | Noise-aware window thresholds | Noise-aware window thresholds plus the order-wide cutoff |
| Continuum probability | Three-population mixture | Same model |
| Final objective | Quadratic loss with a Whittaker penalty | Laboratory model with soft-L1 loss |
| Relative data weight | $p_i v_i$ | $p_i v_i/\sqrt{1+z_i^2}$ |

## Does refinement preserve line strengths?

Run `python -m examples.validate_enhanced` from the repository root. The method pages compare two stages of enhanced fitting. This check compares **classic → enhanced** on the same spectra.

Each case uses 20 simulated orders with ten randomly varied absorption lines and noise that changes across the order. The fits estimate noise unless indicated. The check integrates the normalized flux deficit within four Gaussian widths of each line and compares it with the noiseless value in the same window. In crowded spectra this includes all blends in the window.

| Case | AFS continuum RMS (%) | ALSFS continuum RMS (%) | AFS mean absolute equivalent-width error (mÅ) | ALSFS mean absolute equivalent-width error (mÅ) |
| --- | ---: | ---: | ---: | ---: |
| Separated lines, supplied errors | 1.948 → 0.116 | 2.021 → 0.063 | 7.52 → 0.72 | 7.89 → 0.71 |
| Separated lines, estimated noise | 1.948 → 0.118 | 2.021 → 0.062 | 7.52 → 0.72 | 7.89 → 0.70 |
| 2.5% sinusoidal deviation from the laboratory model | 1.947 → 0.124 | 2.686 → 1.945 | 7.51 → 0.73 | 8.82 → 6.22 |
| Correlated noise | 1.865 → 0.353 | 1.985 → 0.220 | 7.10 → 1.53 | 7.67 → 1.31 |
| 140 additional lines | 2.040 → 2.098 | 0.928 → 1.347 | 4.98 → 6.30 | 2.81 → 4.33 |

Both enhanced methods reduced equivalent-width error in all 20 separated-line trials with estimated noise. With 140 additional lines, enhanced AFS improved only 4 of 20 orders and enhanced ALSFS improved 6. All refits converged.

### Injecting a line into the example order

The [injection example](../gallery/plot_injection.py) shows each position separately. Check the dataset label: the synthetic order can reverse the ranking in the observed benchmark. A small median can hide a large error at the wavelength of interest.

The script also adds a 15% deep Gaussian absorption line at 12 positions, one at a time.
It compares the change in equivalent width after refitting with the change expected if the original continuum stayed fixed.
This tests sensitivity to an added line.
The true continuum of the observation is unknown.

The table below reports the original observed example order from Xu et al., which is not redistributed with pyAFS.
Fetch `ExampleSpectrum.csv` and `LabSource.csv` into `examples/data/` as described in [Example data](project.md#example-data) to reproduce it; without those files, the script uses the synthetic example order.

| Gaussian width σ | AFS median absolute relative error, classic → enhanced | ALSFS median absolute relative error, classic → enhanced |
| --- | ---: | ---: |
| 0.06 Å | 0.179% → 2.627% | 0.003% → 0.596% |
| 0.60 Å | 26.223% → 35.324% | 4.202% → 4.449% |

On this observed example order, classic mode preserved the injected signal more closely by this measure.
Before using enhanced mode for line measurements, repeat the injection test at representative wavelengths and widths.

## When the continuum is hidden

If absorption covers the whole order, a lower continuum and stronger absorption can explain the same drop in flux. Reweighting alone cannot distinguish them.
[Xu et al. (2019)](https://arxiv.org/abs/1904.10065) describe how to transfer the continuum level from a less affected order through overlapping wavelengths (§2.4.3).
[Casey et al. (2026)](https://arxiv.org/abs/2601.19973) use theoretical spectra to constrain stellar and telluric absorption while fitting the continuum and instrument response jointly.
Both approaches bring in information beyond the single order that pyAFS fits.

For repeated observations of α Centauri A at S/N above 100, Casey et al. report 0.22% scatter in the 95th percentile of normalized flux (§IV, Fig. 4). This measures repeatability. The pyAFS simulations measure error against a known continuum. A fit can repeat the same bias across observations, so these percentages cannot rank the methods.
