# Classical ALSFS

Classical ALSFS uses the same upper envelope and initial regression as [classical AFS](../afs/classic.md).
It differs in pixel selection and in the model used for the final continuum.
For the experimental extension, see [Enhanced ALSFS](enhanced.md).

A laboratory reference can constrain the shape across a broad line. If absorption covers the order, the absolute level remains ambiguous. [Xu et al. (2019)](https://arxiv.org/abs/1904.10065) use neighboring orders to supply that information (§2.4.3). Check [where the single-order fit falls short](../enhanced-framework.md#when-the-continuum-is-hidden) before measuring line strengths.

## Selection

Classic mode keeps a pixel only if its ratio $r_i=y_i/B_1(\lambda_i)$ meets both the local window threshold and the order-wide quantile $Q_{2q-1}$.
At the default $q=0.95$, the global cutoff is the 90th percentile of valid ratios.
`diagnostics.global_threshold` stores this cutoff.
`quantile` defaults to 0.95 and must be between 0.5 and 1.

## Continuum model and objective

For laboratory flux $l_i$, the continuum model is $B_i=a+b l_i+c\lambda_i$.
Following [ALSFS.R](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/ALSFS.R), classic mode scales the laboratory peak to the scaled science peak and uses Nelder–Mead to minimize

$$
\sum_{i\in S} (y_i/B_i-1)^2.
$$

The numerator is the **science flux**, as in the authors' code.
The printed objective in Algorithm 2 of [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) uses $l_i$ there.
The returned coefficients use the original input units.
Both peaks use only valid pixels. Masked laboratory values still enter the model
at their own output wavelengths. They do not set the scale or influence the fitted coefficients.
If the optimizer reaches its evaluation limit before convergence, pyAFS emits a
`RuntimeWarning` and returns the best fit found. Inspect the continuum before using it.

## Agreement with the original implementation

The classic algorithm was checked against the original R implementation on the observed example order from Xu et al.
Classic ALSFS reproduced the 223 selected pixels from ALSFS.R.
The maximum absolute difference in normalized flux was below $6\times10^{-15}$ at the default settings.

The comparison covers this observed example order.
Short orders and disconnected boundaries can give different results.
