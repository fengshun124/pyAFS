# Classical AFS

Classical AFS follows [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
It estimates the continuum from the upper envelope of the observed order and fits only selected pixels.
For the experimental extension, see [Enhanced AFS](enhanced.md).

Broad absorption can pull the upper envelope down even when the normalized spectrum looks plausible ([Xu et al. (2019)](https://arxiv.org/abs/1904.10065), §2.4.2). Check whether the normalized flux returns to the same continuum level on both sides of the feature. The [line injection example](../../gallery/plot_injection.py) shows how a change in width affects recovery.

## Fit the example spectrum

Run this example from the repository root after saving the upstream observed [example order](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) to `examples/data/` as described in [Example data](../project.md#example-data).

```python
import pandas as pd
from pyafs import afs

order = pd.read_csv("examples/data/ExampleSpectrum.csv")
wvl = order["wv"]
flux = order["intens"]
classic = afs(wvl, flux)
print(classic)
```

```text
AFSResult(mode='classic', pixels=6200, vertices=73, selected=304)
```

Of the 6,200 input pixels, the classic fit identifies 73 envelope vertices and selects 304 continuum pixels.
The vertices define the windows where pyAFS selects pixels for the final fit.

## Upper envelope

Let $\lambda_i$ and $y_i$ denote wavelength and flux.
Write $\Delta\lambda$ for the wavelength range of the order.
For the default classic fit, pyAFS scales flux and sets the radius as follows:

$$
u = \frac{\Delta\lambda}{10\max_i y_i}, \qquad
z_i = u y_i, \qquad \alpha = \frac{\Delta\lambda}{6}.
$$

pyAFS uses Delaunay triangulation on the points $(\lambda_i,z_i)$ and retains triangles with circumradius below $\alpha$.
It identifies upper boundary edges by their orientation and interpolates linearly between vertices.
The returned envelope uses the original flux units.

## Selection and normalization

Quadratic local regression (LOESS) smooths the envelope to obtain $B_1$.
For each pair of adjacent vertices, let $W_j$ contain the valid pixels between them, including both endpoints.
The classic fit uses the ratio $r_i=y_i/B_1(\lambda_i)$ to select pixels:

$$
S = \bigcup_j \{ i \in W_j : r_i \ge Q_q(\{r_k:k\in W_j\}) \}.
$$

Here $Q_q$ is the sample quantile, with $q=0.95$ by default.
The second regression fits the original flux values at indices in $S$ and predicts $B_2$ at every input wavelength.
The normalized flux is $f_i=y_i/B_2(\lambda_i)$.

Both regressions use tricube distance weights and a default span of 0.25.
The second span refers to the selected sample, so its wavelength width can vary across the order.

## Alternative smoothers

Set `initial_smoothing` and `final_smoothing` independently.
The spline option fits a univariate spline in wavelength.
The Whittaker option minimizes

$$
\sum_i w_i(y_i-b_i)^2 + \rho\sum_i(\Delta^p b_i)^2.
$$

Here $\Delta^p$ denotes differences of order $p$ in detector pixels.
`WhittakerConfig` defaults to $p=2$ and $\rho=10^6$.
The final fit assigns zero weight to unselected pixels.
[Enhanced AFS](enhanced.md) combines relative inverse variances with estimated continuum probabilities in this penalty.

## Adjust the classic fit

Change one parameter at a time.
This example lowers the selection threshold while keeping both LOESS spans fixed.

```python
lower = afs(wvl, flux, quantile=0.90)
print(classic.continuum_mask.sum(), lower.continuum_mask.sum())
classic.plot_comparison(lower, labels=("q = 0.95", "q = 0.90")).savefig("quantile.pdf")
```

| Parameter | Default | Effect |
| --- | --- | --- |
| `alpha_radius` | Wavelength range divided by 6 | Sets the radius in the scaled wavelength and flux plane. A larger radius admits more triangles. |
| `quantile` | `0.95` | Sets the quantile within each window. Lower values admit more candidates, including possible absorption features. The range is 0 to 1 inclusive. |
| `span` | `0.25` | Sets the fraction of available samples in each LOESS neighborhood. Larger values smooth over more samples. Use a value greater than 0 and at most 1. |
| `include_vertices` | `False` | Set `True` to include every upper vertex in the final fit, even below the threshold. |

Each window includes both endpoints.
If either adjacent window selects a shared endpoint, the final fit uses that pixel once.
The initial continuum determines the selection ratio.
The final fit uses the original flux values at the selected pixels.

## Inspect the fit

```python
classic.plot_process().savefig("classic.pdf")
classic.plot_selection(show_windows=True, xlim=(5000, 5020)).savefig("selection.pdf")
```

The [shared user guide](../user-guide.md#inspect-the-fit) explains the plot stages.

## Agreement with the original implementation

The classic algorithm was checked against the original R implementation on the observed example order from Xu et al.
The default classic fit reproduced all 73 vertices and 304 selected pixels from [AFS.R](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R).
The normalized spectra differed by about $9.2\times10^{-16}$ RMS.

The comparison covers this observed example order.
Short orders and disconnected boundaries can give different results.
