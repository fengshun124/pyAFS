# How pyAFS estimates the continuum

The classic preset follows [Xu et. al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
The upper envelope determines where pyAFS looks for continuum pixels.
Only the selected intensities enter the final fit.

## Upper envelope

Let $\lambda_i$ and $y_i$ denote wavelength and intensity. Write $\Delta\lambda$ for the wavelength range of the order.
For the default classic fit, pyAFS scales intensity and sets the radius as follows:

$$
u = \frac{\Delta\lambda}{10\max_i y_i}, \qquad
z_i = u y_i, \qquad \alpha = \frac{\Delta\lambda}{6}.
$$

pyAFS triangulates the points $(\lambda_i,z_i)$ and retains triangles with circumradius below $\alpha$.
It identifies upper boundary edges by their orientation and interpolates linearly between vertices.
The returned envelope uses the original intensity units.

## Selection and normalization

Quadratic local regression (LOESS) smooths the envelope to obtain $B_1$.
For each pair of adjacent vertices, let $W_j$ contain the valid pixels between them, including both endpoints.
The classic fit uses the ratio $r_i=y_i/B_1(\lambda_i)$ to select pixels:

$$
S = \bigcup_j \{ i \in W_j : r_i \ge Q_q(\{r_k:k\in W_j\}) \}.
$$

Here $Q_q$ is the sample quantile, with $q=0.95$ by default.
The second regression fits the original intensities at indices in $S$ and predicts $B_2$ at every input wavelength.
The normalized flux is $f_i=y_i/B_2(\lambda_i)$.

Both regressions use tricube distance weights and a default span of 0.25.
The second span refers to the selected sample, so its wavelength width can vary across the order.

## Alternative smoothers

Set `initial_smoothing` and `final_smoothing` independently.
The spline option fits a univariate spline in wavelength. The Whittaker option minimizes

$$
\sum_i w_i(y_i-b_i)^2 + \rho\sum_i(\Delta^p b_i)^2.
$$

Here $\Delta^p$ denotes differences of order $p$ in detector pixels.
`WhittakerConfig` defaults to $p=2$ and $\rho=10^6$.
The final fit assigns zero weight to unselected pixels. With supplied errors, enhanced mode uses relative inverse variances for the selected pixels.
The [user guide](user-guide.md#evaluate-the-enhanced-fit) explains how the enhanced preset handles noise and spikes.

## Agreement with R

On the bundled order, the default classic fit reproduced all 73 vertices and 304 selected pixels from [AFS.R](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R).
The normalized spectra differed by about $9.2\times10^{-16}$ RMS.
The comparison covers this order. Short orders and disconnected boundaries can give different results.
See [Testing](project.md#testing) to repeat the comparison.
