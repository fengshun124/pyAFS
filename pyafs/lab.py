"""Lab-source continuum models for the selected science pixels."""

import warnings

import numpy as np
from scipy.optimize import least_squares

_MAX_EVALUATIONS = 500


def _classic_parameters(design, target):
    """Reproduce the three-parameter optim() search used in ALSFS.R.

    R's Nelder-Mead variant contracts even after a successful reflection
    unless it improves the best vertex. Its starting simplex and stopping
    rule matter here because the wavelength column is far from centered.
    See R's src/appl/optim.c (nmmin), R Core Team, GPL.
    """

    def cost(beta):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            residual = target / (design @ beta) - 1
            value = residual @ residual
        return value if np.isfinite(value) else 1e35

    simplex = np.tile([0.0, 1.0, 0.0], (4, 1))
    simplex[1:] += 0.1 * np.eye(3)
    scores = np.array([cost(p) for p in simplex])
    tol = np.sqrt(np.finfo(float).eps)
    cutoff = tol * (scores[0] + tol)
    evaluations = 4
    while True:
        best, worst = np.argmin(scores), np.argmax(scores)
        if scores[worst] <= scores[best] + cutoff:
            return simplex[best]
        if evaluations >= _MAX_EVALUATIONS:
            warnings.warn(
                f"Classic ALSFS did not converge after {evaluations} evaluations; "
                "returning the best available fit.",
                RuntimeWarning,
                stacklevel=6,
            )
            return simplex[best]
        # Retain R's summation order for the centroid.
        center = -simplex[worst]
        for point in simplex:
            center += point
        center /= 3
        reflected = 2 * center - simplex[worst]
        score = cost(reflected)
        evaluations += 2
        if score < scores[best]:
            expanded = 2 * reflected - center
            expanded_score = cost(expanded)
            if expanded_score < score:
                reflected, score = expanded, expanded_score
            simplex[worst], scores[worst] = reflected, score
            continue
        improved = score < scores[worst]
        if improved:
            simplex[worst], scores[worst] = reflected, score
        contracted = (simplex[worst] + center) / 2
        score = cost(contracted)
        if score < scores[worst]:
            simplex[worst], scores[worst] = contracted, score
        elif not improved:
            for i in range(4):
                if i != best:
                    simplex[i] = simplex[best] + (simplex[i] - simplex[best]) / 2
                    scores[i] = cost(simplex[i])
                    evaluations += 1


def fit_lab(x, y, lab, valid, selected, noise, mode, probability=None):
    """Fit a + b * lab + c * wavelength; return coefficients in input units."""
    if selected.sum() < 3:
        raise ValueError("Too few ALSFS pixels; lower quantile or check mask")
    width = np.ptp(x)
    midpoint = x[0] + width / 2
    lab_peak = lab[valid].max()
    reference = lab / lab_peak
    design = np.column_stack((np.ones_like(x), reference, (x - midpoint) / width))
    sample = design[selected]
    if np.linalg.matrix_rank(sample) < 3:
        raise ValueError(
            "The selected lab_flux values cannot be constant or linear in wavelength"
        )
    peak = y[valid].max()
    if mode == "classic":
        scale = width / 10 / peak
        scaled = y * scale
        light = reference * scaled[valid].max()
        raw = np.column_stack((np.ones_like(x), light, x))
        a, b, c = _classic_parameters(raw[selected], scaled[selected])
        blaze = (a + b * light + c * x) / scale
        coefficients = (a / scale, b * peak / lab_peak, c / scale)
        weights = np.ones(selected.sum())
    else:
        # Center the wavelength and fit in relative flux units. A floor
        # keeps noiseless synthetic orders well-defined when MAD is zero.
        target = y[selected] / peak
        sigma = np.maximum(noise[selected] / peak, np.sqrt(np.finfo(float).eps))
        jac = sample / sigma[:, None]
        p = 1.0 if probability is None else probability[selected]

        # Weight the loss itself: scaling the residual by sqrt(p) would
        # also change the point at which soft L1 begins to downweight it.
        def loss(squared):
            root = np.sqrt(1 + squared)
            return np.array(
                [2 * p * squared / (root + 1), p / root, -0.5 * p / root**3]
            )

        start = np.linalg.lstsq(sample, target, rcond=None)[0]
        fit = least_squares(
            lambda p: (sample @ p - target) / sigma,
            start,
            jac=lambda p: jac.copy(),
            loss=loss,
            x_scale="jac",
        )
        if not fit.success:
            raise ValueError(f"Robust lab fit failed: {fit.message}")
        blaze = (design @ fit.x) * peak
        a, b, c = fit.x * peak
        coefficients = (a - c * midpoint / width, b / lab_peak, c / width)
        weights = p * (np.median(sigma) / sigma) ** 2 / np.hypot(1, fit.fun)
    if not np.all(np.isfinite(blaze) & (blaze > 0)):
        raise ValueError(
            "Nonpositive or invalid lab continuum; check reference and mask"
        )
    return blaze, tuple(map(float, coefficients)), weights
