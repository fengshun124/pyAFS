"""Numerical stages of a single-order fit. All indices refer to input pixels."""

from itertools import pairwise

import numpy as np
from scipy.interpolate import UnivariateSpline
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, savgol_filter
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, QhullError
from scipy.special import ndtri

from .config import LoessConfig, SplineConfig


def preprocess(x, y, valid, err, cfg):
    # Fill masked samples for local filtering only; their weights stay zero.
    work = np.interp(x, x[valid], y[valid])
    if err is None:
        # Third differences remove local quadratic trends. Independent noise
        # is amplified by ||[-1, 3, -3, 1]|| = sqrt(20). Exclude masked gaps.
        consecutive = np.convolve(valid.astype(int), np.ones(4), "valid") == 4
        delta = np.diff(work, n=3)[consecutive]
        if delta.size < 3:
            delta = np.diff(work[valid])
            factor = np.sqrt(2)
        else:
            factor = np.sqrt(20)
        sigma = 1.4826 * np.median(abs(delta - np.median(delta))) / factor
        noise = np.full_like(x, sigma)
    else:
        noise = np.interp(x, x[valid], err[valid])
    outliers = np.zeros_like(valid)
    if hp := cfg.outlier:
        median = median_filter(work, size=hp.window, mode="nearest")
        residual = work - median
        mad = median_filter(abs(residual), size=hp.window, mode="nearest")
        threshold = hp.sigma * np.maximum(1.4826 * mad, noise)
        max_width = 1.8
        if cfg.resolving_power:
            max_width = 0.8 * x / (cfg.resolving_power * np.gradient(x))
        peaks, _ = find_peaks(residual, height=threshold, width=(None, max_width))
        outliers[peaks] = valid[peaks] & (residual[peaks] > 0)
        keep = valid & ~outliers
        work = np.interp(x, x[keep], y[keep])
    if sg := cfg.denoise:
        work = savgol_filter(work, sg.window, sg.degree)
    return work, noise, outliers


def envelope(x, y, valid, cfg):
    """Extract the upper oriented boundary directly from Delaunay edges."""
    ids = np.flatnonzero(valid)
    if len(ids) < 4 or y[ids].max() <= 0:
        raise ValueError("Need at least four usable samples and a positive maximum")
    scale = np.ptp(x) / (10 * y[ids].max())
    points = np.column_stack((x[ids] - x[ids[0]], y[ids] * scale))
    if np.linalg.matrix_rank(points - points[0]) < 2:
        return ids, y.copy(), np.empty((0, 2), dtype=int)
    try:
        tri = Delaunay(points)
    except QhullError as exc:
        raise ValueError(
            "Cannot triangulate this order; check wavelength and flux scales"
        ) from exc
    a, b, c = points[tri.simplices].transpose(1, 0, 2)
    sides = [np.linalg.norm(edge, axis=1) for edge in (a - b, b - c, c - a)]
    twice_area = abs(np.linalg.det(np.stack((a - b, c - b), axis=1)))
    inside = np.prod(sides, axis=0) < 2 * cfg.alpha_radius * twice_area
    boundary = inside[:, None] & ((tri.neighbors < 0) | ~inside[tri.neighbors])
    i, j = np.where(boundary)
    if not i.size:
        raise ValueError("Empty alpha shape; increase alpha_radius")
    start = tri.simplices[i, (j + 1) % 3]
    end = tri.simplices[i, (j + 2) % 3]
    upper = start > end  # counterclockwise triangles: upper edges point left
    vertices = np.union1d(start[upper], end[upper])
    right = len(ids) - 1
    if cfg.mode == "classic" and right in vertices:
        # AFS.R removes pixel n from the loop *before* finding its right extreme.
        vertices = np.union1d(vertices[vertices != right], [max(start[start != right])])
    vertices = ids[vertices]
    if vertices.size < 2:
        raise ValueError("Too few envelope vertices; increase alpha_radius")
    values = np.interp(x, x[vertices], y[vertices])
    if cfg.mode == "classic":
        # Upstream's strict 'i < Wa' lookup fails past the final vertex.
        values[vertices[-1] : ids[-1]] = np.nan
        values[ids[-1]] = y[ids[-1]]
    return vertices, values, ids[np.column_stack((start[~upper], end[~upper]))]


def _loess(x, y, grid, weights, cfg):
    """Direct local polynomial prediction on a sorted one-dimensional grid."""
    k = min(len(x), max(cfg.degree + 3, int(len(x) * cfg.span)))
    # The nearest k points change when crossing the midpoint of x[i], x[i+k].
    starts = np.searchsorted((x[:-k] + x[k:]) / 2, grid)
    result = np.empty_like(grid)
    for i, start in enumerate(starts):
        window = slice(start, start + k)
        t = x[window] - grid[i]
        t /= max(abs(t[0]), abs(t[-1]))
        w = np.sqrt(weights[window] * (1 - abs(t) ** 3) ** 3)
        design = np.vander(t, cfg.degree + 1, increasing=True)
        coefficients, *_ = np.linalg.lstsq(
            w[:, None] * design, w * y[window], rcond=None
        )
        result[i] = coefficients[0]
    return result


def smooth(x, values, weights, method):
    """Predict on the original grid; zero weights exclude pixels from fitting."""
    use = weights > 0
    n = len(x)
    if use.sum() < 2:
        raise ValueError("Too few continuum pixels; lower quantile or increase radius")
    if np.ptp(values[use]) == 0:
        if values[use][0] <= 0:
            raise ValueError("Continuum must be positive")
        return np.full_like(x, values[use][0])
    if isinstance(method, LoessConfig):
        if use.sum() < method.degree + 3:
            raise ValueError("Too few samples for LOESS; lower quantile or degree")
        fit = _loess(x[use], values[use], x, weights[use], method)
    elif isinstance(method, SplineConfig):
        if use.sum() <= method.degree:
            raise ValueError("Too few samples for spline degree")
        fit = UnivariateSpline(
            x[use], values[use], w=np.sqrt(weights[use]), k=method.degree, s=method.s
        )(x)
    else:
        # Whittaker penalty in detector pixel coordinates, including missing pixels.
        coeff = [1, -2, 1] if method.order == 2 else [-1, 1]
        d = diags(coeff, range(len(coeff)), shape=(n - method.order, n), dtype=float)
        system = diags(weights) + method.smoothness * (d.T @ d)
        fit = spsolve(system.tocsc(), weights * np.where(use, values, 0))
    if not np.all(np.isfinite(fit) & (fit > 0)):
        raise ValueError("Nonpositive or invalid continuum; check smoothing and mask")
    return fit


def select(vertices, ratio, noise_ratio, valid, cfg):
    selected = np.zeros_like(valid)
    thresholds = []
    for left, right in pairwise(vertices):
        sl = slice(left, right + 1)
        values = ratio[sl][valid[sl]]
        cutoff = np.quantile(values, cfg.quantile)
        if cfg.selection_method == "noise_aware":
            # Relax the upper-tail threshold towards the local continuum.
            # Bound the correction at the empirical resolution of this window.
            q = np.clip(cfg.quantile, 0.5, 1 - 0.5 / len(values))
            cutoff -= (ndtri(q) + 1) * np.median(noise_ratio[sl][valid[sl]])
        thresholds.append(cutoff)
        selected[sl] |= valid[sl] & (ratio[sl] >= cutoff)
    if cfg.include_vertices:
        selected[vertices] = True
    return selected, np.asarray(thresholds)
