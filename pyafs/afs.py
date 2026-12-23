"""Normalize one spectral order."""

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .config import AFSConfig, Mode, Selection, SmoothingMethod
from .fitting import envelope, preprocess, select, smooth
from .result import AFSDiagnostics, AFSResult


def afs(
    wvl: ArrayLike,
    intensity: ArrayLike,
    intensity_err: ArrayLike | None = None,
    *,
    mode: Mode | None = None,
    alpha_radius: float | None = None,
    quantile: float | None = None,
    span: float | None = None,
    mask: ArrayLike | None = None,
    outlier_method: Literal["auto", "hampel"] | None = "auto",
    denoise_method: Literal["auto", "savgol"] | None = "auto",
    selection_method: Selection = "auto",
    initial_smoothing: SmoothingMethod = "auto",
    final_smoothing: SmoothingMethod = "auto",
    resolving_power: float | None = None,
    include_vertices: bool | None = None,
    config: AFSConfig | None = None,
    plot: bool | str | Path = False,
) -> AFSResult:
    """Fit one order in increasing wavelength order, preserving the input grid.

    Parameters
    ----------
    wvl : array_like
        Strictly increasing finite wavelengths in angstroms.
    intensity : array_like
        Observed intensity at each wavelength. Nonfinite values do not enter the fit.
    intensity_err : array_like, optional
        Positive uncertainties in intensity units. Enhanced mode also uses them
        to weight the final fit.
    mode : {"classic", "enhanced"}, optional
        Classic follows the R algorithm by default. Enhanced changes the
        right boundary, spike filter, pixel selection and final smoother.
    alpha_radius : float, optional
        Positive radius in scaled coordinates. Defaults to one sixth of the
        wavelength range.
    quantile : float, optional
        Window quantile in [0, 1]. Defaults to 0.95.
    span : float, optional
        Fraction of samples for each local regression. Defaults to 0.25.
    mask : array_like, optional
        True entries exclude pixels from fitting but preserve their output positions.
    outlier_method : {"auto", "hampel", None}
        Reject narrow positive spikes. Automatic only in enhanced mode.
    denoise_method : {"auto", "savgol", None}
        Filter only the working spectrum. Both presets disable this by default.
    selection_method : {"auto", "quantile", "noise_aware"}
        Use the window quantile or lower the threshold according to noise.
    initial_smoothing, final_smoothing : {"auto", "loess", "spline", "whittaker"}
        Fit the envelope and selected intensities, respectively. Both presets
        start with LOESS. Enhanced mode finishes with a Whittaker fit.
    resolving_power : float, optional
        Instrument resolving power for the spike width limit.
    include_vertices : bool, optional
        Add all upper vertices to the final fit. Defaults to False.
    config : AFSConfig, optional
        Reusable settings. Supply algorithm keywords or a configuration, not both.
    plot : bool or path
        True displays the process. A directory saves ``afs_process.png``.

    Returns
    -------
    AFSResult
        Continuum, normalized flux, masks and diagnostics on the input grid.

    Raises
    ------
    ValueError
        If input values are invalid or the fit lacks sufficient support.
    """
    options = {
        "mode": mode,
        "alpha_radius": alpha_radius,
        "quantile": quantile,
        "span": span,
        "resolving_power": resolving_power,
        "include_vertices": include_vertices,
    }
    options = {k: v for k, v in options.items() if v is not None}
    methods = {
        "outlier": outlier_method,
        "denoise": denoise_method,
        "selection_method": selection_method,
        "initial_smoothing": initial_smoothing,
        "final_smoothing": final_smoothing,
    }
    options.update({k: v for k, v in methods.items() if v != "auto"})
    if config is not None and options:
        raise ValueError("Pass config or algorithm keywords, not both")
    x = np.array(wvl, dtype=float, copy=True)
    if (
        x.ndim != 1
        or x.size < 4
        or not np.all(np.isfinite(x))
        or np.any(np.diff(x) <= 0)
    ):
        raise ValueError(
            "wvl must have at least four finite, strictly increasing samples"
        )
    cfg = (config or AFSConfig(**options)).resolve(float(np.ptp(x)))

    def vector(data, name, dtype=float):
        a = np.array(data, dtype=dtype, copy=True)
        if a.shape != x.shape:
            raise ValueError(f"{name} must match wvl shape")
        return a

    y = vector(intensity, "intensity")
    err = None if intensity_err is None else vector(intensity_err, "intensity_err")
    valid = np.isfinite(y)
    if mask is not None:
        valid &= ~vector(mask, "mask", bool)
    if err is not None and not np.all(np.isfinite(err[valid]) & (err[valid] > 0)):
        raise ValueError("Unmasked intensity_err must be positive and finite")
    if valid.sum() < 4:
        raise ValueError("Too few valid samples")
    work, noise, rejected = preprocess(x, y, valid, err, cfg)
    valid &= ~rejected
    vertices, upper, lower_edges = envelope(x, work, valid, cfg)
    vertex_mask = np.zeros_like(valid)
    vertex_mask[vertices] = True
    initial = smooth(
        x, upper, (valid & np.isfinite(upper)).astype(float), cfg.initial_smoothing
    )
    candidates, thresholds = select(
        vertices, work / initial, noise / initial, valid, cfg
    )
    weights = candidates.astype(float)
    if cfg.mode == "enhanced" and err is not None:
        weights[candidates] = (np.median(err[candidates]) / err[candidates]) ** 2
    blaze = smooth(x, y, weights, cfg.final_smoothing)
    diagnostics = AFSDiagnostics(
        work,
        noise,
        upper,
        vertices,
        initial,
        y / initial,
        thresholds,
        weights,
        lower_edges,
    )
    result = AFSResult(
        x,
        y,
        err,
        blaze,
        y / blaze,
        None if err is None else err / blaze,
        valid,
        rejected,
        candidates,
        vertex_mask,
        cfg,
        diagnostics,
    )
    if plot:
        from matplotlib import pyplot as plt

        fig = result.plot_process()
        if plot is True:
            plt.show()
        else:
            directory = Path(plot)
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(directory / "afs_process.png")
            plt.close(fig)
    return result
