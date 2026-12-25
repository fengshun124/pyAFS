"""Normalize one spectral order."""

from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .config import AFSConfig, Mode, Selection, SmoothingMethod
from .fitting import envelope, preprocess, refine, select, smooth
from .result import AFSDiagnostics, AFSResult


def afs(
    wvl: ArrayLike,
    flux: ArrayLike,
    flux_err: ArrayLike | None = None,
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
    flux : array_like
        Observed spectral flux at each wavelength. Nonfinite values do not enter the fit.
    flux_err : array_like, optional
        Positive uncertainties in flux units. Enhanced mode also uses them to weight
        the final fit.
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
    selection_method : {"auto", "quantile", "noise_aware", "probabilistic"}
        Enhanced mode refines a noise-aware seed using continuum probabilities.
        Use ``"noise_aware"`` to stop after the seed fit.
    initial_smoothing, final_smoothing : {"auto", "loess", "spline", "whittaker"}
        Fit the envelope and selected fluxes, respectively. Both presets start with
        LOESS. Enhanced mode finishes with a Whittaker fit.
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
    cfg = _config(
        config,
        mode=mode,
        alpha_radius=alpha_radius,
        quantile=quantile,
        span=span,
        resolving_power=resolving_power,
        include_vertices=include_vertices,
        outlier=outlier_method,
        denoise=denoise_method,
        selection_method=selection_method,
        initial_smoothing=initial_smoothing,
        final_smoothing=final_smoothing,
    )
    return _fit_order(wvl, flux, flux_err, mask, cfg, plot)


def _config(config, **keywords):
    # None explicitly disables filters. Other optional arguments use it as a sentinel.
    methods = {
        "outlier",
        "denoise",
        "selection_method",
        "initial_smoothing",
        "final_smoothing",
    }
    options = {
        key: value
        for key, value in keywords.items()
        if (value != "auto" if key in methods else value is not None)
    }
    if config is not None and options:
        raise ValueError("Pass config or algorithm keywords, not both")
    return config if config is not None else AFSConfig(**options)


def alsfs(
    wvl: ArrayLike,
    flux: ArrayLike,
    flux_err: ArrayLike | None = None,
    *,
    lab_flux: ArrayLike,
    lab_wvl: ArrayLike | None = None,
    mode: Mode | None = None,
    alpha_radius: float | None = None,
    quantile: float | None = None,
    span: float | None = None,
    mask: ArrayLike | None = None,
    outlier_method: Literal["auto", "hampel"] | None = "auto",
    denoise_method: Literal["auto", "savgol"] | None = "auto",
    selection_method: Selection = "auto",
    initial_smoothing: SmoothingMethod = "auto",
    resolving_power: float | None = None,
    include_vertices: bool | None = None,
    config: AFSConfig | None = None,
    plot: bool | str | Path = False,
) -> AFSResult:
    """Normalize one order with a matching laboratory reference spectrum.

    Parameters
    ----------
    wvl, flux : array_like
        Increasing wavelengths in angstroms and observed science flux.
    flux_err : array_like, optional
        Science uncertainties. Enhanced mode uses them to scale the residuals.
    lab_flux : array_like
        Required keyword. Positive finite laboratory flux on the same grid.
    lab_wvl : array_like, optional
        Supply reference wavelengths to verify exact alignment. No resampling.
    mode : {"classic", "enhanced"}
        Classic follows ALSFS.R. Enhanced uses spike rejection, noise-aware
        selection and robust regression of science flux on the reference.
    alpha_radius, quantile, span : float, optional
        Alpha radius, window quantile in [0.5, 1], and initial LOESS span.
    mask : array_like, optional
        True excludes a science pixel from fitting, preserving its output position.
    outlier_method : {"auto", "hampel", None}
        Reject narrow positive spikes. Automatic only in enhanced mode.
    denoise_method : {"auto", "savgol", None}
        Filter the working spectrum only. Off by default.
    initial_smoothing : {"auto", "loess", "spline", "whittaker"}
        Smooth the envelope. Defaults to LOESS.
    include_vertices : bool, optional
        Force all upper vertices into the fit, overriding both selection cutoffs.
    config : AFSConfig, optional
        Use instead of algorithm keywords. Leave final_smoothing at "auto".
    selection_method : {"auto", "quantile", "noise_aware", "probabilistic"}
        Enhanced mode uses the global cutoff only to initialize the probabilistic
        fit. Choose ``"noise_aware"`` to keep the cutoff throughout.
    resolving_power : float, optional
        Instrument resolving power for enhanced spike rejection.
    plot : bool or path
        True displays the process. A directory saves ``alsfs_process.png``.

    Returns
    -------
    AFSResult
        The fitted continuum, normalized spectrum, masks and diagnostics.

    Raises
    ------
    ValueError
        For invalid inputs, an underdetermined fit or a nonpositive continuum.
    """
    if lab_flux is None:
        raise ValueError("ALSFS requires lab_flux")
    cfg = _config(
        config,
        mode=mode,
        alpha_radius=alpha_radius,
        quantile=quantile,
        span=span,
        resolving_power=resolving_power,
        include_vertices=include_vertices,
        outlier=outlier_method,
        denoise=denoise_method,
        selection_method=selection_method,
        initial_smoothing=initial_smoothing,
    )
    return _fit_order(wvl, flux, flux_err, mask, cfg, plot, lab_flux, lab_wvl)


def _fit_order(wvl, flux, flux_err, mask, config, plot, lab_flux=None, lab_wvl=None):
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
    algorithm = "alsfs" if lab_flux is not None else "afs"
    cfg = config.resolve(float(np.ptp(x)), algorithm=algorithm)

    def vector(data, name, dtype=float):
        a = np.array(data, dtype=dtype, copy=True)
        if a.shape != x.shape:
            raise ValueError(f"{name} must match wvl shape")
        return a

    y = vector(flux, "flux")
    lab = None
    if lab_flux is not None:
        lab = vector(lab_flux, "lab_flux")
        if not np.all(np.isfinite(lab) & (lab > 0)):
            raise ValueError("lab_flux must be positive and finite on the entire grid")
        if lab_wvl is not None and not np.array_equal(x, vector(lab_wvl, "lab_wvl")):
            raise ValueError("lab_wvl must match wvl exactly")
    err = None if flux_err is None else vector(flux_err, "flux_err")
    valid = np.isfinite(y)
    if mask is not None:
        valid &= ~vector(mask, "mask", bool)
    if err is not None and not np.all(np.isfinite(err[valid]) & (err[valid] > 0)):
        raise ValueError("Unmasked flux_err must be positive and finite")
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
    ratio = work / initial
    floor = (
        None if lab is None else float(np.quantile(ratio[valid], 2 * cfg.quantile - 1))
    )
    seed, thresholds = select(vertices, ratio, noise / initial, valid, cfg, floor)
    probabilistic = cfg.selection_method == "probabilistic"
    sigma = np.maximum(noise, np.sqrt(np.finfo(float).eps) * y[valid].max())

    def fit_selected(selected, probability=None):
        weights = selected.astype(float)
        coefficients = None
        if lab is not None:
            from .lab import fit_lab

            blaze, coefficients, weights[selected] = fit_lab(
                x, y, lab, valid, selected, sigma, cfg.mode, probability
            )
        else:
            if probability is not None:
                weights *= probability
            if cfg.mode == "enhanced" and selected.any():
                weights[selected] *= (np.median(sigma[selected]) / sigma[selected]) ** 2
            blaze = smooth(x, y, weights, cfg.final_smoothing)
        return blaze, coefficients, weights

    candidates = seed
    blaze, coefficients, weights = fit_selected(seed)
    probability, converged, iterations = None, None, 0
    if probabilistic:
        (blaze, coefficients, weights), probability, iterations, converged = refine(
            fit_selected,
            y,
            blaze,
            sigma,
            valid,
            forced=vertices if cfg.include_vertices else None,
            minimum=3 if lab is not None else 2,
        )
        candidates = weights > 0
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
        floor,
        coefficients,
        seed_mask=seed if probabilistic else None,
        continuum_probability=probability,
        refinement_iterations=iterations,
        refinement_converged=converged,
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
        algorithm=algorithm,
    )
    if plot:
        from matplotlib import pyplot as plt

        fig = result.plot_process()
        if plot is True:
            plt.show()
        else:
            directory = Path(plot)
            directory.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                directory
                / ("alsfs_process.png" if lab is not None else "afs_process.png")
            )
            plt.close(fig)
    return result
