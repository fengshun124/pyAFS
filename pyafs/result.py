"""Fitted spectra, diagnostics and comparisons on a common wavelength grid."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ._version import __version__
from .config import AFSConfig


@dataclass
class AFSDiagnostics:
    """Intermediate arrays in input units, except ratios, indices and weights.

    ``vertex_indices`` gives zero-based pixel indices. Each consecutive pair
    defines one window with one entry in ``quantile_thresholds``.
    ``lower_edges`` pairs the endpoint indices of lower boundary segments.
    ALSFS also records the order-wide ``global_threshold`` and the coefficients
    ``(a, b, c)`` of ``a + b * lab_flux + c * wvl`` in input units.
    Probabilistic fits record the initial ``seed_mask``, the last
    ``continuum_probability`` used for fitting, ``refinement_iterations``
    and ``refinement_converged``. Other fits leave both arrays unset.
    """

    working_flux: np.ndarray
    noise: np.ndarray
    alpha_envelope: np.ndarray
    vertex_indices: np.ndarray
    initial_blaze: np.ndarray
    initial_norm_flux: np.ndarray
    quantile_thresholds: np.ndarray
    continuum_weights: np.ndarray
    lower_edges: np.ndarray
    global_threshold: float | None = None
    lab_coefficients: tuple[float, float, float] | None = None
    seed_mask: np.ndarray | None = None
    continuum_probability: np.ndarray | None = None
    refinement_iterations: int = 0
    refinement_converged: bool | None = None

    @property
    def snr(self):
        """Return the initial continuum divided by the estimated noise."""
        with np.errstate(divide="ignore"):
            return self.initial_blaze / self.noise


@dataclass(eq=False, repr=False)
class AFSResult(Mapping):
    """Inspect a fit on the original grid without repeating the regression.

    Attributes
    ----------
    wvl, flux, flux_err : ndarray
        Input wavelength grid, observed spectral flux, and optional uncertainties.
    blaze : ndarray
        Final continuum in input units. Also available as ``continuum``.
    norm_flux : ndarray
        Observed flux divided by the continuum.
    norm_flux_err : ndarray or None
        Input errors divided by the continuum.
    valid_mask, outlier_mask, continuum_mask, vertex_mask : ndarray
        Flags for usable samples, rejected spikes, selected samples and vertices.
    config : AFSConfig
        Settings used for this order.
    diagnostics : AFSDiagnostics
        Intermediate estimates and selection details.
    algorithm, version : str
        Fitting method (afs or alsfs) and pyAFS version used for this result.
    """

    wvl: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray | None
    blaze: np.ndarray
    norm_flux: np.ndarray
    norm_flux_err: np.ndarray | None
    valid_mask: np.ndarray
    outlier_mask: np.ndarray
    continuum_mask: np.ndarray
    vertex_mask: np.ndarray
    config: AFSConfig
    diagnostics: AFSDiagnostics
    algorithm: str = "afs"
    version: str = __version__

    def __repr__(self):
        return (
            f"AFSResult(mode={self.config.mode!r}, pixels={len(self.wvl)}, "
            f"vertices={self.vertex_mask.sum()}, selected={self.continuum_mask.sum()})"
        )

    @property
    def continuum(self):
        return self.blaze

    def __iter__(self):
        yield from ("norm_flux", "blaze", "debug")
        if self.flux_err is not None:
            yield "norm_flux_err"

    def __len__(self):
        return 3 + int(self.flux_err is not None)

    def __getitem__(self, key):
        if key == "debug":
            return self.to_dataframe(include_diagnostics=True)
        if key in tuple(iter(self)):
            return getattr(self, key)
        raise KeyError(key)

    def to_dataframe(self, include_diagnostics=False):
        """Export one row per pixel. Window thresholds live in diagnostics."""
        import pandas as pd

        data = {k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)}
        if include_diagnostics:
            d = self.diagnostics
            data.update(
                working_flux=d.working_flux,
                noise=d.noise,
                alpha_envelope=d.alpha_envelope,
                initial_blaze=d.initial_blaze,
                initial_norm_flux=d.initial_norm_flux,
                continuum_weights=d.continuum_weights,
                final_blaze=self.blaze,
                continuum=self.blaze,
                final_norm_flux=self.norm_flux,
            )
            if d.continuum_probability is not None:
                data.update(
                    seed_mask=d.seed_mask, continuum_probability=d.continuum_probability
                )
        return pd.DataFrame(data)

    def compare(self, other: "AFSResult") -> "AFSComparison":
        """Compare two fits without resampling. This result is the reference."""
        return AFSComparison(self, other)

    def plot(self, **kwargs):
        """Show the continuum, normalized flux and candidate residuals."""
        from .plotting import overview

        return overview(self, **kwargs)

    def plot_process(self, stages=None, **kwargs):
        """Plot any subset of preprocessing, envelope, initial, selection, continuum, normalization."""
        from .plotting import process

        return process(self, stages=stages, **kwargs)

    def plot_comparison(self, other=None, *, labels=None, **kwargs):
        """Compare initial to final, or this result to a second fit."""
        from .plotting import pair

        return pair(self, other, labels=labels, **kwargs)

    def plot_outliers(self, **kwargs):
        """Compare the working spectrum with observed flux and rejected spikes."""
        from .plotting import panel

        return panel(self, "preprocessing", **kwargs)

    def plot_alpha_shape(self, **kwargs):
        """Plot the upper envelope. Set ``show_lower_boundary=True`` for both edges."""
        from .plotting import panel

        return panel(self, "envelope", **kwargs)

    def plot_selection(self, **kwargs):
        """Show selected pixels. Set ``show_windows=True`` to mark window boundaries."""
        from .plotting import panel

        return panel(self, "selection", **kwargs)

    def plot_continuum(self, **kwargs):
        """Show the observed flux, selected samples and both continua."""
        from .plotting import panel

        return panel(self, "continuum", **kwargs)

    def plot_normalized(self, **kwargs):
        """Plot normalized flux. Set ``show_uncertainty=True`` to show supplied errors."""
        from .plotting import panel

        return panel(self, "normalization", **kwargs)


@dataclass(eq=False)
class AFSComparison:
    """Differences are other minus reference; continuum differences are percent."""

    reference: AFSResult
    other: AFSResult

    def __post_init__(self):
        if not np.array_equal(self.reference.wvl, self.other.wvl):
            raise ValueError("Comparison requires identical wavelength grids")

    @property
    def continuum_difference(self):
        return 100 * (self.other.blaze / self.reference.blaze - 1)

    @property
    def norm_flux_difference(self):
        """Other minus reference normalized flux at each pixel."""
        return self.other.norm_flux - self.reference.norm_flux

    @property
    def continuum_rms(self):
        """Root mean square of the continuum differences, in percent."""
        return np.sqrt(np.mean(self.continuum_difference**2))

    @property
    def norm_flux_rms(self):
        """RMS normalized-flux difference over mutually valid pixels."""
        valid = self.reference.valid_mask & self.other.valid_mask
        return (
            np.sqrt(np.mean(self.norm_flux_difference[valid] ** 2))
            if valid.any()
            else np.nan
        )

    @property
    def mask_agreement(self):
        return np.mean(self.reference.continuum_mask == self.other.continuum_mask)

    def plot(self, **kwargs):
        """Plot both fits and their differences on the same wavelength grid."""
        return self.reference.plot_comparison(self.other, **kwargs)
