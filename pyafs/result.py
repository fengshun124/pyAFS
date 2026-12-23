"""Fitted spectra, diagnostics and comparisons on a common wavelength grid."""

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .config import AFSConfig


@dataclass
class AFSDiagnostics:
    """Intermediate arrays in input units, except ratios, indices and weights.

    ``vertex_indices`` gives zero-based pixel indices. Each consecutive pair
    defines one window with one entry in ``quantile_thresholds``.
    ``lower_edges`` pairs the endpoint indices of lower boundary segments.
    """

    working_intensity: np.ndarray
    noise: np.ndarray
    alpha_envelope: np.ndarray
    vertex_indices: np.ndarray
    initial_blaze: np.ndarray
    initial_norm_intensity: np.ndarray
    quantile_thresholds: np.ndarray
    continuum_weights: np.ndarray
    lower_edges: np.ndarray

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
    blaze : ndarray
        Final continuum in input units. Also available as ``continuum``.
    norm_intensity : ndarray
        Observed intensity divided by the continuum. Alias: ``norm_flux``.
    norm_intensity_err : ndarray or None
        Input errors divided by the continuum. Alias: ``norm_flux_err``.
    valid_mask, outlier_mask, continuum_mask, vertex_mask : ndarray
        Flags for usable samples, rejected spikes, selected samples and vertices.
    config : AFSConfig
        Settings used for this order.
    diagnostics : AFSDiagnostics
        Intermediate estimates and selection details.
    """

    wvl: np.ndarray
    intensity: np.ndarray
    intensity_err: np.ndarray | None
    blaze: np.ndarray
    norm_intensity: np.ndarray
    norm_intensity_err: np.ndarray | None
    valid_mask: np.ndarray
    outlier_mask: np.ndarray
    continuum_mask: np.ndarray
    vertex_mask: np.ndarray
    config: AFSConfig
    diagnostics: AFSDiagnostics

    def __repr__(self):
        return (
            f"AFSResult(mode={self.config.mode!r}, pixels={len(self.wvl)}, "
            f"vertices={self.vertex_mask.sum()}, selected={self.continuum_mask.sum()})"
        )

    @property
    def continuum(self):
        return self.blaze

    @property
    def norm_flux(self):
        return self.norm_intensity

    @property
    def norm_flux_err(self):
        return self.norm_intensity_err

    def __iter__(self):
        yield from ("norm_intensity", "blaze", "debug")
        if self.intensity_err is not None:
            yield "norm_intensity_err"

    def __len__(self):
        return 3 + int(self.intensity_err is not None)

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
                working_intensity=d.working_intensity,
                noise=d.noise,
                alpha_envelope=d.alpha_envelope,
                initial_blaze=d.initial_blaze,
                initial_norm_intensity=d.initial_norm_intensity,
                continuum_weights=d.continuum_weights,
                final_blaze=self.blaze,
                continuum=self.blaze,
                final_norm_intensity=self.norm_flux,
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
        """Compare the working spectrum with observed intensities and rejected peaks."""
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
        """Show the observed intensities, selected samples and both continua."""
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
    def flux_difference(self):
        return self.other.norm_flux - self.reference.norm_flux

    @property
    def continuum_rms(self):
        return np.sqrt(np.mean(self.continuum_difference**2))

    @property
    def flux_rms(self):
        valid = self.reference.valid_mask & self.other.valid_mask
        return (
            np.sqrt(np.mean(self.flux_difference[valid] ** 2))
            if valid.any()
            else np.nan
        )

    @property
    def mask_agreement(self):
        return np.mean(self.reference.continuum_mask == self.other.continuum_mask)

    def plot(self, **kwargs):
        """Plot both fits and their differences on the same wavelength grid."""
        return self.reference.plot_comparison(self.other, **kwargs)
