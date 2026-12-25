"""AFS fitting options. Configurations can be reused across orders."""

from dataclasses import dataclass, replace
from math import isfinite
from typing import Literal


@dataclass(frozen=True)
class LoessConfig:
    """Set the local sample fraction and polynomial degree (1 or 2)."""

    span: float = 0.25
    degree: int = 2


@dataclass(frozen=True)
class SplineConfig:
    """Set the nonnegative spline smoothing factor and degree (1 to 5)."""

    s: float | None = None
    degree: int = 3


@dataclass(frozen=True)
class WhittakerConfig:
    """Penalize first or second differences in pixel space by a positive factor."""

    smoothness: float = 1e6
    order: int = 2


@dataclass(frozen=True)
class HampelConfig:
    """Set the odd window length in pixels and the positive spike threshold."""

    window: int = 11
    sigma: float = 6


@dataclass(frozen=True)
class SavgolConfig:
    """Set the odd window length and polynomial degree for Savitzky-Golay filtering."""

    window: int = 7
    degree: int = 2


Smoother = LoessConfig | SplineConfig | WhittakerConfig
SmoothingMethod = Literal["auto", "loess", "spline", "whittaker"]
Mode = Literal["classic", "enhanced"]
Selection = Literal["auto", "quantile", "noise_aware", "probabilistic"]


def _positive(value, name):
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _smoother(method, span):
    if isinstance(method, str):
        choices = {
            "loess": LoessConfig(span),
            "spline": SplineConfig(),
            "whittaker": WhittakerConfig(),
        }
        if method not in choices:
            raise ValueError(f"Unknown smoothing method: {method}")
        method = choices[method]
    if isinstance(method, LoessConfig):
        if not 0 < method.span <= 1 or method.degree not in (1, 2):
            raise ValueError("LOESS requires 0 < span <= 1 and degree 1 or 2")
    elif isinstance(method, WhittakerConfig):
        _positive(method.smoothness, "smoothness")
        if method.order not in (1, 2):
            raise ValueError("Whittaker order must be 1 or 2")
    elif isinstance(method, SplineConfig):
        if method.degree not in range(1, 6) or (
            method.s is not None and (not isfinite(method.s) or method.s < 0)
        ):
            raise ValueError("Spline requires degree 1–5 and nonnegative s")
    else:
        raise TypeError(f"Invalid smoother: {method!r}")
    return method


@dataclass(frozen=True)
class AFSConfig:
    """Group fitting parameters for reuse across spectral orders.

    Use ``outlier`` and ``denoise`` for filter names or filter configurations.
    Both smoothing stages accept a method name or a configuration object.
    ``resolve`` returns a copy with explicit settings for one order.
    """

    mode: Mode = "classic"
    alpha_radius: float | None = None
    quantile: float = 0.95
    span: float = 0.25
    outlier: HampelConfig | Literal["auto", "hampel"] | None = "auto"
    denoise: SavgolConfig | Literal["auto", "savgol"] | None = "auto"
    selection_method: Selection = "auto"
    initial_smoothing: SmoothingMethod | Smoother = "auto"
    final_smoothing: SmoothingMethod | Smoother = "auto"
    include_vertices: bool = False
    resolving_power: float | None = None

    def resolve(
        self, width: float, *, algorithm: Literal["afs", "alsfs"] = "afs"
    ) -> "AFSConfig":
        """Resolve one order. ALSFS uses regression and leaves final_smoothing at auto."""
        if algorithm not in ("afs", "alsfs"):
            raise ValueError("algorithm must be afs or alsfs")
        if algorithm == "alsfs":
            if not 0.5 <= self.quantile <= 1:
                raise ValueError("ALSFS requires 0.5 <= quantile <= 1")
            if self.final_smoothing != "auto":
                raise ValueError("ALSFS requires final_smoothing='auto'")
        if self.mode not in ("classic", "enhanced"):
            raise ValueError("mode must be classic or enhanced")
        if not 0 < self.span <= 1 or not 0 <= self.quantile <= 1:
            raise ValueError("Expected 0 < span <= 1 and 0 <= quantile <= 1")
        radius = width / 6 if self.alpha_radius is None else self.alpha_radius
        _positive(radius, "alpha_radius")
        if self.resolving_power is not None:
            _positive(self.resolving_power, "resolving_power")
        enhanced = self.mode == "enhanced"
        outlier, denoise = self.outlier, self.denoise
        if outlier == "auto":
            outlier = HampelConfig() if enhanced else None
        if outlier == "hampel":
            outlier = HampelConfig()
        if denoise == "auto":
            denoise = None
        if denoise == "savgol":
            denoise = SavgolConfig()
        for method, cls in ((outlier, HampelConfig), (denoise, SavgolConfig)):
            if method is None:
                continue
            if not isinstance(method, cls):
                raise TypeError(f"Expected {cls.__name__}, got {method!r}")
            if (
                not isinstance(method.window, int)
                or method.window < 3
                or not method.window % 2
            ):
                raise ValueError("Filter window must be an odd integer >= 3")
        if outlier:
            _positive(outlier.sigma, "sigma")
        if denoise and not 0 <= denoise.degree < denoise.window:
            raise ValueError("Invalid Savitzky-Golay degree")
        selection = self.selection_method
        if selection == "auto":
            selection = "probabilistic" if enhanced else "quantile"
        if selection == "probabilistic" and not enhanced:
            raise ValueError("Probabilistic selection requires enhanced mode")
        if selection not in ("quantile", "noise_aware", "probabilistic"):
            raise ValueError(f"Unknown selection method: {selection}")
        initial, final = self.initial_smoothing, self.final_smoothing
        if initial == "auto":
            initial = "loess"
        if algorithm == "afs":
            if final == "auto":
                final = "whittaker" if enhanced else "loess"
            final = _smoother(final, self.span)
        return replace(
            self,
            alpha_radius=radius,
            outlier=outlier,
            denoise=denoise,
            selection_method=selection,
            initial_smoothing=_smoother(initial, self.span),
            final_smoothing=final,
        )
