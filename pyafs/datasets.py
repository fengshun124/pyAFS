"""Offline synthetic example for the modern fitting interface."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExampleOrder:
    """Simulated science and laboratory measurements on one wavelength grid."""

    wvl: np.ndarray
    flux: np.ndarray
    flux_err: np.ndarray
    lab_flux: np.ndarray
    continuum: np.ndarray


def load_example() -> ExampleOrder:
    """Generate an 800-pixel order with twelve lines and a known continuum.

    Wavelengths are in angstroms. The Gaussian noise has continuum S/N 100.
    A fixed seed makes repeated calls independent of the global random state.

    Returns
    -------
    ExampleOrder
        Fields are ``wvl``, ``flux``, ``flux_err``, ``lab_flux`` and ``continuum``.
    """
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    continuum = 5 + 1.4 * lab + 0.6 * (x - 5005)
    err = continuum / 100
    centers = np.linspace(5000 + 5 / 12, 5010 - 5 / 12, 12)
    profiles = np.exp(-0.5 * ((x[:, None] - centers) / 0.04) ** 2)
    flux = continuum * np.exp(-0.3 * profiles.sum(axis=1))
    flux += np.random.default_rng(0).normal(size=x.size) * err
    return ExampleOrder(x, flux, err, lab, continuum)
