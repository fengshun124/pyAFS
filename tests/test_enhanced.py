import numpy as np
import pytest

from pyafs import afs, alsfs


@pytest.mark.parametrize("method", [afs, alsfs])
def test_refinement_reduces_noise_selection_bias(method):
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    truth = 5 + 1.4 * lab + 0.6 * (x - 5005)
    err = truth / 50
    args = {"lab_flux": lab} if method is alsfs else {}
    biases = []
    for seed in range(6):
        y = truth + np.random.default_rng(seed).normal(size=x.size) * err
        result = method(x, y, err, mode="enhanced", **args)
        biases.append(np.mean(result.blaze / truth - 1))
    assert abs(np.mean(biases)) < 0.002


@pytest.mark.parametrize("method", [afs, alsfs])
def test_continuum_probabilities(method):
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    args = {"lab_flux": lab} if method is alsfs else {}
    y = lab + np.random.default_rng(7).normal(size=x.size)
    y -= 35 * np.exp(-0.5 * ((x - 5005) / 0.07) ** 2)
    y[110], y[180] = np.nan, 500
    mask = (x > 5007) & (x < 5008)
    r = method(x, y, np.ones_like(x), mode="enhanced", mask=mask, **args)
    d = r.diagnostics
    p = d.continuum_probability
    assert np.all((0 <= p) & (p <= 1))
    assert np.all(p[~r.valid_mask] == 0)
    assert p[400] < 0.001
    assert np.median(p) > 0.9
    assert d.refinement_converged
    assert d.refinement_iterations > 0
    np.testing.assert_array_equal(r.continuum_mask, d.continuum_weights > 0)
    np.testing.assert_array_equal(r["debug"]["continuum_probability"], p)
    assert np.any(r.continuum_mask & ~d.seed_mask)
    np.testing.assert_allclose(r.norm_flux_err, 1 / r.blaze)


def test_local_noise_and_constant_order():
    x = np.arange(1600.0)
    y = 100 + np.random.default_rng(33).normal(size=x.size) * np.where(x < 800, 1, 4)
    d = afs(x, y, mode="enhanced").diagnostics
    assert np.median(d.noise[:650]) == pytest.approx(1, rel=0.2)
    assert np.median(d.noise[-650:]) == pytest.approx(4, rel=0.2)
    flat = afs(x, np.ones_like(x), mode="enhanced")
    np.testing.assert_allclose(flat.norm_flux, 1)
    assert np.isfinite(flat.diagnostics.continuum_probability).all()
