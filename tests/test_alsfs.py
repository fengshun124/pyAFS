from pathlib import Path

import numpy as np
import pytest

from pyafs import alsfs


@pytest.mark.parametrize("mode", ["classic", "enhanced"])
def test_masked_lab_peak_does_not_change_fit(mode):
    from pyafs.datasets import load_example

    d = load_example()
    mask = d.wvl == d.wvl[400]
    lab = d.lab_flux.copy()
    baseline = alsfs(d.wvl, d.flux, lab_flux=lab, mask=mask, mode=mode)
    lab[mask] *= 10
    fit = alsfs(d.wvl, d.flux, lab_flux=lab, mask=mask, mode=mode)
    np.testing.assert_array_equal(fit.blaze[~mask], baseline.blaze[~mask])
    np.testing.assert_array_equal(
        fit.diagnostics.lab_coefficients, baseline.diagnostics.lab_coefficients
    )
    a, b, c = fit.diagnostics.lab_coefficients
    np.testing.assert_allclose(fit.blaze, a + b * lab + c * d.wvl)


def test_classic_limit_returns_best_trial(monkeypatch):
    from pyafs import lab

    # The first reflection improves on the initial simplex.
    monkeypatch.setattr(lab, "_MAX_EVALUATIONS", 6)
    design = np.array([[1, 1, 0], [0, 1, 0], [0, 1, 10]])
    target = design @ np.array([1 / 15, 1 + 1 / 15, -0.1])
    with pytest.warns(RuntimeWarning, match="did not converge"):
        beta = lab._classic_parameters(design, target)
    np.testing.assert_allclose(design @ beta, target)


def test_alsfs_reference():
    from pyafs.datasets import load_example

    data = load_example()
    x, y, lab = data.wvl, data.flux, data.lab_flux
    result = alsfs(x, y, lab_flux=lab, lab_wvl=x)
    assert result.vertex_mask.sum() == 66
    assert result.continuum_mask.sum() == 50
    d = result.diagnostics
    assert d.global_threshold == pytest.approx(np.quantile(d.initial_norm_flux, 0.9))
    assert np.all(d.quantile_thresholds >= d.global_threshold)
    a, b, c = d.lab_coefficients
    np.testing.assert_allclose(result.blaze, a + b * lab + c * x)
    # Every 80th pixel from ALSFS.R, via tests/reference_alsfs.R.
    np.testing.assert_allclose(
        result.norm_flux[::80],
        [
            0.986964009918199,
            0.986442805410876,
            0.951298180340993,
            0.96887180047007,
            0.986387483564822,
            0.979220881515407,
            0.988054158166978,
            0.923818817166528,
            0.958322794244601,
            0.987518094872948,
        ],
        rtol=1e-9,
    )


@pytest.mark.parametrize("suffix,q,span", [("", 0.95, 0.25), ("-alt", 0.90, 0.30)])
def test_full_r_order(suffix, q, span):
    from pyafs.datasets import load_example

    data = load_example()
    x, y, lab = data.wvl, data.flux, data.lab_flux
    result = alsfs(x, y, lab_flux=lab, lab_wvl=x, quantile=q, span=span)
    path = Path(__file__).parent / "fixtures" / f"alsfs{suffix}.csv.gz"
    selected, blaze, flux = np.loadtxt(path, delimiter=",", skiprows=1).T
    np.testing.assert_array_equal(result.continuum_mask, selected)
    np.testing.assert_allclose(result.blaze, blaze, rtol=1e-9)
    np.testing.assert_allclose(result.norm_flux, flux, rtol=1e-9)


@pytest.mark.parametrize("selection", ["noise_aware", "probabilistic"])
def test_enhanced_lab_fit(selection):
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    truth = 5 + 1.4 * lab + 0.6 * (x - 5005)
    err = np.linspace(0.1, 0.3, x.size)
    y = truth + np.random.default_rng(42).normal(size=x.size) * err
    y[250] = 500
    y[480] = np.nan
    mask = (x > 5007) & (x < 5008)
    result = alsfs(
        x,
        y,
        err,
        lab_flux=lab,
        mode="enhanced",
        mask=mask,
        selection_method=selection,
    )
    assert result.outlier_mask[250]
    assert not result.valid_mask[480]
    assert not result.continuum_mask[mask].any()
    np.testing.assert_allclose(result.blaze, truth, rtol=0.01)
    np.testing.assert_allclose(result.norm_flux_err, err / result.blaze)
    selected = result.continuum_mask
    residuals = (y[selected] - result.blaze[selected]) / err[selected]
    weights = (np.median(err[selected]) / err[selected]) ** 2 / np.hypot(1, residuals)
    if selection == "probabilistic":
        weights *= result.diagnostics.continuum_probability[selected]
    np.testing.assert_allclose(result.diagnostics.continuum_weights[selected], weights)
    assert not result.diagnostics.continuum_weights[~selected].any()
    scaled = alsfs(
        x,
        y,
        err,
        lab_flux=lab * 1e5,
        mode="enhanced",
        mask=mask,
        selection_method=selection,
    )
    np.testing.assert_allclose(result.blaze, scaled.blaze)


def test_lab_validation():
    x = np.arange(100.0)
    y = np.ones_like(x)
    lab = 1 + x**2
    for invalid in (lab[:-1], -lab, lab * np.nan, y):
        with pytest.raises(ValueError, match="lab"):
            alsfs(x, y, lab_flux=invalid)
    with pytest.raises(ValueError, match="lab_wvl"):
        alsfs(x, y, lab_flux=lab, lab_wvl=x + 1)
    with pytest.raises(ValueError, match="quantile"):
        alsfs(x, y, lab_flux=lab, quantile=0.45)
    with pytest.raises(ValueError, match="Too few ALSFS"):
        alsfs(x, 10 + np.sin(x), lab_flux=lab, quantile=1)
