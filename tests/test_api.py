import numpy as np
import pytest

from pyafs import AFSConfig, __version__, afs, alsfs


def test_science_errors_and_lab_are_unambiguous():
    x = np.linspace(5000, 5010, 500)
    y = np.ones_like(x)
    with pytest.raises(TypeError, match="lab_flux"):
        alsfs(x, y, y)
    with pytest.raises(TypeError):
        alsfs(x, y, y, y)
    with pytest.raises(ValueError, match="lab_flux"):
        alsfs(x, y, lab_flux=None)
    with pytest.raises(TypeError):
        alsfs(x, y, lab_intensity=y)
    with pytest.raises(TypeError):
        afs(x, y, intensity_err=y)


@pytest.mark.parametrize("method", [afs, alsfs])
def test_shared_config_and_replay(method):
    x = np.linspace(5000, 5010, 500)
    lab = 100 - (x - 5005) ** 2
    y = lab + np.random.default_rng(42).normal(size=x.size)
    err = np.ones_like(y)
    kwargs = {"lab_flux": lab} if method is alsfs else {}
    config = AFSConfig(mode="enhanced", outlier=None, denoise="savgol")
    r = method(x, y, err, config=config, **kwargs)
    assert r.algorithm == method.__name__
    assert r.version == __version__
    assert config.alpha_radius is None
    np.testing.assert_allclose(r.norm_flux_err, err / r.blaze)
    replay = method(x, y, err, config=r.config, **kwargs)
    direct = method(
        x,
        y,
        err,
        mode="enhanced",
        outlier_method=None,
        denoise_method="savgol",
        **kwargs,
    )
    np.testing.assert_array_equal(r.blaze, replay.blaze)
    np.testing.assert_array_equal(r.blaze, direct.blaze)
    with pytest.raises(ValueError, match="config"):
        method(x, y, config=config, span=0.3, **kwargs)


def test_lab_config_validation():
    x = np.arange(100.0)
    for config in (AFSConfig(quantile=0.2), AFSConfig(final_smoothing="spline")):
        with pytest.raises(ValueError, match="quantile|final_smoothing"):
            alsfs(x, x, lab_flux=x**2 + 1, config=config)


def test_iteration_limit_returns_last_fit_with_warning(monkeypatch):
    from pyafs import fitting

    x = np.linspace(5000, 5010, 500)
    y = 100 + np.random.default_rng(7).normal(size=x.size)
    monkeypatch.setattr(fitting, "_MAX_UPDATES", 1)
    with pytest.warns(RuntimeWarning, match="did not converge"):
        fit = afs(x, y, mode="enhanced")
    assert fit.diagnostics.refinement_iterations == 1
    assert fit.diagnostics.refinement_converged is False
    assert np.all(np.isfinite(fit.blaze))


def test_offline_example():
    from pyafs.datasets import load_example

    data = load_example()
    for fit in (
        afs(data.wvl, data.flux, data.flux_err),
        alsfs(
            data.wvl,
            data.flux,
            data.flux_err,
            lab_flux=data.lab_flux,
        ),
    ):
        assert fit.blaze.shape == data.wvl.shape
        assert fit.version == "1.0.0"
        assert np.all(np.isfinite(fit.norm_flux))
        table = fit.to_dataframe(include_diagnostics=True)
        np.testing.assert_allclose(table["blaze"], fit.blaze)
        np.testing.assert_allclose(table["norm_flux_err"], data.flux_err / fit.blaze)
        assert "seed_mask" not in table
        assert not hasattr(data, "intensity")
        assert not hasattr(data, "intensity_err")
        assert not any("intensity" in column for column in table.columns)
        assert fit["norm_flux"] is fit.norm_flux
        with pytest.raises(KeyError):
            fit["norm_intensity"]
        assert not hasattr(fit, "norm_intensity")


def test_smooth_order_reports_empty_geometry():
    x = np.linspace(5000, 5010, 800)
    lab = 100 - (x - 5005) ** 2
    truth = 5 + 1.4 * lab + 0.6 * (x - 5005)
    with pytest.raises(ValueError, match="increase alpha_radius"):
        afs(x, truth)


def test_enhanced_export_and_forced_vertices():
    from pyafs.datasets import load_example

    d = load_example()
    r = alsfs(
        d.wvl,
        d.flux,
        lab_flux=d.lab_flux,
        mode="enhanced",
        include_vertices=True,
    )
    table = r.to_dataframe(include_diagnostics=True)
    assert table.shape == (800, 19)
    assert table["seed_mask"][r.vertex_mask].all()
    assert (table["continuum_probability"][r.vertex_mask] == 1).all()
    assert r.norm_flux_err is None
