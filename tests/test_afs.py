import os
from pathlib import Path

import numpy as np
import pytest

from pyafs import afs


@pytest.fixture(scope="module")
def example():
    path = Path(__file__).parents[1] / "examples/data/ExampleSpectrum.csv"
    return np.loadtxt(path, delimiter=",", skiprows=1).T


def test_classic_reference(example):
    result = afs(*example)
    assert result.vertex_mask.sum() == 73
    assert result.continuum_mask.sum() == 304
    # Every 400th normalized sample from tests/reference.R.
    np.testing.assert_allclose(
        result.norm_flux[::400],
        [
            1.00152283191719,
            0.956988830237802,
            1.01022451181928,
            0.936513817486997,
            0.350264107714926,
            0.920399137831302,
            0.613556632712411,
            0.650501595051427,
            0.999136050550287,
            0.935312810698245,
            0.966916918682515,
            0.928887503891102,
            0.854418914547902,
            0.955234110508017,
            0.775211666296129,
            0.872269424979766,
        ],
        rtol=1e-8,
    )
    assert np.isnan(result.diagnostics.alpha_envelope[-2])
    np.testing.assert_allclose(
        result.blaze[-3:], [15426.2805434503, 15414.4825607204, 15402.6926323059]
    )
    if path := os.getenv("AFS_REFERENCE"):
        v, e, i, s, b, f = np.genfromtxt(path, delimiter=",", skip_header=1).T
        np.testing.assert_array_equal(result.vertex_mask, v)
        np.testing.assert_array_equal(result.continuum_mask, s)
        for actual, expected in zip(
            (
                result.diagnostics.alpha_envelope,
                result.diagnostics.initial_blaze,
                result.blaze,
                result.norm_flux,
            ),
            (e, i, b, f),
        ):
            np.testing.assert_allclose(actual, expected, rtol=1e-8)


def test_flat_mask_and_errors():
    x = np.arange(100.0)
    y = np.full_like(x, 10)
    y[50] = 1000
    r = afs(x, y, np.ones_like(x), mask=x == 50)
    np.testing.assert_allclose(r.blaze, 10)
    np.testing.assert_allclose(r.norm_flux_err, 0.1)
    assert not r.continuum_mask[50] and r.norm_flux[50] == 100
    assert r["norm_intensity"] is r.norm_flux
    assert "final_blaze" in r["debug"]


def test_enhanced_spike():
    x = np.linspace(5000, 5010, 500)
    y = 100 + np.random.default_rng(9).normal(size=x.size)
    y[250] = 500
    r = afs(x, y, np.ones_like(y), mode="enhanced", denoise_method="savgol")
    assert r.outlier_mask[250] and r.outlier_mask.sum() < 5
    assert not r.continuum_mask[250]
    assert np.max(abs(r.blaze - 100)) < 5
    np.testing.assert_allclose(r.norm_flux * r.blaze, y)


def test_configuration(example):
    from pyafs.config import AFSConfig, LoessConfig, WhittakerConfig

    cfg = AFSConfig(
        initial_smoothing=LoessConfig(span=0.12), final_smoothing=WhittakerConfig()
    )
    r = afs(*example, config=cfg)
    assert r.config.initial_smoothing.span == 0.12
    assert r.config.alpha_radius == pytest.approx(np.ptp(example[0]) / 6)
    with pytest.raises(ValueError):
        afs(*example, config=cfg, quantile=0.8)
    for kw in (
        {"span": 0},
        {"quantile": 2},
        {"mode": "bad"},
        {"final_smoothing": "typo"},
    ):
        with pytest.raises(ValueError):
            afs(*example, **kw)


def test_legacy(example):
    from pyafs.legacy import afs as legacy

    output = legacy(*example, is_remove_outliers=False)
    assert isinstance(output, dict)
    assert "primitive_blaze" in output["debug"]


def test_window_union_and_ties():
    from pyafs import AFSConfig
    from pyafs.fitting import select

    selected, _ = select(
        np.array([0, 2, 4]),
        np.array([1, 2, 2, 3, 4]),
        np.zeros(5),
        np.ones(5, bool),
        AFSConfig().resolve(4),
    )
    np.testing.assert_array_equal(selected, [False, True, True, False, True])


def test_spike_improvement():
    x = np.linspace(5000, 5010, 500)
    y = 100 + np.random.default_rng(9).normal(size=x.size)
    y[250] = 500

    def rms(mode):
        return np.sqrt(np.mean((afs(x, y, mode=mode).blaze - 100) ** 2))

    assert rms("enhanced") < rms("classic")


def test_line_crowding_does_not_dominate_noise_estimate():
    x = np.linspace(5000, 5050, 2000)
    truth = 1 - 0.7 * ((x - 5025) / 25) ** 2
    rng = np.random.default_rng(12)
    y = truth.copy()
    for center in rng.uniform(5000, 5050, 140):
        y *= 1 - 0.5 * np.exp(-0.5 * ((x - center) / 0.08) ** 2)
    y += rng.normal(0, 0.005, len(y))
    result = afs(x, y, mode="enhanced")
    assert np.sqrt(np.mean((result.blaze / truth - 1) ** 2)) < 0.015


def test_invalid_inputs_and_masks():
    x = np.arange(50.0)
    y = np.ones_like(x)
    for bad in (x[::-1], x * 0, np.full_like(x, np.nan)):
        with pytest.raises(ValueError, match="wvl"):
            afs(bad, y)
    with pytest.raises(ValueError, match="intensity_err"):
        afs(x, y, -y)
    y[10] = np.nan
    result = afs(x, y)
    assert not result.valid_mask[10]
    assert np.isnan(result.norm_flux[10])
    np.testing.assert_allclose(result.blaze, 1)
