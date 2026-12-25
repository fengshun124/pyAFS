import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from pyafs import afs


@pytest.fixture
def fits():
    x = np.linspace(5000, 5010, 500)
    y = 100 + np.random.default_rng(9).normal(size=x.size)
    err = np.ones_like(y)
    yield afs(x, y, err), afs(x, y, err, mode="enhanced")
    plt.close("all")


def test_comparison(fits):
    a, b = fits
    d = a.compare(b)
    np.testing.assert_allclose(d.continuum_difference, 100 * (b.blaze / a.blaze - 1))
    np.testing.assert_allclose(d.norm_flux_difference, b.norm_flux - a.norm_flux)
    assert d.norm_flux_rms > 0
    assert not hasattr(d, "flux_difference")
    assert not hasattr(d, "flux_rms")
    assert a.compare(a).mask_agreement == 1
    assert len(d.plot().axes) == 4
    with pytest.raises(ValueError, match="wavelength"):
        a.compare(afs(b.wvl + 1, b.flux))


def test_figure_style(fits):
    a, b = fits
    original_family = plt.rcParams["font.family"].copy()
    for fig in (a.plot(), a.plot_process(), a.plot_comparison(b), b.plot_outliers()):
        assert fig.dpi == 300
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                assert all(
                    tick.get_tickdir() == "in" for tick in axis.get_major_ticks()
                )
            for label in ax.findobj(matplotlib.text.Text):
                if label.get_text():
                    assert label.get_fontfamily() == ["DejaVu Sans Mono"]
    fig, ax = plt.subplots(dpi=120)
    a.plot_normalized(ax=ax)
    assert fig.dpi == 120
    assert plt.rcParams["font.family"] == original_family


def test_tick_aligned_limits(fits):
    a, b = fits
    for fig in (a.plot(), a.plot_process(), a.plot_comparison(b), b.plot_outliers()):
        for ax in fig.axes:
            for limits, ticks in (
                (ax.get_xlim(), ax.get_xticks()),
                (ax.get_ylim(), ax.get_yticks()),
            ):
                assert np.any(np.isclose(limits[0], ticks))
                assert np.any(np.isclose(limits[1], ticks))


def test_plots(fits, tmp_path):
    from pyafs.plotting import plot_comparison

    a, b = fits
    assert a.plot().axes[0].get_ylabel() == "Flux"
    assert a.plot_comparison(b).axes[2].get_ylabel() == "Normalized flux"
    assert len(a.plot(show_uncertainty=True).axes) == 3
    assert len(a.plot_process().axes) == 5
    assert len(b.plot_process().axes) == 6
    assert len(a.plot_comparison().axes) == 4
    assert len(a.plot_comparison(b, labels=("A", "B")).axes) == 4
    fig = b.plot_process(stages=["selection", "continuum"], xlim=(5001, 5005))
    assert len(fig.axes) == 2
    assert fig.axes[-1].get_xlim() == (5001, 5005)
    fig = plot_comparison({"A": a, "B": b, "C": a}, reference="B")
    assert len(fig.axes[1].lines) >= 2
    fig, ax = plt.subplots()
    assert a.plot_normalized(ax=ax) is fig
    assert len(b.plot_alpha_shape(show_lower_boundary=True).axes[0].lines) > 2
    assert len(b.plot_selection(show_windows=True).axes) == 1
    afs(a.wvl, a.flux, plot=tmp_path)
    assert (tmp_path / "afs_process.png").stat().st_size > 1000
