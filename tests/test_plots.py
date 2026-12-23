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
    np.testing.assert_allclose(d.flux_difference, b.norm_flux - a.norm_flux)
    assert d.flux_rms > 0
    assert a.compare(a).mask_agreement == 1
    assert len(d.plot().axes) == 4
    with pytest.raises(ValueError, match="wavelength"):
        a.compare(afs(b.wvl + 1, b.intensity))


def test_plots(fits, tmp_path):
    from pyafs.plotting import plot_comparison

    a, b = fits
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
    afs(a.wvl, a.intensity, plot=tmp_path)
    assert (tmp_path / "afs_process.png").stat().st_size > 1000
