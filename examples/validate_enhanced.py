"""Paired continuum and equivalent-width checks. Run from the repository root.

Without arguments, the line-injection check uses both local observed files
when present and otherwise uses the synthetic example order.
Pass paths to upstream observed `ExampleSpectrum.csv` and `LabSource.csv` files
to use an observed order instead.
"""

import sys
from pathlib import Path

import numpy as np

from pyafs import afs, alsfs
from pyafs.datasets import load_example


def synthetic(case, seed):
    rng = np.random.default_rng(seed)
    x = np.linspace(5100, 5120, 1200)
    u = (x - 5110) / 10
    lab = 100 * np.exp(-0.45 * u**2)
    blaze = 4 + 1.2 * lab + 3 * u
    if case == "mismatch":
        blaze *= 1 + 0.025 * np.sin(2 * np.pi * u)
    sigma = blaze * (0.01 + 0.006 * u)
    transmission = np.ones_like(x)
    windows = []
    for center in np.linspace(5101, 5119, 10) + rng.uniform(-0.4, 0.4, 10):
        width = rng.uniform(0.035, 0.08)
        depth = rng.uniform(0.05, 0.4)
        profile = np.exp(-0.5 * ((x - center) / width) ** 2)
        transmission *= 1 - depth * profile
        windows.append(abs(x - center) <= 4 * width)
    if case == "crowded":
        for center in rng.uniform(x.min(), x.max(), 140):
            transmission *= 1 - rng.uniform(0.03, 0.3) * np.exp(
                -0.5 * ((x - center) / 0.06) ** 2
            )
    noise = rng.normal(size=x.size)
    if case == "correlated":
        noise = np.convolve(noise, [1, 2, 1], "same") / np.sqrt(6)
    return (
        x,
        blaze * transmission + sigma * noise,
        lab,
        sigma,
        blaze,
        transmission,
        windows,
    )


def validate(case, trials=20):
    scores = {}
    for seed in range(1000, 1000 + trials):
        x, y, lab, sigma, truth, transmission, windows = synthetic(case, seed)
        err = sigma if case == "supplied" else None
        for method, args in ((afs, {}), (alsfs, {"lab_flux": lab})):
            for label in ("classic", "noise_aware", "enhanced"):
                fit = method(
                    x,
                    y,
                    **args,
                    flux_err=err,
                    mode="classic" if label == "classic" else "enhanced",
                    selection_method="noise_aware"
                    if label == "noise_aware"
                    else "auto",
                )
                # Integrated flux deficit in identical windows, including blends.
                ew = [
                    abs((transmission[w] - fit.norm_flux[w]).sum())
                    * (x[1] - x[0])
                    * 1000
                    for w in windows
                ]
                rms = 100 * np.sqrt(np.mean((fit.blaze / truth - 1) ** 2))
                scores.setdefault((method.__name__, label), []).append(
                    (rms, np.mean(ew), fit.diagnostics.refinement_converged is False)
                )
    for (name, label), values in scores.items():
        values = np.array(values)
        classic = np.array(scores[name, "classic"])
        wins = (values[:, :2] < classic[:, :2]).sum(axis=0)
        print(
            case,
            name,
            label,
            *np.round(values[:, :2].mean(axis=0), 4),
            *wins,
            int(values[:, 2].sum()),
        )


def inject(order_path=None, lab_path=None):
    """Measure how much of a known flux change the continuum absorbs."""
    if order_path is None:
        observed = Path(__file__).parents[1] / "examples/data"
        order_file = observed / "ExampleSpectrum.csv"
        lab_file = observed / "LabSource.csv"
        if order_file.is_file() and lab_file.is_file():
            order_path, lab_path = order_file, lab_file
    if order_path is None:
        print("Injection data: synthetic order (load_example)")
        example = load_example()
        x, y, lab = example.wvl, example.flux, example.lab_flux
    else:
        print(f"Injection data: {order_path}, {lab_path}")
        x, y = np.loadtxt(order_path, delimiter=",", skiprows=1).T
        grid, lab = np.loadtxt(lab_path, delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(x, grid)
    for method, args in ((afs, {}), (alsfs, {"lab_flux": lab})):
        for mode in ("classic", "enhanced"):
            base = method(x, y, **args, mode=mode)
            for width in (0.06, 0.6):
                errors = []
                capped = 0
                for center in np.linspace(x.min() + 3, x.max() - 3, 12):
                    loss = 0.15 * np.exp(-0.5 * ((x - center) / width) ** 2)
                    fit = method(x, y * (1 - loss), **args, mode=mode)
                    w = abs(x[:-1] - center) <= 4 * width
                    dx = np.diff(x)[w]
                    expected = (base.norm_flux * loss)[:-1][w]
                    recovered = (base.norm_flux - fit.norm_flux)[:-1][w]
                    errors.append(100 * abs((recovered @ dx) / (expected @ dx) - 1))
                    capped += fit.diagnostics.refinement_converged is False
                print(
                    method.__name__,
                    mode,
                    width,
                    round(np.median(errors), 3),
                    round(max(errors), 3),
                    capped,
                )


if __name__ == "__main__":
    print(
        "case method fit mean_RMS_% mean_abs_EW_mA RMS_wins_vs_classic EW_wins_vs_classic capped"
    )
    for case in ("supplied", "estimated", "mismatch", "correlated", "crowded"):
        validate(case)
    print("method fit width_A median_abs_change_error_% max_error_% capped")
    paths = sys.argv[1:]
    if len(paths) not in (0, 2):
        raise SystemExit(
            "Usage: python -m examples.validate_enhanced [order.csv lab.csv]"
        )
    inject(*paths)
