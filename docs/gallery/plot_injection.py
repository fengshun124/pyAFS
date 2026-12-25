"""
Test equivalent widths by injecting a line
==========================================

Equivalent-width recovery at 12 line positions. The figure identifies the
input order. The observed benchmark requires both upstream CSV files.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pyafs import afs, alsfs
from pyafs._plot_style import FIGURE_DPI, align_limits, style_axis
from pyafs.datasets import load_example

data = Path("examples/data")
if not data.is_dir():
    data = next((p / data for p in Path.cwd().parents if (p / data).is_dir()), None)
order_path = data / "ExampleSpectrum.csv" if data else None
lab_path = data / "LabSource.csv" if data else None
if order_path and order_path.is_file() and lab_path and lab_path.is_file():
    dataset = "Observed order (Xu et al. 2019)"
    order = pd.read_csv(order_path)
    lab_data = pd.read_csv(lab_path)
    x, y = order.wv, order.intens
    grid, lab = lab_data.wv, lab_data.intens
else:
    dataset = "Synthetic order (load_example)"
    order = load_example()
    x, y, grid, lab = order.wvl, order.flux, order.wvl, order.lab_flux
print(f"Injection data: {dataset}")
centers = np.linspace(x.min() + 3, x.max() - 3, 12)
fig, axes = plt.subplots(
    2,
    2,
    figsize=(9, 5.5),
    dpi=FIGURE_DPI,
    sharex=True,
    sharey="row",
    layout="constrained",
)
for column, (method, kwargs) in enumerate(
    ((afs, {}), (alsfs, {"lab_flux": lab, "lab_wvl": grid}))
):
    for mode, color, marker in (
        ("classic", "#b54b00", "o"),
        ("enhanced", "#006da8", "x"),
    ):
        base = method(x, y, mode=mode, **kwargs)
        for row, width in enumerate((0.06, 0.6)):
            errors = []
            for center in centers:
                loss = 0.15 * np.exp(-0.5 * ((x - center) / width) ** 2)
                fit = method(x, y * (1 - loss), mode=mode, **kwargs)
                window = abs(x[:-1] - center) <= 4 * width
                dx = np.diff(x)[window]
                expected = (base.norm_flux * loss)[:-1][window] @ dx
                measured = (base.norm_flux - fit.norm_flux)[:-1][window] @ dx
                errors.append(100 * abs(measured / expected - 1))
            ax = axes[row, column]
            ax.set_title(
                f"{dataset}\n{method.__name__.upper()}, σ = {width:.2f} Å",
                fontsize=10,
            )
            ax.plot(
                centers,
                errors,
                marker,
                color=color,
                fillstyle="none",
                label=f"{mode}: median {np.median(errors):.3f}%",
            )
            ax.legend(fontsize=8, loc="upper left")
    axes[1, column].set_xlabel("Injected line center (Å)")
for ax in axes[:, 0]:
    ax.set_ylabel("Absolute EW change error (%)", fontsize=9)
for ax in axes.flat:
    align_limits(ax)
    style_axis(ax)
plt.show()
