"""
Compare a broad line with blended lines
=======================================

One broad line vs. 100 blended lines at S/N 100.

"""

import matplotlib.pyplot as plt
import numpy as np

from pyafs import afs
from pyafs._plot_style import FIGURE_DPI, align_limits, style_axis

x = np.linspace(5000, 5010, 800)
truth = 5 + 1.4 * (100 - (x - 5005) ** 2) + 0.6 * (x - 5005)
err = truth / 100
noise = np.random.default_rng(0).normal(size=x.size) * err
fig, axes = plt.subplots(
    2,
    2,
    figsize=(9, 5),
    dpi=FIGURE_DPI,
    sharex=True,
    sharey="row",
    layout="constrained",
)
for column, (count, width) in enumerate(((1, 0.7), (100, 0.04))):
    top, bottom = axes[:, column]
    centers = np.linspace(5000 + 5 / count, 5010 - 5 / count, count)
    profiles = np.exp(-0.5 * ((x[:, None] - centers) / width) ** 2)
    y = truth * np.exp(-0.3 * profiles.sum(axis=1)) + noise
    top.set_title("One broad line" if count == 1 else "100 blended lines")
    top.plot(x, y, color="0.7", lw=0.7, label="Observed")
    top.plot(x, truth, color="black", label="True continuum")
    bottom.axhline(0, color="black", lw=1)
    for selection, name, color, line in (
        ("noise_aware", "First fit", "#b54b00", "--"),
        ("probabilistic", "Refit", "#006da8", "-"),
    ):
        fit = afs(x, y, err, mode="enhanced", selection_method=selection)
        residual = 100 * (fit.blaze / truth - 1)
        rms = np.sqrt(np.mean(residual**2))
        top.plot(x, fit.blaze, line, color=color)
        bottom.plot(x, residual, line, color=color, label=f"{name}: {rms:.2f}% RMS")
    bottom.set_xlabel("Wavelength (Å)")
    bottom.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=2)
    top.legend(fontsize=8, loc="lower center", ncol=2)

axes[0, 0].set_ylabel("Flux")
axes[1, 0].set_ylabel("Continuum error (%)")
for ax in axes.flat:
    align_limits(ax)
    style_axis(ax)
plt.show()
