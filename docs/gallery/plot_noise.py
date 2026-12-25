"""
Recover a known continuum under noise
=====================================

Enhanced AFS before and after refinement at S/N 50.

"""

import matplotlib.pyplot as plt
import numpy as np

from pyafs import afs
from pyafs._plot_style import FIGURE_DPI, align_limits, style_axis

x = np.linspace(5000, 5010, 800)
truth = 5 + 1.4 * (100 - (x - 5005) ** 2) + 0.6 * (x - 5005)
err = truth / 50
y = truth + np.random.default_rng(0).normal(size=x.size) * err

fig, (top, bottom) = plt.subplots(
    2, figsize=(8, 5), dpi=FIGURE_DPI, sharex=True, layout="constrained"
)
top.plot(x, y, ".", color="0.65", ms=2, label="Observed")
top.plot(x, truth, color="black", lw=2, label="True continuum")
bottom.axhline(0, color="black", lw=1)
for selection, name, color, line in (
    ("noise_aware", "First fit", "#b54b00", "--"),
    ("probabilistic", "Refit", "#006da8", "-"),
):
    fit = afs(x, y, err, mode="enhanced", selection_method=selection)
    residual = 100 * (fit.blaze / truth - 1)
    rms = np.sqrt(np.mean(residual**2))
    top.plot(x, fit.blaze, line, color=color, label=name)
    bottom.plot(x, residual, line, color=color, label=f"{name}: {rms:.3f}% RMS")

top.set_ylabel("Flux")
bottom.set_ylabel("Continuum error (%)")
bottom.set_xlabel("Wavelength (Å)")
for ax in (top, bottom):
    ax.legend(fontsize=8, ncol=2)
    align_limits(ax)
    style_axis(ax)
plt.show()
