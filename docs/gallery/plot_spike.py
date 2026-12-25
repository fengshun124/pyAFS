"""
Reject a spike
==============

Show one injected spike rejected by enhanced AFS.

"""

import matplotlib.pyplot as plt
import numpy as np

from pyafs import afs

wvl = np.linspace(5000, 5010, 500)
flux = 100 + np.random.default_rng(9).normal(size=wvl.size)
flux[250] = 500
fit = afs(wvl, flux, mode="enhanced")
assert fit.outlier_mask[250] and not fit.continuum_mask[250]
fit.plot_outliers(xlim=(5004.6, 5005.4))
plt.show()
