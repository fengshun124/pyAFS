"""
Reject a spike · 剔除尖峰
=========================

Add a single spike to a simulated flat continuum. The filter excludes the
spike from the fit. Its intensity remains in the output spectrum.

在模拟的平坦连续谱上叠加一个尖峰。滤波器将尖峰排除在拟合之外，输出光谱仍保留该像素的观测值。
"""

import matplotlib.pyplot as plt
import numpy as np

from pyafs import afs

wvl = np.linspace(5000, 5010, 500)
intensity = 100 + np.random.default_rng(9).normal(size=wvl.size)
intensity[250] = 500
fit = afs(wvl, intensity, mode="enhanced")
assert fit.outlier_mask[250] and not fit.continuum_mask[250]
fit.plot_outliers(xlim=(5004.5, 5005.5))
plt.show()
