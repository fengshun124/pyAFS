"""
Compare presets · 比较两种模式
==============================

The second panel shows the percentage difference relative to the classic
continuum. Look near both ends of the order, where the fits have less support.

第二幅图以经典模式的连续谱为基准，显示相对差异（百分比）。请留意级次两端，这些位置可供拟合的邻近像素较少。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import afs

path = Path("examples/data/ExampleSpectrum.csv")
if not path.exists():
    path = Path("../..") / path
order = pd.read_csv(path)
classic = afs(order.wv, order.intens)
enhanced = afs(order.wv, order.intens, mode="enhanced")
comparison = classic.compare(enhanced)
print(f"Continuum RMS difference: {comparison.continuum_rms:.3f}%")
comparison.plot()
plt.show()
