"""
Fit one order · 拟合单个级次
=============================

Follow the upper envelope from the observed spectrum to the final fit.
The orange lines in the selection panel mark the threshold in each window.

从观测光谱的上包络线开始，逐步查看拟合过程。选点图中的橙色线段标出各窗口的阈值。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import afs

path = Path("examples/data/ExampleSpectrum.csv")
if not path.exists():
    path = Path("../..") / path
order = pd.read_csv(path)
fit = afs(order.wv, order.intens)
print(fit)
fit.plot_process()
plt.show()
