"""
Change the quantile · 调整分位数
================================

Lower the quantile from 0.95 to 0.90. Compare the selected pixel counts
and the normalized flux around 5010 Å. Both fits use the same envelope.

把分位数从 0.95 降至 0.90，比较入选像素数以及 5010 Å 附近的归一化光谱。两次拟合使用同一条上包络线。
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import afs

path = Path("examples/data/ExampleSpectrum.csv")
if not path.exists():
    path = Path("../..") / path
order = pd.read_csv(path)
reference = afs(order.wv, order.intens)
lower = afs(order.wv, order.intens, quantile=0.90)
print(reference, lower, sep="\n")
reference.plot_comparison(lower, labels=("q = 0.95", "q = 0.90"), xlim=(5005, 5015))
plt.show()
