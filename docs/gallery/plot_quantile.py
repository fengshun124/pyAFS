"""
Change the quantile
===================

Quantiles 0.95 and 0.90 on the example order.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import afs
from pyafs.datasets import load_example

path = Path("examples/data/ExampleSpectrum.csv")
if not path.is_file():
    path = next((p / path for p in Path.cwd().parents if (p / path).is_file()), None)
if path:
    order = pd.read_csv(path)
    wvl, flux = order.wv, order.intens
else:
    order = load_example()
    wvl, flux = order.wvl, order.flux
reference = afs(wvl, flux)
lower = afs(wvl, flux, quantile=0.90)
print(reference, lower, sep="\n")
reference.plot_comparison(lower, labels=("q = 0.95", "q = 0.90"), xlim=(5004, 5014))
plt.show()
