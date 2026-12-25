"""
Fit one order
=============

From upper envelope to normalized flux.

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
fit = afs(wvl, flux)
print(fit)
fit.plot_process()
plt.show()
