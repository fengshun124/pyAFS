"""Run with `python examples/normalize.py` after installing pyAFS."""

from pathlib import Path

import matplotlib.pyplot as plt

from pyafs import afs
from pyafs.datasets import load_example

data = Path(__file__).parent / "data"
order_path = data / "ExampleSpectrum.csv"
if order_path.is_file():
    import pandas as pd

    order = pd.read_csv(order_path)
    wvl, flux = order.wv, order.intens
else:
    order = load_example()
    wvl, flux = order.wvl, order.flux
classic = afs(wvl, flux)
enhanced = afs(wvl, flux, mode="enhanced")
print(classic, enhanced, sep="\n")
print(
    f"Relative continuum difference (RMS): {classic.compare(enhanced).continuum_rms:.3f}%"
)

classic.plot()
enhanced.plot_process()
classic.plot_comparison(enhanced, labels=("Classic", "Enhanced"))
plt.show()
