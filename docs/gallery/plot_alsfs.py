"""
Compare ALSFS fits
==================

Compare classic and enhanced ALSFS fits.

"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import alsfs
from pyafs.datasets import load_example

data = Path("examples/data")
if not data.is_dir():
    data = next((p / data for p in Path.cwd().parents if (p / data).is_dir()), None)
order_path = data / "ExampleSpectrum.csv" if data else None
lab_path = data / "LabSource.csv" if data else None
if order_path and order_path.is_file() and lab_path and lab_path.is_file():
    order = pd.read_csv(order_path)
    lab = pd.read_csv(lab_path)
    wvl, flux, lab_flux, lab_wvl = order.wv, order.intens, lab.intens, lab.wv
else:
    order = load_example()
    wvl, flux, lab_flux, lab_wvl = order.wvl, order.flux, order.lab_flux, order.wvl
classic = alsfs(wvl, flux, lab_flux=lab_flux, lab_wvl=lab_wvl)
enhanced = alsfs(wvl, flux, lab_flux=lab_flux, lab_wvl=lab_wvl, mode="enhanced")
classic.plot_comparison(enhanced)
plt.show()
