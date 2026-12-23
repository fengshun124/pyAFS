"""Run with `python examples/normalize.py` after installing pyAFS."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pyafs import afs

data = pd.read_csv(Path(__file__).parent / "data" / "ExampleSpectrum.csv")
classic = afs(data.wv, data.intens)
enhanced = afs(data.wv, data.intens, mode="enhanced")
print(classic, enhanced, sep="\n")
print(
    f"Relative continuum difference (RMS): {classic.compare(enhanced).continuum_rms:.3f}%"
)

classic.plot()
enhanced.plot_process()
classic.plot_comparison(enhanced, labels=("Classic", "Enhanced"))
plt.show()
