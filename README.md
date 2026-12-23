# pyAFS: continuum fitting for échelle spectra

pyAFS estimates the continuum of one échelle order and divides the observed intensity by that continuum.
It implements Alpha-shape Fitting to Spectrum (AFS), a method by [Xu et. al. (2019)](https://iopscience.iop.org/article/10.3847/1538-3881/ab1b47).

Start with the [example spectrum](#usage) or read the [user guide](docs/en/user-guide.md) / [中文使用指南](docs/zh-cn/user-guide.md).
For existing scripts, see [Migration from 0.2](docs/en/migration.md) / [版本迁移](docs/zh-cn/migration.md).
The pyAFS project is independent of the [original R project](https://github.com/xinxuyale/AFS).
Report Python issues in this repository.

If you find this package useful, please consider citing the original paper:

```latex
@ARTICLE{2019AJ....157..243X,
       author = {{Xu}, Xin and {Cisewski-Kehe}, Jessi and {Davis}, Allen B. and {Fischer}, Debra A. and {Brewer}, John M.},
        title = "{Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting}",
      journal = {\aj},
     keywords = {instrumentation: spectrographs, methods: data analysis, methods: statistical, techniques: radial velocities, techniques: spectroscopic, Astrophysics - Instrumentation and Methods for Astrophysics},
         year = 2019,
        month = jun,
       volume = {157},
       number = {6},
          eid = {243},
        pages = {243},
          doi = {10.3847/1538-3881/ab1b47},
archivePrefix = {arXiv},
       eprint = {1904.10065},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2019AJ....157..243X},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

## Documentation website

Build both editions with Python 3.12 from the repository root:

```sh
python -m pip install . -r docs/requirements.txt
sh docs/build.sh
python docs/check_site.py docs/_build/html
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Open [English](http://127.0.0.1:8000/) or [简体中文](http://127.0.0.1:8000/zh-cn/).
See [Hosting](docs/en/project.md#hosting) for Read the Docs setup.

## Installation

To use the API on this branch, install the package from the repository root with `python -m pip install .`.
The published package may have a different API. To install the published version, use:

```bash
pip install pyafs-astro
```

To install from the default branch:

```bash
git clone https://github.com/fengshun124/pyAFS.git
cd pyAFS
pip install .
```

## Dependencies

`pyAFS` requires Python 3.10 or later, as well as the following packages:

```plaintext
numpy
pandas
alphashape
loess
scipy
shapely
matplotlib  
```

## Usage

**Migrating from 0.2:** To keep existing numerical behavior, positional options,
plot files, and debug columns, change just your import to `from pyafs.legacy import afs`.
The [legacy notebook](examples/afs.ipynb) uses that interface. The new `pyafs.afs`
defaults to classic AFS, which changes the radius, pixel selection and smoothing
and turns off automatic outlier removal.

Run this example from the repository root. The file contains one order with wavelengths in angstroms (Å).

```python
import pandas as pd
from pyafs import afs

# load the spectrum data
data = pd.read_csv("examples/data/ExampleSpectrum.csv")

# normalise the spectrum
result = afs(data.wv, data.intens)
normalised_flux = result.norm_flux
continuum = result.blaze
result.plot_process().savefig("process.pdf")
```

`afs(wvl, intensity, intensity_err=None, *, ...)` keeps every input pixel.
Set each entry of `mask` to `True` for a pixel you want to exclude from the fit.
pyAFS also excludes nonfinite intensities. Supply positive, finite uncertainties for all valid pixels.
pyAFS divides the supplied uncertainties by the continuum to calculate `result.norm_flux_err`.
This calculation excludes uncertainty in the continuum itself.

### Choosing a fit

```python
classic = afs(data.wv, data.intens, quantile=0.95, span=0.25)
enhanced = afs(data.wv, data.intens, mode="enhanced", denoise_method="savgol")
```

- `classic` follows [AFS.R](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R).
  The default radius is one sixth of the order width. Both fits use quadratic local regression (LOESS).
  Each window includes pixels at or above its quantile threshold.
  The R convention for the last vertex can leave gaps near the right end of `diagnostics.alpha_envelope`.
  pyAFS excludes these gaps from the initial fit.
- `enhanced` is experimental. It uses a local median and median absolute deviation (MAD) to identify narrow positive spikes.
  It lowers the selection threshold according to the noise level.
  A Whittaker smoother fits the final continuum in detector pixels.
  Supplied uncertainties determine relative inverse-variance weights.
  Without uncertainties, pyAFS estimates noise from the MAD of third differences.
  Check broad lines, crowded regions, and order edges.
- Override `initial_smoothing` or `final_smoothing` with `"loess"`, `"spline"`
  or `"whittaker"`, `selection_method` with `"quantile"` or `"noise_aware"`,
  and `include_vertices=True` to add envelope vertices to the selected pixels.
  `outlier_method="hampel"` accepts optional `resolving_power` for the spike
  width limit. `denoise_method="savgol"` filters the working spectrum only.
  Both filters accept `None` to disable them.

For a reusable configuration, pass method-specific settings via `config`
instead of algorithm keywords. `result.config` records the resolved settings.

```python
from pyafs.config import AFSConfig, HampelConfig, LoessConfig, WhittakerConfig

config = AFSConfig(
    mode="enhanced",
    outlier=HampelConfig(window=11, sigma=6),
    initial_smoothing=LoessConfig(span=0.25),
    final_smoothing=WhittakerConfig(smoothness=1e6, order=2),
)
fit = afs(data.wv, data.intens, config=config)
```

### Inspect and compare

Run [examples/normalize.py](examples/normalize.py) for a complete example.
Plot methods return figures without refitting. Use `plot=True` in `afs` to show the process immediately.
With `plot="figures"`, pyAFS creates the directory if necessary and saves `figures/afs_process.png`.
Repeated calls with the same directory overwrite that file.

```python
fit.plot()  # overview
fit.plot_process(stages=["envelope", "selection", "continuum"], xlim=(5000, 5020))
fit.plot_selection(show_windows=True)  # individual plots also accept ax=
fit.plot_comparison()  # initial vs final
classic.plot_comparison(fit, labels=("Classic", "Enhanced"))
comparison = classic.compare(fit)
print(comparison.continuum_rms, comparison.flux_rms)
fit.to_dataframe(include_diagnostics=True).to_csv("order.csv", index=False)
```

Use `pyafs.plotting.plot_comparison({"A": classic, "B": fit}, reference="A")` to compare two or more fits.
All fits must use identical wavelength grids.
Continuum differences are `100 * (other / reference - 1)` in percent.
Flux differences are `other - reference`. The root mean square (RMS) of the flux difference includes only pixels valid in both fits.

`result["norm_intensity"]`, `result["blaze"]`, `result["debug"]` and
`result["norm_intensity_err"]` (when supplied) support mapping access.
Use `result.diagnostics` for the envelope, vertices, initial fit, per-window
thresholds and weights. The new debug table uses original intensity units.

### Testing

Run `python -m pytest` with pytest installed. To compare every pixel and
selection mask against upstream, install R and `alphahull`, then run:

```sh
curl -fsSL https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R -o /tmp/AFS.R
Rscript tests/reference.R /tmp/AFS.R /tmp/afs-reference.csv
AFS_REFERENCE=/tmp/afs-reference.csv python -m pytest
```

The comparison covers the bundled order. Results can differ from R for disconnected alpha shapes and short orders.
If the alpha shape is empty, increase `alpha_radius`.
