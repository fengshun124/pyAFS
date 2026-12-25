# Project information

pyAFS is an independent Python implementation of continuum fitting for échelle spectra.
It is separate from the original R project.

## Citation

Please cite [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47), *Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting*, The Astronomical Journal, 157, 243.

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

Record `result.version`, `result.algorithm`, `result.config`, inputs and masks with your analysis.

## Example data

`pyafs.datasets.load_example()` generates the offline synthetic example used by the quick start, repository tests and default gallery runs.
The original observed example files from [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47) are not redistributed with pyAFS because explicit permission to redistribute the observation data was not obtained.
The files remain available in the pinned [upstream examples](https://github.com/xinxuyale/AFS/tree/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples) as [ExampleSpectrum.csv](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv) and [LabSource.csv](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv).
Both files contain 6,200 data rows on the same wavelength grid, with `wv` in angstroms and `intens` as flux.
To run the observed walkthroughs and scripts, fetch them into `examples/data/` from the repository root:

```sh
curl -fLo examples/data/ExampleSpectrum.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv
curl -fLo examples/data/LabSource.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv
```

The gallery scripts and `examples/normalize.py` use these files when both are present and otherwise fall back to the synthetic example.
The upstream repository identifies its license as [GPL v3](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/LICENSE.txt).
The upstream repository contains no explicit statement granting permission to redistribute the observed data; check with the original authors before redistributing the observed files.
The PyPI archives exclude observational files.

## Version history

`pyafs.afs` defaults to classical AFS and returns an `AFSResult`.
The experimental enhanced mode adds spike rejection, noise-aware selection, and probabilistic reweighting.
See the [enhanced fitting framework](enhanced-framework.md), [Enhanced AFS](afs/enhanced.md), and [Enhanced ALSFS](alsfs/enhanced.md) for derivations and benchmark results.
The [migration guide](migration.md) explains how to retain the 0.2 behavior.
