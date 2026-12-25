# Reference spectra

The documentation walkthroughs use the paired example files from [Xu et al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47).
`ExampleSpectrum.csv` is the science order, with `wv` in angstroms and `intens` as observed flux.
`LabSource.csv` is the matching laboratory reference on the same wavelength grid.
Both files contain 6,200 data rows on the same wavelength grid.

These observed files are not redistributed with pyAFS because explicit permission to redistribute the observation data was not obtained.
Repository tests and offline examples use the synthetic order from `pyafs.datasets.load_example()`.
The upstream repository identifies its license as [GPL v3](https://github.com/xinxuyale/AFS/blob/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/LICENSE.txt).
The upstream repository contains no explicit statement granting permission to redistribute the observed data.
Check with the original authors before redistributing the observed files.

To run the observed walkthroughs, fetch the two files from the pinned upstream examples into `examples/data/` from the repository root:

```sh
curl -fLo examples/data/ExampleSpectrum.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/ExampleSpectrum.csv
curl -fLo examples/data/LabSource.csv https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/examples/LabSource.csv
```

Science-only examples such as `examples/normalize.py` use `ExampleSpectrum.csv` when present. The ALSFS and injection galleries require both files to use observed data. Otherwise these examples use the synthetic `load_example()` order.
The PyPI archives exclude observational files.
