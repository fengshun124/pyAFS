# Project information

## Citation

Please cite [Xu et. al. (2019)](https://doi.org/10.3847/1538-3881/ab1b47),
*Modeling the Echelle Spectra Continuum with Alpha Shapes and Local Regression Fitting*,
The Astronomical Journal, 157, 243.
Record the pyAFS revision and the settings in `result.config` with your analysis.

## Changes since 0.2

`pyafs.afs` defaults to classic AFS and returns an `AFSResult`.
The experimental enhanced preset adds spike rejection, noise-aware selection, and Whittaker smoothing.
The [migration guide](migration.md) explains how to retain the 0.2 behavior.

## Testing

Install the checkout and pytest. Run `python -m pytest` from the repository root.
For the optional comparison with R, install R and `alphahull`. Download the pinned [AFS.R](https://raw.githubusercontent.com/xinxuyale/AFS/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions/AFS.R) into a temporary directory.
The following commands assume `/tmp/AFS.R`:

```sh
Rscript tests/reference.R /tmp/AFS.R /tmp/afs-reference.csv
AFS_REFERENCE=/tmp/afs-reference.csv python -m pytest
```

## Contributing

Report issues in [pyAFS](https://github.com/fengshun124/pyAFS/issues).
Include a small input sample, the settings, and the result you expected.
For a numerical change, add a test that reproduces the discrepancy.
When editing a guide, update both editions and check the examples.

## Hosting

Build the site locally with Python 3.12:

```sh
python -m pip install . -r docs/requirements.txt
sh docs/build.sh
python docs/check_site.py docs/_build/html
python -m http.server 8000 --bind 127.0.0.1 --directory docs/_build/html
```

Open `http://127.0.0.1:8000/` for English or `http://127.0.0.1:8000/zh-cn/` for Chinese.

1. Push the documentation and `.readthedocs.yaml` to the branch you intend to publish.
2. In [Read the Docs](https://docs.readthedocs.com/platform/stable/intro/add-project.html), connect GitHub and add `fengshun124/pyAFS`.
3. Select a version that contains the build configuration.
4. Check the build log and open both editions from the published version.

Each version contains both editions. The language link preserves the current page.
Only activate older tags if they contain a compatible documentation build.
