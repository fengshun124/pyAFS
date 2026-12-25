# Contributing to pyAFS

pyAFS runs on Python 3.11 and later. To run the tests and build both documentation editions, use a fresh **Python 3.13** environment to match CI. From the repository root, run:

```sh
python -m pip install -e ".[dev]" -r docs/requirements.txt
python -m pytest -q
sh docs/build.sh
```

Open `docs/_build/html/index.html` for English or `docs/_build/html/zh-cn/index.html` for Simplified Chinese.

The default test run checks the error message for missing legacy dependencies. In a second environment, run `python -m pip install -e ".[dev,legacy]"` and repeat the tests. This checks both spline stages with outlier removal disabled and verifies the message shown when `loess` is missing.

To test legacy LOESS, review the [dependency terms](docs/en/migration.md), install `loess` manually in the second environment and rerun the tests.

Include a regression test with each behavior change. Describe numerical differences, keep experimental work opt-in, and update the English and Simplified Chinese pages together. Keep figure labels and citations in English. Use the shared 300 DPI plotting style with inward ticks and DejaVu Sans Mono.

## Terminology

### English and Simplified Chinese

Use the following terms in the guides, examples and API descriptions. The numbered links refer to entries in the National Astronomical Data Center (NADC) [*Astronomical Terms* (天文学名词)](https://nadc.china-vo.org/astrodict/). Where an entry lists several translations, the table gives the preferred form for pyAFS.

| English term | Preferred Simplified Chinese | Source | Usage in pyAFS |
| --- | --- | --- | --- |
| échelle spectrum | 中阶梯光谱 | [NADC 8457](https://nadc.china-vo.org/astrodict/termdetails?id=8457) | Use 中阶梯光谱 for the spectrum. Avoid 中阶梯光栅光谱. |
| resolving power | 分辨本领 | [NADC 16377](https://nadc.china-vo.org/astrodict/termdetails?id=16377) | The instrument parameter `resolving_power`. |
| flux | 流量 | [NADC 9580](https://nadc.china-vo.org/astrodict/termdetails?id=9580) | Use 流量 for `flux` and `lab_flux`. Avoid 强度 and 通量 for these quantities. |
| continuum | 连续谱 | [NADC 7079](https://nadc.china-vo.org/astrodict/termdetails?id=7079) | NADC also lists 连续区. Use 连续谱 for the fitted curve. |
| normalization | 归一化 | [NADC 13732](https://nadc.china-vo.org/astrodict/termdetails?id=13732) | Division of the observed flux by the fitted continuum. |
| normalized flux | 归一化流量 | pyAFS convention, combining [归一化](https://nadc.china-vo.org/astrodict/termdetails?id=13732) and [流量](https://nadc.china-vo.org/astrodict/termdetails?id=9580) | The result `norm_flux` equals `flux / blaze`. |
| line profile | 谱线轮廓 | [NADC 11927](https://nadc.china-vo.org/astrodict/termdetails?id=11927) | The shape of a spectral line as a function of wavelength. |
| equivalent width | 等值宽度 | [NADC 8954](https://nadc.china-vo.org/astrodict/termdetails?id=8954) | Abbreviate as EW after first use. Avoid 等效宽度. |
| blend line | 混合谱线 | [NADC 5962](https://nadc.china-vo.org/astrodict/termdetails?id=5962) | The observed feature formed by overlapping lines. |
| line blending | 谱线混合 | [NADC 11904](https://nadc.china-vo.org/astrodict/termdetails?id=11904) | The overlap of spectral lines. |
| unblended lines | 未受混合影响的谱线 | pyAFS descriptive translation based on [谱线混合](https://nadc.china-vo.org/astrodict/termdetails?id=11904) | Use for lines unaffected by overlap with neighboring lines. |

### API identifiers

Keep identifiers in English in both editions. The choice of `flux` follows the [Astropy specutils `Spectrum` interface](https://specutils.readthedocs.io/en/stable/api/specutils.Spectrum.html). The table maps the names used in the [0.2 compatibility interface](pyafs/legacy.py) to the [1.0 fitting interface](pyafs/afs.py) and [result attributes](pyafs/result.py).

| Quantity | pyAFS 1.0 | `pyafs.legacy` (0.2) |
| --- | --- | --- |
| Wavelength | `wvl` | `wvl` |
| Observed flux | `flux` | `intensity` |
| Flux uncertainty | `flux_err` | `intensity_err` |
| Laboratory flux | `lab_flux` (ALSFS only) | — |
| Normalized flux | `norm_flux` | `norm_intensity` |
| Normalized flux uncertainty | `norm_flux_err` | `norm_intensity_err` |
| Normalized flux comparison | `norm_flux_difference`, `norm_flux_rms` | — |

## Reproduce the scientific checks

Run `python -m examples.benchmark_enhanced` and `python -m examples.validate_enhanced` from the repository root.
The validation script uses the upstream observed files when they are placed in `examples/data/`, otherwise it uses the synthetic example; optional paths can override either choice.
Report failures, iteration limits and adverse results alongside improvements.

The tests read compressed R outputs directly.
To regenerate them, install R with `alphahull` and obtain `AFS.R` and `ALSFS.R` from the [pinned upstream functions](https://github.com/xinxuyale/AFS/tree/1649a86ca2a4cfa3cb5fc68fc6f8037de1284710/functions).
Set `UPSTREAM` to the directory containing those two files.
The fixtures use the synthetic example order exported by `tests/example_data.py`.

```sh
set -eu
out=$(mktemp -d)
python tests/example_data.py "$out"
Rscript tests/reference.R "$UPSTREAM/AFS.R" "$out/afs.csv" "$out/order.csv"
Rscript tests/reference.R "$UPSTREAM/AFS.R" "$out/afs-alt.csv" "$out/order.csv" 0.90 0.30
Rscript tests/reference_alsfs.R "$UPSTREAM/ALSFS.R" "$out/alsfs.csv" "$out/order.csv" "$out/lab.csv"
Rscript tests/reference_alsfs.R "$UPSTREAM/ALSFS.R" "$out/alsfs-alt.csv" "$out/order.csv" "$out/lab.csv" 0.90 0.30
for f in "$out"/afs*.csv "$out"/alsfs*.csv; do gzip -nc "$f" > "$f.gz"; done
diff -qr tests/fixtures "$out" -x '*.csv'
```

Default quantile and span are 0.95 and 0.25.
Review numerical differences before replacing fixtures.
The reference scripts trace the original R functions without altering the fit.

## Local release checks

1. Check that `pyproject.toml`, `pyafs/_version.py`, `CITATION.cff` and the offline example test specify the same version.
2. In a clean checkout, run `python -m build` and `python -m twine check --strict dist/*`.
3. Install the wheel and source archive in separate fresh environments with pytest. In each environment, run `python -I -m pytest --import-mode=importlib -q` from the repository root.
4. Run the README example outside the checkout to verify the installed package.

The Package workflow tests the source archive on Python 3.13. On each Python version from 3.11 through 3.14, it tests the wheel twice: once with the default dependencies and once with the `legacy` extra. CI omits `loess`. You can run the same checks manually from GitHub Actions. Publishing to PyPI is a separate step.
