# Contributing to pyAFS

Use a fresh Python 3.12 environment. From the repository root:

```sh
python -m pip install -e ".[dev]" -r docs/requirements.txt
python -m pytest -q
sh docs/build.sh
```

Repeat the core tests in a separate environment with `.[dev,legacy]` to check optional legacy dependency handling.
The `legacy` extra installs `alphashape` and `shapely` but not `loess`, and the tests assert the missing-`loess` message.
The legacy environment also exercises both spline stages with outlier removal disabled.
To exercise the legacy LOESS fit, review the [legacy dependency terms](docs/en/migration.md) and install `loess` manually in that environment before rerunning the tests.
The core environment tests the missing-extra message.

Include a regression test with each behavior change. Describe numerical differences, keep experimental work opt-in, and update the English and Simplified Chinese pages together. Keep figure labels and citations in English. Use the shared 300 DPI plotting style with inward ticks and DejaVu Sans Mono.

## Terminology

Keep the public English API names exact (`wvl`, `flux`, `flux_err`, `lab_flux`, `norm_flux`, `norm_flux_err`, and `norm_flux_*` comparison attributes).
Use the validated Chinese terms consistently: `flux` → 流量, `normalized flux` → 归一化流量, `continuum` → 连续谱, `equivalent width` → 等值宽度, `line profile` → 谱线轮廓, `resolving power` → 分辨本领, `normalization` → 归一化, `échelle spectrum` → 中阶梯光谱, `blend line` → 混合谱线, and `line blending` → 谱线混合. Render `unblended lines` as 未受混合影响的谱线.
These follow the [NADC term for flux (流量)](https://nadc.china-vo.org/astrodict/termdetails?id=9580), the [NADC term for equivalent width (等值宽度)](https://nadc.china-vo.org/astrodict/termdetails?id=8954), and the `flux` convention used by [Astropy/specutils](https://docs.astropy.org/projects/specutils/en/stable/fitting.html).
Do not replace these choices with alternatives such as 强度, 通量, 等效宽度, or 中阶梯光栅光谱, even when another phrasing reads more smoothly.
The 0.2 interface in `pyafs.legacy` keeps its original `intensity`, `intensity_err`, `norm_intensity`, and `norm_intensity_err` names.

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

Keep versions aligned in `pyproject.toml`, `pyafs/_version.py`, `CITATION.cff` and the example test. Build in a clean checkout with `python -m build` and run `python -m twine check --strict dist/*`. Install each archive into a fresh environment with pytest and run `python -I -m pytest --import-mode=importlib -q` from the repository root. Check that the README example works outside the checkout.

The Package workflow builds both archives and tests the wheel with and without the `legacy` extra (without `loess`) on Python 3.10–3.14.
Manual dispatch runs the same checks.
The workflow has read-only repository access and no publishing step.
