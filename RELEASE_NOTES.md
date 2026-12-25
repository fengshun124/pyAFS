# pyAFS 1.0.0

pyAFS fits one échelle order at a time.
Start with `afs` for a science spectrum or `alsfs` for a matched science and laboratory pair.
Both use classic mode by default. pyAFS 1.0 requires Python 3.11 or later and includes plotting support.
Try the [offline example](README.md#quick-start) before using your own spectra.

## Upgrading from 0.2

The default AFS implementation changed.
To reproduce older work, follow the [migration guide](docs/en/migration.md).
For 1.0, call `alsfs(wvl, flux, flux_err, lab_flux=lab)` to keep measurement errors and laboratory values distinct.
The 1.0 API uses `flux` and `flux_err`. Existing scripts that use `intensity` and `intensity_err` can import `afs` from `pyafs.legacy`.

The 0.2 compatibility interface requires the `legacy` extra, which provides `alphashape` and `shapely`.
Its outlier removal and LOESS smoothing also need `loess`, installed manually after reviewing its noncommercial, no-redistribution license.
Legacy runs can emit NumPy `PendingDeprecationWarning` messages from `alphashape`.
These warnings are known in v1.0; replacing the deprecated operations is deferred to a future legacy-maintenance release.

## Scientific checks

At two quantile and span settings, full-grid regression fixtures compare classic AFS and ALSFS with R outputs on the 800-pixel synthetic example.
Relative tolerances for continuum and normalized flux are `1e-8` for AFS and `1e-9` for ALSFS.
Classic ALSFS follows the original R objective, with science flux in the numerator, where the printed algorithm differs.

Enhanced mode is experimental.
With estimated noise and separated simulated lines, mean continuum RMS error fell from 1.948% to 0.118% for AFS and from 2.021% to 0.062% for ALSFS.
On crowded spectra it rose from 2.040% to 2.098% and from 0.928% to 1.347%, respectively.

Classic fits preserved equivalent-width changes more closely at both tested injection widths on the original observed example from Xu et al.
For Gaussian width σ = 0.6 Å, median absolute relative errors were 26.223% (classic) and 35.324% (enhanced) for AFS, and 4.202% and 4.449% for ALSFS.
Check broad features with injections representative of your data.
Reported flux errors omit uncertainty in the fitted continuum.

See [validation methods](docs/en/enhanced-framework.md) and [project information](docs/en/project.md#example-data) for data provenance and upstream links.
The repository and PyPI archives exclude observational files and ship the synthetic example generator only.
