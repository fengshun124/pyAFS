# Changelog

## 1.0.0 (release candidate)

- pyAFS now requires Python 3.11 or later and Pillow 13.0.0 or later. The default installation includes plotting support.
- `pyafs.afs` now returns `AFSResult` with normalized flux, continuum, masks, diagnostics, plots, comparisons and table export. The default algorithm and numerical results differ from 0.2.
- `pyafs.alsfs` fits a matching laboratory reference. Pass `lab_flux` by name. Both methods reserve the third positional argument for science uncertainties.
- ALSFS scales both spectra using valid pixels only. Classic ALSFS warns and returns its best fit if the optimizer reaches the evaluation limit.
- The v1 API uses spectral flux terminology: `flux`, `flux_err`, `lab_flux`, `norm_flux`, `norm_flux_err`, and `norm_flux_*` comparison metrics. The 0.2 `intensity` interface remains only in `pyafs.legacy`.
- Both methods accept immutable `AFSConfig` settings. Results record the algorithm, package version and resolved configuration.
- Classic mode is the default. Experimental enhanced fitting adds spike rejection, noise-aware selection and probabilistic refinement. A warning flags fits that reach 80 updates without convergence.
- `pyafs.datasets.load_example()` generates an offline order with a known continuum.
- The 0.2 interface moved to `pyafs.legacy.afs`.
  Its `legacy` extra provides `alphashape` and `shapely`. Outlier removal and LOESS smoothing require `loess`, installed manually after reviewing its noncommercial, no-redistribution license.
  Legacy runs can emit NumPy deprecation warnings from `alphashape`; these are known in v1.0 and deferred to a future legacy-maintenance release.
  See the [migration guide](docs/en/migration.md) for numerical differences, dependency terms and warning details.
- Repository tests, fixtures and offline examples use the synthetic example.
  The original observed example from Xu et al. is not redistributed; [project information](docs/en/project.md#example-data) links to the upstream files.
