"""Deferred figure construction. No fitting, display or file I/O."""

from dataclasses import replace

import matplotlib.pyplot as plt

from ._plot_style import FIGURE_DPI, align_limits, style_axis

STAGES = (
    "preprocessing",
    "envelope",
    "initial",
    "selection",
    "continuum",
    "normalization",
)
INK, BLUE, GOLD, RED = "#536579", "#007785", "#cf7619", "#bf3755"


def _axes(n, figsize):
    fig, axes = plt.subplots(
        n,
        1,
        figsize=figsize or (11, 2.35 * n + 0.5),
        dpi=FIGURE_DPI,
        sharex=True,
        squeeze=False,
        constrained_layout=True,
    )
    axes[-1, 0].set_xlabel("Wavelength [Å]")
    return fig, axes[:, 0]


def _finish(ax, title, ylabel, xlim):
    ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.16)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.margins(x=0.01)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=8, ncol=4, loc="lower right", framealpha=0.9)
    align_limits(ax, xlim=xlim)
    style_axis(ax)


def panel(
    r,
    stage,
    *,
    ax=None,
    xlim=None,
    figsize=None,
    show_initial=True,
    show_candidates=True,
    show_windows=False,
    show_thresholds=True,
    show_vertices=True,
    show_envelope=True,
    show_uncertainty=False,
    show_outliers=True,
    show_continuum=True,
    show_lower_boundary=False,
):
    """Draw one fitting stage on an existing axis or a new figure."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {STAGES}")
    if ax is None:
        _, axes = _axes(1, figsize)
        ax = axes[0]
    x, y, d = r.wvl, r.flux, r.diagnostics
    sel, v = r.continuum_mask, d.vertex_indices
    ylabel = "Flux"
    if stage in ("preprocessing", "envelope", "continuum"):
        ax.plot(x, y, color=INK, lw=0.7, label="Observed")
        if show_uncertainty and r.flux_err is not None:
            ax.fill_between(x, y - r.flux_err, y + r.flux_err, color=INK, alpha=0.2)
        if show_outliers and r.outlier_mask.any():
            m = r.outlier_mask
            ax.scatter(
                x[m], y[m], marker="x", color=RED, s=20, label="Rejected", zorder=5
            )
    if stage == "preprocessing":
        title = "Spike rejection and filtering"
        ax.plot(x, d.working_flux, lw=0.85, color=BLUE, label="Working spectrum")
    elif stage in ("envelope", "initial"):
        title = "Upper alpha envelope" if stage == "envelope" else "Initial continuum"
        if show_envelope:
            ax.plot(x, d.alpha_envelope, color=GOLD, lw=1.1, label="Envelope")
        if show_lower_boundary and d.lower_edges.size:
            edges = d.lower_edges.T
            ax.plot(x[edges], d.working_flux[edges], color=INK, lw=1, ls="--")
        if stage == "initial":
            ax.plot(x, d.initial_blaze, color=BLUE, lw=1.4, label="Initial")
        elif show_vertices:
            ax.scatter(
                x[v],
                d.working_flux[v],
                color=BLUE,
                s=10,
                label="Vertices",
                zorder=4,
            )
    elif stage == "selection":
        title, ylabel = "Continuum selection", "Working flux / initial"
        ratio = d.working_flux / d.initial_blaze
        ax.plot(x, ratio, color=INK, lw=0.7)
        if show_thresholds:
            ax.hlines(
                d.quantile_thresholds,
                x[v[:-1]],
                x[v[1:]],
                color=GOLD,
                label="Seed threshold" if d.seed_mask is not None else "Threshold",
            )
        if show_windows:
            ax.vlines(
                x[v], 0, 1, transform=ax.get_xaxis_transform(), color=INK, alpha=0.17
            )
        if show_candidates:
            ax.scatter(x[sel], ratio[sel], color=BLUE, s=6, label="Selected", zorder=4)
    elif stage == "continuum":
        title = "Continuum fit"
        if show_candidates:
            ax.scatter(x[sel], y[sel], s=6, color=GOLD, label="Selected")
        if show_initial:
            ax.plot(x, d.initial_blaze, "--", color=GOLD, lw=1.1, label="Initial")
        if show_continuum:
            ax.plot(x, r.blaze, color=BLUE, lw=1.4, label="Final")
    else:
        title, ylabel = "Normalized spectrum", "Normalized flux"
        ax.axhline(1, color=INK, ls=":", lw=0.9)
        if show_initial:
            ax.plot(x, d.initial_norm_flux, color=GOLD, lw=0.8, label="Initial")
        if show_uncertainty and r.norm_flux_err is not None:
            ax.fill_between(
                x,
                r.norm_flux - r.norm_flux_err,
                r.norm_flux + r.norm_flux_err,
                color=BLUE,
                alpha=0.2,
            )
        ax.plot(x, r.norm_flux, color=BLUE, lw=0.8, label="Final")
    _finish(ax, title, ylabel, xlim)
    return ax.figure


def process(r, *, stages=None, xlim=None, figsize=None):
    if stages is None:
        stages = STAGES if r.config.outlier or r.config.denoise else STAGES[1:]
    if not stages or any(stage not in STAGES for stage in stages):
        raise ValueError(f"Select one or more stages from {STAGES}")
    fig, axes = _axes(len(stages), figsize)
    for stage, ax in zip(stages, axes):
        panel(r, stage, ax=ax, xlim=xlim)
    return fig


def overview(
    r,
    *,
    xlim=None,
    figsize=None,
    show_outliers=True,
    show_continuum=True,
    show_uncertainty=False,
):
    fig, axes = _axes(3, figsize)
    panel(
        r,
        "continuum",
        ax=axes[0],
        show_initial=False,
        show_candidates=False,
        show_continuum=show_continuum,
        show_outliers=show_outliers,
        show_uncertainty=show_uncertainty,
    )
    panel(
        r,
        "normalization",
        ax=axes[1],
        show_initial=False,
        show_uncertainty=show_uncertainty,
    )
    m = r.continuum_mask
    axes[2].axhline(0, color=INK, ls=":", lw=0.9)
    axes[2].scatter(r.wvl[m], 100 * (r.norm_flux[m] - 1), color=BLUE, s=8)
    _finish(axes[2], "Selected pixel residuals", "Residual [%]", xlim)
    return fig


def pair(r, other, *, labels=None, **kwargs):
    if other is None:
        other = r
        r = replace(
            r,
            blaze=r.diagnostics.initial_blaze,
            norm_flux=r.diagnostics.initial_norm_flux,
        )
        labels = labels or ("Initial", "Final")
    elif labels is None:
        labels = (r.config.mode, other.config.mode)
        if labels[0] == labels[1]:
            labels = ("Reference", "Other")
    if len(labels) != 2 or labels[0] == labels[1]:
        raise ValueError("Supply two distinct labels")
    return plot_comparison(dict(zip(labels, (r, other))), reference=labels[0], **kwargs)


def plot_comparison(results, *, reference=None, xlim=None, figsize=None):
    """Compare labeled fits on an identical wavelength grid.

    Parameters
    ----------
    results : mapping
        At least two labels mapped to fitted results.
    reference : str, optional
        Reference label. Defaults to the first label in the mapping.
    xlim : tuple, optional
        Visible wavelength limits in angstroms.
    figsize : tuple, optional
        Figure width and height in inches.

    Returns
    -------
    matplotlib.figure.Figure
        Continua, relative differences in percent, normalized fluxes and
        signed flux differences.
    """
    if len(results) < 2:
        raise ValueError("Provide at least two labeled results")
    if reference is None:
        reference = next(iter(results))
    base = results[reference]
    diffs = {k: base.compare(v) for k, v in results.items() if k != reference}
    fig, axes = _axes(4, figsize)
    x = base.wvl
    axes[0].plot(x, base.flux, lw=0.6, color=INK, alpha=0.6, label="Observed")
    for i, (label, r) in enumerate(results.items()):
        color = (BLUE, GOLD, RED)[i] if i < 3 else f"C{i % 10}"
        axes[0].plot(x, r.blaze, lw=1.3, color=color, label=label)
        axes[2].plot(x, r.norm_flux, lw=0.8, color=color, label=label)
        if label != reference:
            diff = diffs[label]
            axes[1].plot(x, diff.continuum_difference, color=color, lw=1, label=label)
            axes[3].plot(x, diff.norm_flux_difference, color=color, lw=0.8, label=label)
    for ax, title, unit, baseline in zip(
        axes,
        (
            "Continuum fits",
            f"Relative to {reference}",
            "Normalized spectra",
            f"Flux minus {reference}",
        ),
        ("Flux", "Difference [%]", "Normalized flux", "Difference"),
        (None, 0, 1, 0),
    ):
        if baseline is not None:
            ax.axhline(baseline, color=INK, lw=0.9, ls=":")
        _finish(ax, title, unit, xlim)
    return fig
