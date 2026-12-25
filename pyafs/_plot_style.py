"""Figure defaults shared by the current and legacy plotting interfaces."""

import numpy as np
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator

FIGURE_DPI = 300
_NICE_STEPS = (1.0, 2.0, 2.5, 5.0, 10.0)


def style_axis(ax):
    ax.tick_params(axis="both", which="both", direction="in")
    ax.tick_params(axis="x", which="major", pad=7)
    for label in ax.findobj(Text):
        label.set_fontfamily("DejaVu Sans Mono")


def _nice_step(span, max_bins):
    raw = span / max_bins
    power = 10 ** np.floor(np.log10(raw))
    for factor in _NICE_STEPS:
        step = factor * power
        if step >= raw * (1 - 1e-12):
            return step
    return 10 * power


def _ticks(step, lower, upper, tolerance):
    start = np.ceil((lower - tolerance) / step)
    stop = np.floor((upper + tolerance) / step)
    values = np.round(np.arange(start, stop + 1) * step, 10) + 0.0
    if not np.isclose(values[0], lower, rtol=0, atol=tolerance):
        values = np.insert(values, 0, lower)
    if not np.isclose(values[-1], upper, rtol=0, atol=tolerance):
        values = np.append(values, upper)
    return values


def _siblings(ax, axis):
    group = ax.get_shared_x_axes() if axis == "x" else ax.get_shared_y_axes()
    return group.get_siblings(ax)


def _data_bounds(axes, axis):
    limits = []
    for sibling in axes:
        interval = (
            sibling.dataLim.intervalx if axis == "x" else sibling.dataLim.intervaly
        )
        if np.all(np.isfinite(interval)) and interval[1] > interval[0]:
            limits.append(interval)
    if not limits:
        return None
    return min(interval[0] for interval in limits), max(
        interval[1] for interval in limits
    )


def _apply(axes, axis, lower, upper, ticks):
    for sibling in axes:
        if axis == "x":
            sibling.set_xlim(lower, upper)
            sibling.xaxis.set_major_locator(FixedLocator(ticks))
        else:
            sibling.set_ylim(lower, upper)
            sibling.yaxis.set_major_locator(FixedLocator(ticks))


def align_limits(ax, *, xlim=None, ylim=None, x_bins=5, y_bins=5):
    """Set axis limits to major tick locations and keep labels clear of the frame."""
    for axis, limits, bins in (("x", xlim, x_bins), ("y", ylim, y_bins)):
        siblings = _siblings(ax, axis)
        tolerance = 0
        if limits is not None:
            lower, upper = min(limits), max(limits)
            step = _nice_step(upper - lower, bins)
            tolerance = step * 1e-9
        else:
            bounds = _data_bounds(siblings, axis)
            if bounds is None:
                continue
            low, high = bounds
            step = _nice_step(high - low, bins)
            tolerance = step * 1e-9
            lower = np.floor(low / step) * step
            upper = np.ceil(high / step) * step
            if np.isclose(lower, low, rtol=0, atol=tolerance):
                lower -= step
            if np.isclose(upper, high, rtol=0, atol=tolerance):
                upper += step
        ticks = _ticks(step, lower, upper, tolerance)
        _apply(siblings, axis, lower, upper, ticks)
