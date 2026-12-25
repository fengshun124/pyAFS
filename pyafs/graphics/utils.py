import os.path
from itertools import product

import matplotlib.pyplot as plt

from pyafs._plot_style import FIGURE_DPI, style_axis


def export_figure(
    figure: plt.Figure,
    filename: str | None = None,
) -> None:
    """Show or save the figure."""
    for ax in figure.axes:
        style_axis(ax)
    for label in figure.texts:
        label.set_fontfamily("DejaVu Sans Mono")
    if filename is None:
        if len(figure.axes) == 1:
            plt.tight_layout()
        plt.show()
    else:
        if not os.path.isdir(os.path.dirname(filename)):
            os.makedirs(os.path.dirname(filename))
        figure.savefig(filename, bbox_inches="tight", dpi=FIGURE_DPI)


def set_axis_ticks(
    target_axis: plt.Axes,
    x_ticks_position: str = "both",
    y_ticks_position: str = "both",
    x_tick_label_position: str = "bottom",
    y_tick_label_position: str = "left",
    x_label_position: str = "bottom",
    y_label_position: str = "left",
) -> None:
    """Customise the tick and label styles of the axis."""
    # convert the input strings to lower cases to enable case-insensitive comparison
    for prefix, suffix in product(
        ["x_", "y_"], ["ticks_position", "tick_label_position", "label_position"]
    ):
        locals()[f"{prefix}{suffix}"] = locals()[f"{prefix}{suffix}"].lower()

    x_tick_label_pos_dict = {
        "top": {"labeltop": True, "labelbottom": False},
        "bottom": {"labeltop": False, "labelbottom": True},
        "both": {"labeltop": True, "labelbottom": True},
        "none": {"labeltop": False, "labelbottom": False},
    }
    y_tick_label_pos_dict = {
        "right": {"labelright": True, "labelleft": False},
        "left": {"labelright": False, "labelleft": True},
        "both": {"labelright": True, "labelleft": True},
        "none": {"labelright": False, "labelleft": False},
    }

    if x_tick_label_position not in x_tick_label_pos_dict:
        raise ValueError(f'invalid x_tick_label_position: "{x_tick_label_position}"')
    if y_tick_label_position not in y_tick_label_pos_dict:
        raise ValueError(f'invalid y_tick_label_position: "{y_tick_label_position}"')

    for tick_length, tick_type in zip([6, 4], ["major", "minor"]):
        target_axis.tick_params(
            axis="both",
            direction="in",
            which=tick_type,
            length=tick_length,
            pad=4,
            labelsize=10,
            **{
                **x_tick_label_pos_dict[x_tick_label_position],
                **y_tick_label_pos_dict[y_tick_label_position],
            },
        )

    for ax, ticks_position, label_position in zip(
        [target_axis.xaxis, target_axis.yaxis],
        [x_ticks_position, y_ticks_position],
        [x_label_position, y_label_position],
    ):
        ax.set_ticks_position(ticks_position)
        ax.set_label_position(label_position)
