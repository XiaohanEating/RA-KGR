"""Shared typography, colors and annotation styles for the manuscript."""

from style import ROLE, PALETTE, legend_box, text_box, unicode_minus, plt

BLUE = ROLE["ours"]
LIGHT_BLUE = PALETTE["blue_secondary"]
TEAL = "#297F78"
ORANGE = "#A65123"
INK = "#182C3E"
GRAY = "#667786"
GRID = "#E3E9EE"
PALE_BLUE = "#EDF4FB"
PALE_ORANGE = "#FBF0E7"
PALE_TEAL = "#EAF5F2"
DATASETS = {"webqsp": "WebQSP", "cwq": "CWQ"}
WIDTH = 180 / 25.4


def panel_heading(ax, letter, title, *, x=0, y=1):
    return text_box(ax, x, y, f"({letter})  {title}", ha="left", va="top",
                    transform=ax.transAxes, fontsize=9, fontweight="bold", color=INK)


def frame(ax, labels, *, x=0, y=1, **kwargs):
    return legend_box(ax, handles=labels, loc="upper left", bbox_to_anchor=(x, y),
                      borderaxespad=0, handletextpad=0.45, columnspacing=1.15, **kwargs)


def bar_style(color, hatch=""):
    return {"facecolor": color, "edgecolor": INK, "hatch": hatch, "linewidth": 0.35}


def numbers(values):
    return tuple(100 * float(value) for value in values)


def signed(value, decimals=2):
    return unicode_minus(f"{value:+.{decimals}f}") if value else f"{value:.{decimals}f}"


def quantitative_axis(ax, *, horizontal=True, zero=False):
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color=GRID, lw=0.6)
    ax.tick_params(colors=INK)
    for spine in ax.spines.values():
        spine.set_color(GRAY)
    if zero:
        ax.axvline(0, color=GRAY, linewidth=0.7, zorder=1)


def interval(ax, y, bounds, color, marker):
    value, low, high = bounds
    ax.hlines(y, low, high, color=color, lw=1.05, zorder=3)
    ax.vlines([low, high], y - 0.058, y + 0.058, color=color, lw=0.8, zorder=3)
    ax.plot(value, y, marker=marker, color=color, markersize=4.5, zorder=4)
