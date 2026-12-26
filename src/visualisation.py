"""Shared plotting: one readable, consistent style for every notebook figure.

Charts are read by people. This module fixes the style once (large fonts, recessive axes,
direct value labels, 150 dpi, white surface) and exposes a few composable helpers, so every PNG in
``outputs/figures/`` reads as one system. Colors come from a colorblind-checked categorical palette;
identity is always carried by an axis or direct label too, never by color alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.config import get_settings

# Text inks and a validated categorical palette (light surface).
INK = "#191919"
INK_SOFT = "#666666"
SURFACE = "#ffffff"
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUE, ORANGE, AQUA = PALETTE[0], PALETTE[1], PALETTE[2]
GREEN, VIOLET, RED = PALETTE[5], PALETTE[6], PALETTE[7]

# Semantic colors for the four arena methods (reinforced everywhere by text labels).
METHOD_COLORS = {
    "exact_match": RED,
    "normalization_only": ORANGE,
    "all_pairs_fuzzy": VIOLET,
    "full_pipeline": GREEN,
}
METHOD_LABELS = {
    "exact_match": "Exact\nmatch",
    "normalization_only": "Normalization\nonly",
    "all_pairs_fuzzy": "All-pairs\nfuzzy",
    "full_pipeline": "Full\npipeline",
}
# Metric series share one order/color across the project.
METRIC_COLORS = {"precision": BLUE, "recall": ORANGE, "f1": AQUA}


def setup_style() -> None:
    """Apply the project's matplotlib rcParams. Call once at the top of each notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 1.0,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": "#e6e6e6",
            "grid.linewidth": 1.0,
            "legend.frameon": False,
            "legend.fontsize": 11,
            "figure.titlesize": 16,
        }
    )


def _despine(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_fig(fig: Figure, name: str, figures_dir: Path | None = None) -> Path:
    """Save ``fig`` as a tight PNG under the figures dir and return its path."""
    figures_dir = figures_dir or get_settings().resolved_paths().figures_dir
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / (name if name.endswith(".png") else f"{name}.png")
    fig.savefig(path, bbox_inches="tight")
    return path  # left open so the notebook renders it inline


def labelled_bars(
    ax: Axes,
    labels: list[str],
    values: list[float],
    colors: list[str] | str,
    value_fmt: str = "{:.2f}",
    rotation: float = 0.0,
    log: bool = False,
) -> None:
    """Draw a labelled bar chart on ``ax`` with a value printed above each bar.

    With ``log=True`` the y-axis is log-scaled with a sensible floor and headroom, so bars that
    differ by orders of magnitude stay comparable and the value labels clear the title.
    """
    positions = np.arange(len(labels))
    bar_colors = colors if isinstance(colors, list) else [colors] * len(labels)
    bars = ax.bar(positions, values, color=bar_colors, width=0.68, zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=rotation)
    if log:
        ax.set_yscale("log")
        positive = [v for v in values if v > 0]
        ax.set_ylim(min(positive) / 12 if positive else 1.0, (max(values) if values else 1.0) * 4)
    else:
        ax.set_ylim(0, (max(values) if values else 1.0) * 1.18)
    for rect, value in zip(bars, values, strict=True):
        ax.annotate(
            value_fmt.format(value),
            (rect.get_x() + rect.get_width() / 2, rect.get_height()),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            va="bottom",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
    _despine(ax)


def grouped_metric_bars(
    ax: Axes,
    categories: list[str],
    series: dict[str, list[float]],
    value_fmt: str = "{:.2f}",
    title: str | None = None,
    ylim: tuple[float, float] = (0.0, 1.15),
) -> None:
    """Grouped bars: one group per category, one colored bar per series.

    The legend sits just above the plot and the title above that (``pad``), so they never collide.
    """
    positions = np.arange(len(categories))
    width = 0.8 / max(len(series), 1)
    for offset, (name, values) in enumerate(series.items()):
        color = METRIC_COLORS.get(name, PALETTE[offset % len(PALETTE)])
        shift = (offset - (len(series) - 1) / 2) * width
        bars = ax.bar(
            positions + shift, values, width=width * 0.94, color=color, label=name, zorder=3
        )
        for rect, value in zip(bars, values, strict=True):
            ax.annotate(
                value_fmt.format(value),
                (rect.get_x() + rect.get_width() / 2, rect.get_height()),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=INK_SOFT,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels(categories)
    ax.set_ylim(*ylim)
    ax.legend(ncol=len(series), loc="lower center", bbox_to_anchor=(0.5, 1.0))
    if title:
        ax.set_title(title, pad=30)
    _despine(ax)


def lines(
    ax: Axes, x: np.ndarray, series: dict[str, np.ndarray], colors: dict[str, str] | None = None
) -> None:
    """Plot one labelled line per series."""
    colors = colors or METRIC_COLORS
    for offset, (name, values) in enumerate(series.items()):
        ax.plot(
            x,
            values,
            color=colors.get(name, PALETTE[offset % len(PALETTE)]),
            linewidth=2.2,
            label=name,
            zorder=3,
        )
    ax.legend(loc="best")
    _despine(ax)


def hist_overlay(
    ax: Axes, groups: dict[str, np.ndarray], colors: dict[str, str], bins: int = 30
) -> None:
    """Overlay translucent histograms for a few groups (e.g. true vs false pairs)."""
    edges = np.linspace(0.0, 1.0, bins + 1).tolist()
    for name, data in groups.items():
        ax.hist(
            data,
            bins=edges,
            color=colors.get(name, BLUE),
            alpha=0.6,
            label=name,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
    ax.legend(loc="upper center")
    _despine(ax)
