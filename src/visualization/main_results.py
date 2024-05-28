"""Visualization utilities for the main results overlay plots."""

from pathlib import Path
from typing import List, Optional

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

COLORS = {
    "oracle": "#d64a6b",
    "overall": "#2ca02c",
    "default": "#e68613",
    "sample": "#1f77b4",
    "muted": "#8a8f98",
    "risk": "#c0392b",
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 13,
            "axes.labelsize": 15,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "lines.linewidth": 3.0,
            "lines.markersize": 7.0,
            "axes.linewidth": 1.1,
            "grid.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0.0,
        }
    )


def draw_series(ax, days, values, marker, color, *, muted=False):
    ax.plot(
        days,
        values,
        color=COLORS["muted"] if muted else color,
        marker=marker,
        linewidth=1.8 if muted else 3.0,
        markersize=5.0 if muted else 7.5,
        alpha=0.28 if muted else 1.0,
        zorder=2 if muted else 4,
    )


def label_box(ax, x, y, text, color, *, ha="left"):
    ax.text(
        x,
        y,
        text,
        color=color,
        fontsize=11,
        fontweight="bold",
        ha=ha,
        va="center",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": color, "alpha": 0.92},
        zorder=10,
    )


def mark_risky_days(ax, days: List[int]) -> None:
    risk_days = [d for d in [0, 1, 2, 3, 7, 13] if d in days]
    for day in risk_days:
        ax.axvspan(day - 0.34, day + 0.34, color=COLORS["risk"], alpha=0.08, lw=0, zorder=0)
    if risk_days:
        ax.text(
            0.18,
            0.13,
            "risk days",
            color=COLORS["risk"],
            fontsize=11,
            fontweight="bold",
            ha="left",
            va="center",
            zorder=8,
        )


def annotate(ax, text, xy, xytext, color) -> None:
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        color=color,
        fontsize=12,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": color, "lw": 1.8},
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": color, "alpha": 0.9},
    )


def make_main_results_figure(
    days: List[int],
    oracle: List[float],
    overall: List[float],
    default: List[float],
    sample: List[float],
    output_path: Path,
    stage: int = 5,
    aggregate_score: float = 0.95,
) -> None:
    """Generate the main results overlay plot.

    Parameters
    ----------
    days : list of int
        Day identifiers (e.g., [0,1,2,3] for toy data or range(14) for full data).
    oracle, overall, default, sample : list of float
        Robustness scores aligned with `days`.
    output_path : Path
        Where to save the figure.
    stage : int
        Which overlay stage to render (1-5).
    aggregate_score : float
        Reference dashed line value.
    """
    setup_style()
    fig, ax = plt.subplots(figsize=(8.8, 4.7))

    n_days = len(days)
    max_day = max(days) if days else 13
    min_day = min(days) if days else 0

    ax.set_facecolor("#fbfbfb")
    ax.set_xlim(min_day - 0.45, max_day + 0.65)
    ax.set_ylim(0.0, 1.04)
    ax.set_xticks(days)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, aggregate_score, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", str(aggregate_score), "1.0"])
    ax.set_xlabel("Day")
    ax.set_ylabel("Robustness score")
    ax.grid(True, axis="y", color="#d4d4d4", alpha=0.9)
    ax.grid(True, axis="x", color="#ececec", alpha=0.8)

    if stage == 5:
        mark_risky_days(ax, days)

    ax.axhline(
        aggregate_score,
        color="black",
        linestyle=(0, (6, 4)),
        linewidth=2.2,
        alpha=0.88,
        zorder=1,
    )
    ax.text(
        max_day * 0.35,
        0.865,
        f"aggregate {aggregate_score}",
        color="black",
        fontsize=10.5,
        fontweight="bold",
        ha="left",
        va="center",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "black", "alpha": 0.86},
        zorder=9,
    )

    draw_series(ax, days, oracle, "o", COLORS["oracle"], muted=False)
    label_box(ax, max_day + 0.48, 1.015, "Daily BO oracle", COLORS["oracle"], ha="right")

    if stage >= 2:
        draw_series(ax, days, overall, "s", COLORS["overall"], muted=False)
        label_box(ax, max_day + 0.48, 0.815, "Overall", COLORS["overall"], ha="right")

    if stage >= 3:
        draw_series(ax, days, default, "X", COLORS["default"], muted=False)
        label_box(ax, max_day + 0.48, 0.715, "Default", COLORS["default"], ha="right")

    if stage >= 4:
        draw_series(ax, days, sample, "^", COLORS["sample"], muted=False)
        label_box(ax, max_day + 0.48, 0.555, "10% sample", COLORS["sample"], ha="right")

    stage_titles = {
        1: "Reference: daily BO oracle stays high",
        2: "One-size configuration: high aggregate, unstable days",
        3: "Default settings: good only on a few easy days",
        4: "10% sample BO: cheaper, but still unstable",
        5: "Deployment view: day-level failures are visible",
    }

    # Annotations - only if the referenced day exists
    if stage == 2 and 7 in days and len(overall) > days.index(7):
        annotate(
            ax,
            "daily losses hidden\nby the aggregate",
            xy=(7, overall[days.index(7)]),
            xytext=(4.15, 0.28),
            color=COLORS["overall"],
        )
    elif stage == 3 and 13 in days and len(default) > days.index(13):
        annotate(
            ax,
            "near-zero on D13",
            xy=(13, default[days.index(13)]),
            xytext=(8.7, 0.23),
            color=COLORS["default"],
        )
    elif stage == 4 and 2 in days and len(sample) > days.index(2):
        annotate(
            ax,
            "low on D0-D3, D7, D13",
            xy=(2, sample[days.index(2)]),
            xytext=(0.7, 0.28),
            color=COLORS["sample"],
        )
    elif stage == 5 and 7 in days:
        annotate(
            ax,
            "same days, different costs",
            xy=(7, 0.46),
            xytext=(3.9, 0.18),
            color=COLORS["risk"],
        )

    ax.text(
        0.01,
        1.035,
        stage_titles.get(stage, ""),
        transform=ax.transAxes,
        color="#1f2933",
        fontsize=15,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.145, top=0.87)
    fig.savefig(output_path)
    plt.close(fig)
