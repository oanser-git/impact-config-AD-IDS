"""Transfer plots: box plots and cross-year attack bar charts."""

from pathlib import Path
from typing import Dict

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")


def plot_day_to_day_transfer_box(
    ppd_matrix: Dict[int, Dict[int, float]],
    output_path: Path,
) -> None:
    """Box plot of PPD per target day (off-diagonal values only)."""
    target_days = sorted(ppd_matrix.keys())
    data = []
    for day in target_days:
        row = [v for src_day, v in ppd_matrix[day].items() if src_day != day]
        data.append(row)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bp = ax.boxplot(data, positions=range(len(target_days)), widths=0.6, patch_artist=True,
                     showfliers=True, flierprops=dict(marker="o", markersize=4, alpha=0.6))

    for patch in bp["boxes"]:
        patch.set_facecolor("#e8f4f8")
        patch.set_edgecolor("#2c7fb8")
        patch.set_linewidth(1.2)
    for whisker in bp["whiskers"]:
        whisker.set_color("#2c7fb8")
    for cap in bp["caps"]:
        cap.set_color("#2c7fb8")
    for median in bp["medians"]:
        median.set_color("#d64a6b")
        median.set_linewidth(2.0)

    ax.set_xticks(range(len(target_days)))
    ax.set_xticklabels([f"D{d}" for d in target_days])
    ax.set_xlabel("Target Day")
    ax.set_ylabel("Performance Decrease (%)")
    ax.set_title("Day-to-Day Configuration Transferability")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_cross_year_attack_transfer(
    results: Dict[str, dict],
    output_path: Path,
) -> None:
    """Bar chart comparing IDS2017 config vs IDS2018 oracle per attack family."""
    attacks = sorted(results.keys())
    x = np.arange(len(attacks))
    width = 0.35

    oracle_vals = [results[a]["p_robust_2018_oracle"] for a in attacks]
    transfer_vals = [results[a]["p_robust_2018_from_2017"] for a in attacks]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    bars1 = ax.bar(x - width / 2, oracle_vals, width, label="IDS2018 Oracle", color="#d64a6b", alpha=0.85)
    bars2 = ax.bar(x + width / 2, transfer_vals, width, label="IDS2017→IDS2018", color="#1f77b4", alpha=0.85)

    ax.set_xlabel("Attack Family")
    ax.set_ylabel("Robustness (ROC-AUC)")
    ax.set_title("Cross-Year Attack-Family Configuration Transfer")
    ax.set_xticks(x)
    ax.set_xticklabels(attacks, rotation=45, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
