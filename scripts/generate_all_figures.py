"""CLI: Generate all paper figures from saved results."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.visualization.main_results import make_main_results_figure
from src.visualization.transfer_plots import (
    plot_cross_year_attack_transfer,
    plot_day_to_day_transfer_box,
)


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(description="Generate all figures.")
    parser.add_argument("--results-dir", default="results", help="Root results directory.")
    parser.add_argument("--output-dir", default="figures", help="Where to save figures.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Main results overlays ---
    oracle_summary = load_json(Path(args.results_dir) / "oracle" / "summary.json")
    lb_dir = Path(args.results_dir) / "low_budget"
    default_res = load_json(lb_dir / "default.json") if (lb_dir / "default.json").exists() else {}
    overall_res = load_json(lb_dir / "overall.json") if (lb_dir / "overall.json").exists() else {}
    sample_res = load_json(lb_dir / "sample.json") if (lb_dir / "sample.json").exists() else {}

    days = sorted([int(k) for k in oracle_summary.keys()])
    oracle_vals = [oracle_summary[str(d)]["oracle_roc_auc"] for d in days]
    overall_vals = [overall_res.get("results", {}).get(str(d), 0.5) for d in days] if overall_res else [0.5] * len(days)
    default_vals = [default_res.get(str(d), 0.5) for d in days] if default_res else [0.5] * len(days)
    sample_vals = [sample_res.get("results", {}).get(str(d), 0.5) for d in days] if sample_res else [0.5] * len(days)

    print("Generating main results overlays ...")
    for stage in range(1, 6):
        make_main_results_figure(
            days=days,
            oracle=oracle_vals,
            overall=overall_vals,
            default=default_vals,
            sample=sample_vals,
            output_path=out_dir / f"main_results_overlay_{stage}.pdf",
            stage=stage,
        )

    # --- Transfer box plot ---
    ppd_path = Path(args.results_dir) / "transfer" / "day_to_day_ppd.json"
    if ppd_path.exists():
        print("Generating transfer box plot ...")
        ppd_matrix = load_json(ppd_path)
        plot_day_to_day_transfer_box(ppd_matrix, out_dir / "transferability_box_plot.pdf")
    else:
        print("Skipping transfer box plot (run run_transfer.py first).")

    # --- Cross-year attack transfer ---
    cross_path = Path(args.results_dir) / "transfer" / "cross_year_attack_transfer.json"
    if cross_path.exists():
        print("Generating cross-year attack transfer plot ...")
        cross_res = load_json(cross_path)
        plot_cross_year_attack_transfer(cross_res, out_dir / "attacks_transfer_IDS2017_to_IDS2018.pdf")
    else:
        print("Skipping cross-year attack plot (run run_transfer.py with cross-year first).")

    print(f"All figures saved to {out_dir}/")


if __name__ == "__main__":
    main()
