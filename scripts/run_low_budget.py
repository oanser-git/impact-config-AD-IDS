"""CLI: Run low-budget strategies (Default, Overall, 10% Sample)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_all_days
from src.experiments.low_budget import (
    run_default_strategy,
    run_overall_strategy,
    run_sample_strategy,
)


def main():
    parser = argparse.ArgumentParser(description="Run low-budget configuration strategies.")
    parser.add_argument("--strategies", nargs="+", choices=["default", "overall", "sample", "all"],
                        default=["all"], help="Which strategies to run.")
    parser.add_argument("--output-dir", default="results/low_budget", help="Where to save results.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    days = load_all_days()
    print(f"Loaded {len(days)} day(s): {sorted(days.keys())}")

    to_run = set(args.strategies)
    if "all" in to_run:
        to_run = {"default", "overall", "sample"}

    results = {}
    if "default" in to_run:
        print("\n=== Running Default strategy ===")
        results["default"] = run_default_strategy(
            days, output_dir=args.output_dir, random_state=args.seed
        )
    if "overall" in to_run:
        print("\n=== Running Overall strategy ===")
        results["overall"] = run_overall_strategy(
            days, output_dir=args.output_dir, random_state=args.seed
        )
    if "sample" in to_run:
        print("\n=== Running 10% Sample strategy ===")
        results["sample"] = run_sample_strategy(
            days, output_dir=args.output_dir, random_state=args.seed
        )

    summary_path = Path(args.output_dir) / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nLow-budget results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
