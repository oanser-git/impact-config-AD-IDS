"""CLI: Run oracle experiment for all days."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_all_days
from src.experiments.oracle import run_oracle_all_days


def main():
    parser = argparse.ArgumentParser(description="Run per-day oracle BO experiment.")
    parser.add_argument("--output-dir", default="results/oracle", help="Where to save results.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    days = load_all_days()
    print(f"Loaded {len(days)} day(s): {sorted(days.keys())}")

    run_oracle_all_days(
        days_dict=days,
        random_state=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Oracle results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
