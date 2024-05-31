"""CLI: Run transfer experiments (day-to-day and optionally cross-year)."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_all_days
from src.experiments.transfer import run_day_to_day_transfer


def main():
    parser = argparse.ArgumentParser(description="Run configuration transfer experiments.")
    parser.add_argument("--oracle-dir", default="results/oracle", help="Directory with oracle results.")
    parser.add_argument("--output-dir", default="results/transfer", help="Where to save results.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    days = load_all_days()
    print(f"Loaded {len(days)} day(s): {sorted(days.keys())}")

    # Load oracle results
    oracle_dir = Path(args.oracle_dir)
    oracle_results = {}
    for day_id in sorted(days.keys()):
        fpath = oracle_dir / f"day_{day_id}.json"
        if not fpath.exists():
            print(f"ERROR: Oracle result for day {day_id} not found at {fpath}")
            print("Run scripts/run_oracle.py first.")
            sys.exit(1)
        with open(fpath) as f:
            oracle_results[day_id] = json.load(f)

    print("\n=== Running day-to-day transfer ===")
    run_day_to_day_transfer(
        days_dict=days,
        oracle_results=oracle_results,
        output_dir=args.output_dir,
        random_state=args.seed,
    )
    print(f"Transfer results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
