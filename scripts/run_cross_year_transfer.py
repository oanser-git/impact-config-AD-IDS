"""CLI: Run cross-year attack-family transfer experiment."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_all_days, load_config
from src.experiments.transfer import run_cross_year_attack_transfer


def main():
    parser = argparse.ArgumentParser(description="Run cross-year attack-family transfer.")
    parser.add_argument("--oracle-dir", default="results/oracle", help="Oracle results directory.")
    parser.add_argument("--output-dir", default="results/transfer", help="Output directory.")
    parser.add_argument("--common-attacks", nargs="+", default=None,
                        help="List of common attack family names. If not provided, auto-detects from data.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    days = load_all_days()
    config = load_config("config/experiments.yaml")

    ids2017_days = {d: df for d, df in days.items() if d in config["datasets"]["ids2017_days"]}
    ids2018_days = {d: df for d, df in days.items() if d in config["datasets"]["ids2018_days"]}

    if not ids2017_days or not ids2018_days:
        print("ERROR: Need both IDS2017 and IDS2018 days for cross-year transfer.")
        sys.exit(1)

    # Auto-detect common attacks if not provided
    common_attacks = args.common_attacks
    if common_attacks is None:
        attacks_2017 = set()
        for df in ids2017_days.values():
            attacks_2017.update(df[df["Label"] != "BENIGN"]["Label"].unique())
        attacks_2018 = set()
        for df in ids2018_days.values():
            attacks_2018.update(df[df["Label"] != "BENIGN"]["Label"].unique())
        common_attacks = sorted(attacks_2017 & attacks_2018)
        print(f"Auto-detected {len(common_attacks)} common attack families: {common_attacks}")

    if not common_attacks:
        print("No common attacks found between IDS2017 and IDS2018.")
        sys.exit(0)

    run_cross_year_attack_transfer(
        ids2017_dict=ids2017_days,
        ids2018_dict=ids2018_days,
        oracle_results_2017={},  # Will be computed on-the-fly in the function
        oracle_results_2018={},  # Will be computed on-the-fly in the function
        common_attacks=common_attacks,
        random_state=args.seed,
        output_dir=args.output_dir,
    )
    print(f"Cross-year attack transfer results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
