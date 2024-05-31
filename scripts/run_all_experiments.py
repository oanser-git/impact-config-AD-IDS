"""Run all experiments with a configurable BO budget."""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_all_days, load_config
from src.experiments.low_budget import (
    run_default_strategy,
    run_overall_strategy,
    run_sample_strategy,
)
from src.experiments.oracle import run_oracle_all_days
from src.experiments.transfer import run_day_to_day_transfer


def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(description="Run all experiments.")
    parser.add_argument("--bo-iterations", type=int, default=30, help="BO iterations (default 30 for speed).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output-dir", default="results", help="Root results directory.")
    args = parser.parse_args()

    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("Loading configuration...")
    model_config = load_config("config/model.yaml")
    experiment_config = load_config("config/experiments.yaml")

    # Override BO budget
    original_bo = model_config["experiments"]["n_bo_iterations"]
    original_seed = model_config["experiments"]["n_seed_trials"]
    model_config["experiments"]["n_bo_iterations"] = args.bo_iterations
    model_config["experiments"]["n_seed_trials"] = max(2, args.bo_iterations // 10)

    logger.info(f"BO iterations: {args.bo_iterations} (original: {original_bo})")
    logger.info(f"Seed trials: {model_config['experiments']['n_seed_trials']}")

    days = load_all_days()
    logger.info(f"Loaded {len(days)} day(s): {sorted(days.keys())}")

    # --- Oracle ---
    logger.info("\n" + "=" * 50)
    logger.info("RUNNING ORACLE EXPERIMENT")
    logger.info("=" * 50)
    oracle_results = run_oracle_all_days(
        days_dict=days,
        model_config=model_config,
        experiment_config=experiment_config,
        random_state=args.seed,
        output_dir=f"{args.output_dir}/oracle",
    )
    logger.info("Oracle done.")

    # --- Low Budget ---
    logger.info("\n" + "=" * 50)
    logger.info("RUNNING LOW-BUDGET STRATEGIES")
    logger.info("=" * 50)

    logger.info("Default strategy...")
    default_res = run_default_strategy(
        days, model_config=model_config, experiment_config=experiment_config,
        output_dir=f"{args.output_dir}/low_budget", random_state=args.seed,
    )

    logger.info("Overall strategy...")
    overall_res = run_overall_strategy(
        days, model_config=model_config, experiment_config=experiment_config,
        output_dir=f"{args.output_dir}/low_budget", random_state=args.seed,
    )

    logger.info("10% Sample strategy...")
    sample_res = run_sample_strategy(
        days, model_config=model_config, experiment_config=experiment_config,
        output_dir=f"{args.output_dir}/low_budget", random_state=args.seed,
    )

    # --- Transfer ---
    logger.info("\n" + "=" * 50)
    logger.info("RUNNING DAY-TO-DAY TRANSFER")
    logger.info("=" * 50)
    oracle_summary_path = Path(args.output_dir) / "oracle" / "summary.json"
    with open(oracle_summary_path) as f:
        oracle_summary = json.load(f)
    # Convert string keys back to int
    oracle_results_loaded = {
        int(day_id): res for day_id, res in oracle_summary.items()
    }
    run_day_to_day_transfer(
        days_dict=days,
        oracle_results=oracle_results_loaded,
        model_config=model_config,
        experiment_config=experiment_config,
        random_state=args.seed,
        output_dir=f"{args.output_dir}/transfer",
    )
    logger.info("Transfer done.")

    logger.info("\n" + "=" * 50)
    logger.info("ALL EXPERIMENTS COMPLETE")
    logger.info("=" * 50)
    logger.info(f"Results saved to: {args.output_dir}/")


if __name__ == "__main__":
    main()
