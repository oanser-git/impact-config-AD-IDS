"""Oracle experiment: per-day full Bayesian optimization."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.features import build_feature_pipeline
from src.data.loader import load_config, split_benign_attack
from src.data.splitter import create_outer_folds
from src.evaluation.protocol import (
    evaluate_single_outer_fold,
    make_inner_eval_fn,
)
from src.tuning.bayesian_opt import run_bayesian_optimization


def run_oracle_for_day(
    day_df: pd.DataFrame,
    model_config: dict,
    experiment_config: dict,
    day_id: int,
    random_state: int = 42,
) -> dict:
    """Run the oracle protocol for a single day.

    Returns a dict with:
      - outer_fold_results: list of {fold_idx, roc_auc, config}
      - oracle_roc_auc: max test ROC-AUC among folds (p_robust^*)
      - oracle_config: the argmax config (theta^*)
      - mean_roc_auc: mean of 5 fold test ROC-AUCs
    """
    benign_df, attack_df = split_benign_attack(
        day_df, benign_label=model_config["experiments"].get("benign_label", "BENIGN")
    )

    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    n_outer = model_config["experiments"]["n_outer_folds"]
    n_inner = model_config["experiments"]["n_inner_folds"]
    n_bo = model_config["experiments"]["n_bo_iterations"]
    n_seed = model_config["experiments"]["n_seed_trials"]

    outer_folds = create_outer_folds(
        benign_df, attack_df, n_folds=n_outer, random_state=random_state
    )

    fold_results = []
    for fold_idx, fold in enumerate(outer_folds):
        inner_eval = make_inner_eval_fn(
            benign_train_df=fold["benign_train"],
            attack_config_df=fold["attack_config"],
            feature_columns=feature_columns,
            categorical_features=categorical_features,
            top_n=top_n,
            n_inner_folds=n_inner,
            inner_random_state=random_state + fold_idx,
        )

        best_cfg = run_bayesian_optimization(
            inner_eval_fn=inner_eval,
            config_space=model_config["model"]["hyperparameters"],
            n_trials=n_bo,
            n_startup_trials=n_seed,
            random_state=random_state + fold_idx,
            study_name=f"day_{day_id}_fold_{fold_idx}",
        )

        # Outer evaluation with best config
        outer_auc = evaluate_single_outer_fold(
            benign_train_df=fold["benign_train"],
            benign_test_df=fold["benign_test"],
            attack_config_df=fold["attack_config"],
            attack_test_df=fold["attack_test"],
            config=best_cfg,
            feature_columns=feature_columns,
            categorical_features=categorical_features,
            top_n=top_n,
            n_inner_folds=n_inner,
            inner_random_state=random_state + fold_idx,
        )

        fold_results.append({
            "fold_idx": fold_idx,
            "roc_auc": outer_auc,
            "config": best_cfg,
        })

    rocs = [r["roc_auc"] for r in fold_results]
    mean_roc = float(np.mean(rocs))

    # Oracle = argmax (test-domain validation, non-deployable upper bound)
    best_fold_idx = int(np.argmax(rocs))
    oracle_roc = rocs[best_fold_idx]
    oracle_cfg = fold_results[best_fold_idx]["config"]

    return {
        "day_id": day_id,
        "outer_fold_results": fold_results,
        "mean_roc_auc": mean_roc,
        "oracle_roc_auc": oracle_roc,
        "oracle_config": oracle_cfg,
    }


def run_oracle_all_days(
    days_dict: Dict[int, pd.DataFrame],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/oracle",
) -> Dict[int, dict]:
    """Run oracle experiment for all available days."""
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = {}
    for day_id, df in sorted(days_dict.items()):
        print(f"[Oracle] Running day {day_id} ...")
        res = run_oracle_for_day(
            day_df=df,
            model_config=model_config,
            experiment_config=experiment_config,
            day_id=day_id,
            random_state=random_state,
        )
        results[day_id] = res

        # Save per-day
        day_file = output_path / f"day_{day_id}.json"
        with open(day_file, "w") as f:
            json.dump(res, f, indent=2, default=str)

    # Save aggregate
    summary = {
        day_id: {
            "mean_roc_auc": res["mean_roc_auc"],
            "oracle_roc_auc": res["oracle_roc_auc"],
            "oracle_config": res["oracle_config"],
        }
        for day_id, res in results.items()
    }
    with open(output_path / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    return results
