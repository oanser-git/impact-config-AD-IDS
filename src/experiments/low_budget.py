"""Low-budget configuration strategies: Default, Overall, 10% Sample."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.features import build_feature_pipeline
from src.data.loader import load_config, split_benign_attack
from src.data.splitter import create_outer_folds, stratified_sample
from src.evaluation.protocol import (
    evaluate_single_outer_fold,
    make_inner_eval_fn,
)
from src.experiments.oracle import run_oracle_for_day


def run_default_strategy(
    days_dict: Dict[int, pd.DataFrame],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/low_budget",
) -> Dict[int, float]:
    """Evaluate library default configuration on each day."""
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    default_cfg = model_config["model"]["default"]
    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    n_outer = model_config["experiments"]["n_outer_folds"]
    benign_label = model_config["experiments"].get("benign_label", "BENIGN")

    results = {}
    for day_id, df in sorted(days_dict.items()):
        benign_df, attack_df = split_benign_attack(df, benign_label=benign_label)
        outer_folds = create_outer_folds(
            benign_df, attack_df, n_folds=n_outer, random_state=random_state
        )
        aucs = []
        for fold in outer_folds:
            auc = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_test"],
                attack_config_df=fold["attack_config"],
                attack_test_df=fold["attack_test"],
                config=default_cfg,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
            )
            aucs.append(auc)
        results[day_id] = float(np.mean(aucs))

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "default.json", "w") as f:
        json.dump(results, f, indent=2)

    return results


def run_overall_strategy(
    days_dict: Dict[int, pd.DataFrame],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/low_budget",
) -> Dict[int, float]:
    """Run BO on pooled all-days data, then evaluate the single config per day."""
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    benign_label = model_config["experiments"].get("benign_label", "BENIGN")
    n_outer = model_config["experiments"]["n_outer_folds"]

    # Pool all days
    pooled_df = pd.concat(days_dict.values(), ignore_index=True)
    print("[Overall] Running BO on pooled dataset ...")
    oracle_res = run_oracle_for_day(
        day_df=pooled_df,
        model_config=model_config,
        experiment_config=experiment_config,
        day_id=-1,  # pooled
        random_state=random_state,
    )
    overall_cfg = oracle_res["oracle_config"]

    # Evaluate on each individual day
    results = {}
    for day_id, df in sorted(days_dict.items()):
        benign_df, attack_df = split_benign_attack(df, benign_label=benign_label)
        outer_folds = create_outer_folds(
            benign_df, attack_df, n_folds=n_outer, random_state=random_state
        )
        aucs = []
        for fold in outer_folds:
            auc = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_test"],
                attack_config_df=fold["attack_config"],
                attack_test_df=fold["attack_test"],
                config=overall_cfg,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
            )
            aucs.append(auc)
        results[day_id] = float(np.mean(aucs))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "overall.json", "w") as f:
        json.dump({"config": overall_cfg, "results": results}, f, indent=2)

    return results


def run_sample_strategy(
    days_dict: Dict[int, pd.DataFrame],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/low_budget",
) -> Dict[int, float]:
    """Run BO on a stratified 10% sample per day, evaluate on full day."""
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    sample_ratio = model_config["experiments"]["sample_ratio"]
    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    benign_label = model_config["experiments"].get("benign_label", "BENIGN")
    n_outer = model_config["experiments"]["n_outer_folds"]

    results = {}
    configs = {}
    for day_id, df in sorted(days_dict.items()):
        print(f"[Sample] Running day {day_id} ...")
        sample_df = stratified_sample(
            df, sample_ratio=sample_ratio, label_col="Label", random_state=random_state
        )
        oracle_res = run_oracle_for_day(
            day_df=sample_df,
            model_config=model_config,
            experiment_config=experiment_config,
            day_id=day_id,
            random_state=random_state,
        )
        sample_cfg = oracle_res["oracle_config"]
        configs[day_id] = sample_cfg

        # Evaluate on FULL day
        benign_df, attack_df = split_benign_attack(df, benign_label=benign_label)
        outer_folds = create_outer_folds(
            benign_df, attack_df, n_folds=n_outer, random_state=random_state
        )
        aucs = []
        for fold in outer_folds:
            auc = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_test"],
                attack_config_df=fold["attack_config"],
                attack_test_df=fold["attack_test"],
                config=sample_cfg,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
            )
            aucs.append(auc)
        results[day_id] = float(np.mean(aucs))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sample.json", "w") as f:
        json.dump({"configs": configs, "results": results}, f, indent=2)

    return results
