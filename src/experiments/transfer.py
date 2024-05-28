"""Transfer experiments: day-to-day and cross-year attack-family transfer."""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.features import build_feature_pipeline
from src.data.loader import load_config, split_benign_attack
from src.data.splitter import create_outer_folds
from src.evaluation.protocol import evaluate_single_outer_fold


def compute_ppd(
    p_robust_i_i: float,
    p_robust_i_j: float,
) -> float:
    """Performance Decrease Percentage (PPD)."""
    if abs(p_robust_i_i) < 1e-12:
        return 0.0
    return (p_robust_i_i - p_robust_i_j) / abs(p_robust_i_i) * 100.0


def run_day_to_day_transfer(
    days_dict: Dict[int, pd.DataFrame],
    oracle_results: Dict[int, dict],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/transfer",
) -> Dict[int, Dict[int, float]]:
    """Evaluate each source config on each target day.

    Returns a matrix: matrix[target_day][source_day] = ROC-AUC.
    Diagonal entries are the oracle reference (not transfer evaluations).
    """
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    benign_label = model_config["experiments"].get("benign_label", "BENIGN")
    n_outer = model_config["experiments"]["n_outer_folds"]

    # Extract oracle configs
    oracle_configs = {
        day_id: res["oracle_config"]
        for day_id, res in oracle_results.items()
    }
    oracle_rocs = {
        day_id: res["oracle_roc_auc"]
        for day_id, res in oracle_results.items()
    }

    matrix = {}
    ppd_matrix = {}

    for target_day, target_df in sorted(days_dict.items()):
        benign_df, attack_df = split_benign_attack(target_df, benign_label=benign_label)
        outer_folds = create_outer_folds(
            benign_df, attack_df, n_folds=n_outer, random_state=random_state
        )
        matrix[target_day] = {}
        ppd_matrix[target_day] = {}

        for source_day, source_cfg in sorted(oracle_configs.items()):
            if target_day == source_day:
                # Diagonal = oracle reference
                matrix[target_day][source_day] = oracle_rocs[target_day]
                ppd_matrix[target_day][source_day] = 0.0
                continue

            aucs = []
            for fold in outer_folds:
                auc = evaluate_single_outer_fold(
                    benign_train_df=fold["benign_train"],
                    benign_test_df=fold["benign_test"],
                    attack_config_df=fold["attack_config"],
                    attack_test_df=fold["attack_test"],
                    config=source_cfg,
                    feature_columns=feature_columns,
                    categorical_features=categorical_features,
                    top_n=top_n,
                )
                aucs.append(auc)
            mean_auc = float(np.mean(aucs))
            matrix[target_day][source_day] = mean_auc
            ppd = compute_ppd(oracle_rocs[target_day], mean_auc)
            ppd_matrix[target_day][source_day] = ppd

    # Save
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "day_to_day_transfer.json", "w") as f:
        json.dump(matrix, f, indent=2)
    with open(out / "day_to_day_ppd.json", "w") as f:
        json.dump(ppd_matrix, f, indent=2)

    return matrix


def run_cross_year_attack_transfer(
    ids2017_dict: Dict[int, pd.DataFrame],
    ids2018_dict: Dict[int, pd.DataFrame],
    oracle_results_2017: Dict[int, dict],
    oracle_results_2018: Dict[int, dict],
    common_attacks: List[str],
    model_config: Optional[dict] = None,
    experiment_config: Optional[dict] = None,
    random_state: int = 42,
    output_dir: str = "results/transfer",
) -> Dict[str, dict]:
    """Cross-year transfer for common attack families.

    For each common attack family a_k:
      - Build D_{a_k}^{2017} and D_{a_k}^{2018} with shared benign background from IDS2017.
      - Run oracle on both (or use precomputed oracle configs).
      - Evaluate IDS2017 config on IDS2018 attack dataset.
    """
    if model_config is None:
        model_config = load_config("config/model.yaml")
    if experiment_config is None:
        experiment_config = load_config("config/experiments.yaml")

    feature_columns = experiment_config["columns"]["feature_columns"]
    categorical_features = experiment_config["columns"]["categorical_features"]
    top_n = model_config["experiments"]["top_n_categories"]
    benign_label = model_config["experiments"].get("benign_label", "BENIGN")
    n_outer = model_config["experiments"]["n_outer_folds"]

    # Use shared benign background from IDS2017
    all_2017_benign = []
    for df in ids2017_dict.values():
        b, _ = split_benign_attack(df, benign_label=benign_label)
        all_2017_benign.append(b)
    shared_benign = pd.concat(all_2017_benign, ignore_index=True)

    results = {}
    for attack_name in common_attacks:
        # Collect attack flows from 2017 and 2018
        attacks_2017 = []
        for df in ids2017_dict.values():
            mask = df["Label"] == attack_name
            if mask.any():
                attacks_2017.append(df[mask])
        attacks_2018 = []
        for df in ids2018_dict.values():
            mask = df["Label"] == attack_name
            if mask.any():
                attacks_2018.append(df[mask])

        if not attacks_2017 or not attacks_2018:
            continue

        attack_2017 = pd.concat(attacks_2017, ignore_index=True)
        attack_2018 = pd.concat(attacks_2018, ignore_index=True)

        # Build paired datasets: shared benign + specific attack
        df_2017 = pd.concat([shared_benign, attack_2017], ignore_index=True)
        df_2018 = pd.concat([shared_benign, attack_2018], ignore_index=True)

        # Oracle configs for these paired datasets
        # For simplicity, we re-run oracle on the fly (can be cached in practice)
        from src.experiments.oracle import run_oracle_for_day
        oracle_2017 = run_oracle_for_day(
            df_2017, model_config, experiment_config, day_id=-1, random_state=random_state
        )
        oracle_2018 = run_oracle_for_day(
            df_2018, model_config, experiment_config, day_id=-1, random_state=random_state
        )

        cfg_2017 = oracle_2017["oracle_config"]
        cfg_2018 = oracle_2018["oracle_config"]

        # Evaluate both on D_2018
        benign_df, attack_df = split_benign_attack(df_2018, benign_label=benign_label)
        outer_folds = create_outer_folds(
            benign_df, attack_df, n_folds=n_outer, random_state=random_state
        )

        aucs_2017_cfg = []
        aucs_2018_cfg = []
        for fold in outer_folds:
            auc_2017 = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_test"],
                attack_config_df=fold["attack_config"],
                attack_test_df=fold["attack_test"],
                config=cfg_2017,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
            )
            aucs_2017_cfg.append(auc_2017)
            auc_2018 = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_test"],
                attack_config_df=fold["attack_config"],
                attack_test_df=fold["attack_test"],
                config=cfg_2018,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
            )
            aucs_2018_cfg.append(auc_2018)

        results[attack_name] = {
            "p_robust_2018_oracle": float(np.mean(aucs_2018_cfg)),
            "p_robust_2018_from_2017": float(np.mean(aucs_2017_cfg)),
            "config_2017": cfg_2017,
            "config_2018": cfg_2018,
        }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "cross_year_attack_transfer.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    return results
