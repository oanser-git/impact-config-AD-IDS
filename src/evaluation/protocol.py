"""Evaluation protocol: nested CV evaluation for a single outer fold."""

from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.features import build_feature_pipeline
from src.data.splitter import create_inner_folds
from src.evaluation.metrics import compute_roc_auc
from src.models.isolation_forest import IsolationForestModel


def evaluate_single_outer_fold(
    benign_train_df: pd.DataFrame,
    benign_test_df: pd.DataFrame,
    attack_config_df: pd.DataFrame,
    attack_test_df: pd.DataFrame,
    config: Dict,
    feature_columns: List[str],
    categorical_features: List[str],
    top_n: int = 20,
    n_inner_folds: int = 4,
    inner_random_state: int = 42,
) -> float:
    """Evaluate one configuration on one outer fold (retrain + test).

    Parameters
    ----------
    benign_train_df, benign_test_df : pd.DataFrame
    attack_config_df : pd.DataFrame
        Attack fold used for inner validation.
    attack_test_df : pd.DataFrame
        Attack folds held out for outer test.
    config : dict
        Hyperparameter configuration for IsolationForestModel.
    feature_columns, categorical_features : list
    top_n : int
    n_inner_folds : int
    inner_random_state : int

    Returns
    -------
    roc_auc : float
        ROC-AUC on the outer test set (benign_test + attack_test).
    """
    # Fit preprocessing on benign_train
    train_combined = pd.concat([benign_train_df, attack_config_df], ignore_index=True)
    X_train_all, y_train_all, scaler, categories = build_feature_pipeline(
        train_combined,
        feature_columns=feature_columns,
        categorical_features=categorical_features,
        top_n=top_n,
    )

    # Separate benign training features
    n_benign = len(benign_train_df)
    X_benign_train = X_train_all[:n_benign]

    # Train IF on benign only
    model = IsolationForestModel(**config)
    model.fit(X_benign_train)

    # Transform outer test
    test_combined = pd.concat([benign_test_df, attack_test_df], ignore_index=True)
    X_test, y_test, _, _ = build_feature_pipeline(
        test_combined,
        feature_columns=feature_columns,
        categorical_features=categorical_features,
        top_n=top_n,
        fitted_scaler=scaler,
        fitted_categories=categories,
    )

    # Score
    scores = model.decision_function(X_test)
    auc = compute_roc_auc(y_test, scores)
    return auc


def make_inner_eval_fn(
    benign_train_df: pd.DataFrame,
    attack_config_df: pd.DataFrame,
    feature_columns: List[str],
    categorical_features: List[str],
    top_n: int = 20,
    n_inner_folds: int = 4,
    inner_random_state: int = 42,
) -> Callable[[Dict], float]:
    """Return a function that evaluates a config via inner CV mean ROC-AUC.

    This is the objective fed into Bayesian optimization.
    """
    def inner_eval_fn(config: Dict) -> float:
        inner_folds = create_inner_folds(
            benign_train_df,
            attack_config_df,
            n_folds=n_inner_folds,
            random_state=inner_random_state,
        )
        aucs = []
        for fold in inner_folds:
            auc = evaluate_single_outer_fold(
                benign_train_df=fold["benign_train"],
                benign_test_df=fold["benign_val"],
                attack_config_df=fold["attack_val"],
                attack_test_df=fold["attack_val"],
                config=config,
                feature_columns=feature_columns,
                categorical_features=categorical_features,
                top_n=top_n,
                n_inner_folds=n_inner_folds,
                inner_random_state=inner_random_state,
            )
            aucs.append(auc)
        return float(np.mean(aucs))

    return inner_eval_fn
