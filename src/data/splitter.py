"""Nested cross-validation splits and stratified sampling."""

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def create_outer_folds(
    benign_df: pd.DataFrame,
    attack_df: pd.DataFrame,
    n_folds: int = 5,
    random_state: int = 42,
) -> List[Dict[str, pd.DataFrame]]:
    """Create outer folds for the nested CV protocol.

    Benign flows are split into n_folds.
    Attack flows are split into n_folds.
    For each fold i:
      - benign_test = benign fold i
      - benign_train = remaining benign folds
      - attack_config = one random attack fold (for inner validation)
      - attack_test = remaining attack folds (for outer evaluation)

    Returns
    -------
    folds : list of dict
        Each dict has keys: benign_train, benign_test, attack_config, attack_test.
    """
    rng = np.random.RandomState(random_state)

    benign_indices = np.arange(len(benign_df))
    attack_indices = np.arange(len(attack_df))

    # Shuffle
    rng.shuffle(benign_indices)
    rng.shuffle(attack_indices)

    benign_folds = np.array_split(benign_indices, n_folds)
    attack_folds = np.array_split(attack_indices, n_folds)

    folds = []
    for i in range(n_folds):
        benign_test_idx = benign_folds[i]
        benign_train_idx = np.concatenate([benign_folds[j] for j in range(n_folds) if j != i])

        # Randomly pick one attack fold for inner validation
        config_fold_idx = rng.choice([j for j in range(n_folds) if j != i])
        attack_config_idx = attack_folds[config_fold_idx]
        attack_test_idx = np.concatenate([attack_folds[j] for j in range(n_folds) if j != config_fold_idx])

        folds.append({
            "benign_train": benign_df.iloc[benign_train_idx].copy(),
            "benign_test": benign_df.iloc[benign_test_idx].copy(),
            "attack_config": attack_df.iloc[attack_config_idx].copy(),
            "attack_test": attack_df.iloc[attack_test_idx].copy(),
        })

    return folds


def create_inner_folds(
    benign_train_df: pd.DataFrame,
    attack_config_df: pd.DataFrame,
    n_folds: int = 4,
    random_state: int = 42,
) -> List[Dict[str, pd.DataFrame]]:
    """Create inner folds for BO objective evaluation.

    The benign_train pool is split into n_folds.
    For each inner fold k:
      - benign_inner_train = n_folds - 1 parts
      - benign_inner_val = 1 part
      - attack_inner_val = attack_config_df (same for all inner folds)

    Returns
    -------
    inner_folds : list of dict
        Each dict has keys: benign_train, benign_val, attack_val.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    indices = np.arange(len(benign_train_df))

    inner_folds = []
    for train_idx, val_idx in kf.split(indices):
        inner_folds.append({
            "benign_train": benign_train_df.iloc[train_idx].copy(),
            "benign_val": benign_train_df.iloc[val_idx].copy(),
            "attack_val": attack_config_df.copy(),
        })

    return inner_folds


def stratified_sample(
    df: pd.DataFrame,
    sample_ratio: float = 0.1,
    label_col: str = "Label",
    random_state: int = 42,
) -> pd.DataFrame:
    """Stratified sampling preserving class distribution.

    Samples separately per traffic label (type) as described in the paper.
    """
    rng = np.random.RandomState(random_state)
    sampled_parts = []
    for label, group in df.groupby(label_col):
        n_sample = max(1, int(len(group) * sample_ratio))
        if len(group) <= n_sample:
            sampled_parts.append(group)
        else:
            idx = rng.choice(group.index, size=n_sample, replace=False)
            sampled_parts.append(group.loc[idx])
    return pd.concat(sampled_parts).reset_index(drop=True)
