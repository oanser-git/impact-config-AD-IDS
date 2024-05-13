"""Feature engineering: one-hot encoding and min–max scaling."""

from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def build_feature_pipeline(
    df: pd.DataFrame,
    feature_columns: List[str],
    categorical_features: List[str],
    top_n: int = 20,
    fitted_scaler: Optional[MinMaxScaler] = None,
    fitted_categories: Optional[dict] = None,
) -> tuple:
    """Transform raw flow DataFrame into numeric feature matrix X and binary labels y.

    Parameters
    ----------
    df : pd.DataFrame
        Raw day-level data. Must contain a 'Label' column.
    feature_columns : list of str
        The 14 feature names from the paper.
    categorical_features : list of str
        Subset of feature_columns that are categorical (ports, protocol).
    top_n : int
        Number of most frequent values to keep per categorical feature.
    fitted_scaler : MinMaxScaler or None
        If provided, apply this fitted scaler (inference mode). Otherwise fit anew.
    fitted_categories : dict or None
        If provided, use these top-N category lists (inference mode). Otherwise compute anew.

    Returns
    -------
    X : np.ndarray, shape (n_samples, n_features)
    y : np.ndarray, shape (n_samples,), binary (0=benign, 1=attack)
    scaler : MinMaxScaler
        Fitted scaler (useful for saving and reusing on other days).
    categories : dict
        Mapping feature_name -> list of top-N values + 'other'.
    """
    # Binary label
    benign_mask = df["Label"] == "BENIGN"
    y = (~benign_mask).astype(int).values  # 0 = benign, 1 = attack

    X_parts = []
    category_maps = {}

    for col in feature_columns:
        if col in categorical_features:
            # One-hot encoding with top-N + "other" bucket
            if fitted_categories is not None and col in fitted_categories:
                top_vals = fitted_categories[col]
            else:
                val_counts = df[col].value_counts()
                top_vals = val_counts.nlargest(top_n).index.tolist()
                top_vals.append("other")
                category_maps[col] = top_vals

            # Replace unseen values with "other"
            series = df[col].astype(str).copy()
            series[~series.isin(top_vals[:-1])] = "other"
            dummies = pd.get_dummies(series, prefix=col)
            # Ensure all top_vals columns exist
            expected_cols = [f"{col}_{v}" for v in top_vals]
            for c in expected_cols:
                if c not in dummies.columns:
                    dummies[c] = 0
            dummies = dummies[expected_cols]
            X_parts.append(dummies.values)
        else:
            # Numeric feature
            vals = df[[col]].values.astype(np.float64)
            # Handle infinities and NaNs
            vals = np.nan_to_num(vals, nan=0.0, posinf=0.0, neginf=0.0)
            X_parts.append(vals)
            if fitted_categories is not None:
                category_maps[col] = None  # placeholder
            else:
                category_maps[col] = None

    X_combined = np.hstack(X_parts)

    # Scale
    if fitted_scaler is not None:
        X_scaled = fitted_scaler.transform(X_combined)
        scaler = fitted_scaler
    else:
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X_combined)

    # If we didn't pass in fitted_categories, return the newly computed ones
    if fitted_categories is not None:
        categories = fitted_categories
    else:
        categories = category_maps

    return X_scaled, y, scaler, categories
