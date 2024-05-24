"""Evaluation metrics for anomaly detection IDS."""

import numpy as np
from sklearn.metrics import roc_auc_score


def compute_roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute ROC-AUC = p_robust.

    Parameters
    ----------
    y_true : np.ndarray, shape (n_samples,)
        Binary labels: 0 = benign, 1 = attack.
    scores : np.ndarray, shape (n_samples,)
        Anomaly scores (higher = more anomalous).

    Returns
    -------
    auc : float
        Area under the ROC curve. Returns 0.5 if only one class is present.
    """
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, scores))
