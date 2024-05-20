"""Isolation Forest wrapper using the isotree backend."""

from typing import Optional

import numpy as np


class IsolationForestModel:
    """Wrapper around isotree.IsolationForest matching the paper's 7 hyperparameters."""

    def __init__(
        self,
        sample_size: int = 256,
        ntrees: int = 100,
        max_depth: int = 10,
        ncol_sample: float = 1.0,
        prob_pick_col_by_range: float = 0.0,
        min_gain: float = 0.0,
        ntry: int = 10,
        nthreads: int = -1,
        random_state: Optional[int] = None,
    ):
        self.config = {
            "sample_size": sample_size,
            "ntrees": ntrees,
            "max_depth": max_depth,
            "ncol_sample": ncol_sample,
            "prob_pick_col_by_range": prob_pick_col_by_range,
            "min_gain": min_gain,
            "ntry": ntry,
            "nthreads": nthreads,
            "random_state": random_state,
        }
        self.model = None

    def fit(self, X_benign: np.ndarray) -> "IsolationForestModel":
        """Train on benign data only (unsupervised anomaly detection)."""
        try:
            from isotree import IsolationForest
        except ImportError as exc:
            raise ImportError(
                "isotree is required but not installed. "
                "Run: pip install isotree"
            ) from exc

        self.model = IsolationForest(
            sample_size=self.config["sample_size"],
            ntrees=self.config["ntrees"],
            max_depth=self.config["max_depth"],
            ncols_per_tree=self.config["ncol_sample"],
            prob_pick_col_by_range=self.config["prob_pick_col_by_range"],
            min_gain=self.config["min_gain"],
            ntry=self.config["ntry"],
            nthreads=self.config["nthreads"],
            random_state=self.config["random_state"],
        )
        self.model.fit(X_benign)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (higher = more anomalous)."""
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")
        # isotree: try decision_function first, then predict
        if hasattr(self.model, "decision_function"):
            scores = self.model.decision_function(X)
        else:
            scores = self.model.predict(X)
        scores = np.asarray(scores).ravel()
        return scores
