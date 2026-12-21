"""The tabular classifiers from Table 3 behind one interface.

Hyperparameters are fixed in advance. LightGBM needs smaller leaves than its default:
with min_child_samples=20 it cannot split 8-64 rows at all.
"""
import os
from pathlib import Path

import numpy as np

from .preprocessing import TabularPreprocessor

# Which models get imputed / scaled numeric columns. LightGBM and TabPFN handle missing values.
IMPUTE = {"logreg": True, "rf": True, "lightgbm": False, "tabpfn": False}
SCALE = {"logreg": True, "rf": False, "lightgbm": False, "tabpfn": False}
# TabPFN predicts the test set in batches to save GPU memory; test rows do not affect each other.
BATCH_SIZE = {"logreg": 10_000, "rf": 10_000, "lightgbm": 10_000, "tabpfn": 500}


def build_model(name, seed):
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=1.0, max_iter=5000)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=-1)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=2,
                              min_data_in_bin=1, reg_lambda=1.0, random_state=seed, n_jobs=1, verbose=-1)
    if name == "tabpfn":
        from tabpfn import TabPFNClassifier
        return TabPFNClassifier(random_state=seed)
    raise ValueError(f"Unknown model {name}")


def export_tabpfn_token(env_path):
    """Copy TABPFN_TOKEN from a .env file into the environment, where TabPFN looks for it."""
    if not os.getenv("TABPFN_TOKEN") and Path(env_path).is_file():
        from dotenv import dotenv_values
        token = (dotenv_values(env_path).get("TABPFN_TOKEN") or "").strip()
        if token:
            os.environ["TABPFN_TOKEN"] = token
    return bool(os.getenv("TABPFN_TOKEN"))


class TabularClassifier:
    """Preprocessing + model. predict_proba always returns one column per class.

    extra is an optional block of columns added after preprocessing (the TDM probability as a feature).
    """

    def __init__(self, model, n_classes, categorical_features, numeric_features, seed=0):
        self.model = model
        self.n_classes = n_classes
        self.categorical_features = list(categorical_features)
        self.numeric_features = list(numeric_features)
        self.seed = seed

    def fit(self, X, y, extra=None):
        y = np.asarray(y, dtype=int)
        self.preprocessor_ = TabularPreprocessor(self.categorical_features, self.numeric_features,
                                                 impute=IMPUTE[self.model], scale=SCALE[self.model]).fit(X)
        self.estimator_ = build_model(self.model, self.seed)
        self.estimator_.fit(self._design(X, extra), y)
        self.classes_ = np.asarray(self.estimator_.classes_, dtype=int)
        return self

    def predict_proba(self, X, extra=None):
        Z = self._design(X, extra)
        size = BATCH_SIZE[self.model]
        parts = []
        for start in range(0, len(Z), size):
            parts.append(self.estimator_.predict_proba(Z[start:start + size]))
        if parts:
            raw = np.vstack(parts)
        else:
            raw = np.empty((0, len(self.classes_)))
        # A class missing from the training rows gets probability 0.
        proba = np.zeros((len(Z), self.n_classes))
        proba[:, self.classes_] = raw
        return proba

    def _design(self, X, extra):
        Z = self.preprocessor_.transform(X)
        if extra is None:
            return Z
        extra = np.asarray(extra, dtype=float).reshape(len(Z), -1)
        return np.hstack([Z, extra])
