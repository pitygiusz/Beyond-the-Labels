"""Tabular classifiers from Table 3 behind one interface.

Hyperparameters are fixed in advance (no tuning on few-shot data); override them
with ``params`` if needed. LightGBM defaults are lowered for tiny training sets:
with the library default ``min_child_samples=20`` it cannot split 8-64 rows at all.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .preprocessing import TabularPreprocessor


def _logreg(seed: int, params: dict) -> Any:
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(**{"C": 1.0, "max_iter": 5000, **params})


def _random_forest(seed: int, params: dict) -> Any:
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(**{"n_estimators": 500, "random_state": seed, "n_jobs": -1, **params})


def _lightgbm(seed: int, params: dict) -> Any:
    from lightgbm import LGBMClassifier
    defaults = {
        "n_estimators": 200, "learning_rate": 0.05, "num_leaves": 15,
        "min_child_samples": 2, "min_data_in_bin": 1, "reg_lambda": 1.0,
        "random_state": seed, "n_jobs": 1, "verbose": -1,
    }
    return LGBMClassifier(**{**defaults, **params})


def _tabpfn(seed: int, params: dict) -> Any:
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(**{"random_state": seed, **params})


def _free_gpu_memory() -> None:
    """Return the memory that PyTorch caches between predictions."""
    import gc

    import torch
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


@dataclass(frozen=True)
class ModelSpec:
    build: Callable[[int, dict], Any]
    impute: bool
    scale: bool
    module: str
    label: str
    default_params: dict = field(default_factory=dict)
    predict_batch_size: int = 10_000


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "logreg": ModelSpec(_logreg, impute=True, scale=True, module="sklearn", label="Logistic regression"),
    "rf": ModelSpec(_random_forest, impute=True, scale=False, module="sklearn", label="Random Forest"),
    "lightgbm": ModelSpec(_lightgbm, impute=False, scale=False, module="lightgbm", label="LightGBM"),
    "tabpfn": ModelSpec(_tabpfn, impute=False, scale=False, module="tabpfn", label="TabPFN",
                        predict_batch_size=500),
}


def export_tabpfn_token(env_path) -> bool:
    """Copy TABPFN_TOKEN from a .env file into the environment (TabPFN reads it there)."""
    import os
    from pathlib import Path
    if not os.getenv("TABPFN_TOKEN") and Path(env_path).is_file():
        from dotenv import dotenv_values
        token = (dotenv_values(env_path).get("TABPFN_TOKEN") or "").strip()
        if token:
            os.environ["TABPFN_TOKEN"] = token
    return bool(os.getenv("TABPFN_TOKEN"))


def check_available(names: tuple[str, ...] | list[str]) -> None:
    for name in names:
        if name not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model {name!r}; choose from {sorted(MODEL_REGISTRY)}.")
        module = MODEL_REGISTRY[name].module
        if importlib.util.find_spec(module) is None:
            raise ImportError(f"Model {name!r} needs the '{module}' package, which is not installed.")


class TabularClassifier:
    """Preprocessing + estimator; probabilities always have one column per class.

    ``extra`` is an optional block of features appended after preprocessing
    (used for the TDM probability as a feature).
    """

    def __init__(self, model: str, n_classes: int, categorical_features: list[str],
                 numeric_features: list[str], seed: int = 0, params: dict | None = None,
                 predict_batch_size: int | None = None) -> None:
        if model not in MODEL_REGISTRY:
            raise KeyError(f"Unknown model {model!r}.")
        self.model = model
        self.n_classes = n_classes
        self.categorical_features = list(categorical_features)
        self.numeric_features = list(numeric_features)
        self.seed = seed
        self.params = dict(params or {})
        # Test rows do not influence each other; batches only limit the GPU memory.
        self.predict_batch_size = predict_batch_size or self.spec.predict_batch_size

    @property
    def spec(self) -> ModelSpec:
        return MODEL_REGISTRY[self.model]

    def fit(self, X: pd.DataFrame, y: np.ndarray, extra: np.ndarray | None = None) -> "TabularClassifier":
        y = np.asarray(y, dtype=int)
        self.preprocessor_ = TabularPreprocessor(
            self.categorical_features, self.numeric_features,
            impute=self.spec.impute, scale=self.spec.scale,
        ).fit(X)
        self.estimator_ = self.spec.build(self.seed, {**self.spec.default_params, **self.params})
        self.estimator_.fit(self._design(X, extra), y)
        self.classes_ = np.asarray(self.estimator_.classes_, dtype=int)
        return self

    def predict_proba(self, X: pd.DataFrame, extra: np.ndarray | None = None) -> np.ndarray:
        Z = self._design(X, extra)
        parts = [self._predict_batch(Z[i:i + self.predict_batch_size])
                 for i in range(0, len(Z), self.predict_batch_size)]
        raw = np.vstack(parts) if parts else np.empty((0, len(self.classes_)))
        proba = np.zeros((len(Z), self.n_classes))
        proba[:, self.classes_] = raw
        return proba

    def _predict_batch(self, Z: np.ndarray) -> np.ndarray:
        """Predict one batch; if the GPU memory runs out, free it and halve the batch."""
        try:
            return self.estimator_.predict_proba(Z)
        except Exception as error:
            if "OutOfMemory" not in type(error).__name__ or len(Z) < 2:
                raise
        finally:
            if self.model == "tabpfn":
                _free_gpu_memory()
        half = len(Z) // 2
        return np.vstack([self._predict_batch(Z[:half]), self._predict_batch(Z[half:])])

    def _design(self, X: pd.DataFrame, extra: np.ndarray | None) -> np.ndarray:
        Z = self.preprocessor_.transform(X)
        if extra is None:
            return Z
        extra = np.asarray(extra, dtype=float).reshape(len(Z), -1)
        return np.hstack([Z, extra])
