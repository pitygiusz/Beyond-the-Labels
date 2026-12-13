"""Evaluation metrics (Section 3.4). Log loss is the primary metric."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score

EPS = 1e-15


def _clip(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=int)
    return float(-np.mean(np.log(_clip(p)[np.arange(len(y)), y])))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    """Binary: mean (p_pos - y)^2. Multiclass: mean squared distance to the one-hot label."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if p.shape[1] == 2:
        return float(np.mean((p[:, 1] - y) ** 2))
    return float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def predict_labels(p: np.ndarray) -> np.ndarray:
    """Binary: positive when p_pos >= 0.5. Multiclass: argmax."""
    p = np.asarray(p, dtype=float)
    return (p[:, 1] >= 0.5).astype(int) if p.shape[1] == 2 else p.argmax(axis=1)


def evaluate(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or len(p) != len(y):
        raise ValueError("Probabilities must be (n_rows, n_classes).")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Probability rows must sum to 1.")
    return {
        "log_loss": log_loss(y, p),
        "brier": brier_score(y, p),
        "balanced_accuracy": float(balanced_accuracy_score(y, predict_labels(p))),
    }
