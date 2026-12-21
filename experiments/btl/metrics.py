"""Evaluation metrics (Section 3.4). Log loss is the main metric."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score

EPS = 1e-15


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    y = np.asarray(y, dtype=int)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def brier_score(y, p):
    # Binary: squared error of p(positive). Multiclass: squared distance to the one-hot label.
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    if p.shape[1] == 2:
        return float(np.mean((p[:, 1] - y) ** 2))
    return float(np.mean(np.sum((p - np.eye(p.shape[1])[y]) ** 2, axis=1)))


def predict_labels(p):
    # Binary: positive when p(positive) >= 0.5. Multiclass: most probable class.
    p = np.asarray(p, dtype=float)
    if p.shape[1] == 2:
        return (p[:, 1] >= 0.5).astype(int)
    return p.argmax(axis=1)


def evaluate(y, p):
    return {
        "log_loss": log_loss(y, p),
        "brier": brier_score(y, p),
        "balanced_accuracy": float(balanced_accuracy_score(y, predict_labels(p))),
    }
