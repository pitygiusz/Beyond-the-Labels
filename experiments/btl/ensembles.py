"""Combinations of a tabular classifier with a TDM (Section 4.1) and their tuning (4.2).

Notation: ``p_tab`` = tabular classifier, ``p_tdm`` = decision model, both (n, K).
``weight`` is the TDM's share: p = (1 - weight) * p_tab + weight * p_tdm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .metrics import log_loss
from .models import TabularClassifier


@dataclass(frozen=True)
class CombinedPrediction:
    probabilities: np.ndarray
    tdm_used: np.ndarray  # (n,) bool: rows that needed a TDM call

    @property
    def tdm_call_rate(self) -> float:
        return float(np.mean(self.tdm_used)) if len(self.tdm_used) else 0.0


def weighted_average(p_tab: np.ndarray, p_tdm: np.ndarray, weight: float) -> CombinedPrediction:
    p = (1.0 - weight) * p_tab + weight * p_tdm
    return CombinedPrediction(p, np.full(len(p), weight > 0))


def confidence_cascade(p_tab: np.ndarray, p_tdm: np.ndarray, threshold: float,
                       mix: float = 0.5) -> CombinedPrediction:
    """Accept the classifier when max class probability >= threshold; otherwise average with the TDM."""
    routed = p_tab.max(axis=1) < threshold
    p = np.where(routed[:, None], (1.0 - mix) * p_tab + mix * p_tdm, p_tab)
    return CombinedPrediction(p, routed)


def _select(candidates: tuple[float, ...], combine, y: np.ndarray) -> tuple[float, pd.DataFrame]:
    """Lowest validation log loss; ties go to fewer TDM calls, then the smaller value."""
    rows = []
    for value in candidates:
        out = combine(value)
        rows.append({"value": value, "val_log_loss": log_loss(y, out.probabilities),
                     "tdm_calls": int(out.tdm_used.sum())})
    table = pd.DataFrame(rows)
    best = table["val_log_loss"].min()
    tied = table[np.isclose(table["val_log_loss"], best, rtol=1e-9, atol=1e-12)]
    chosen = tied.sort_values(["tdm_calls", "value"]).iloc[0]["value"]
    return float(chosen), table


class WeightedAveraging:
    """Probability averaging. With ``weight`` set it is fixed (equal averaging uses 0.5);
    otherwise ``fit`` picks it from ``grid`` on out-of-fold predictions."""

    def __init__(self, weight: float | None = None,
                 grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)) -> None:
        self.weight = weight
        self.grid = grid

    def fit(self, y: np.ndarray, p_tab: np.ndarray, p_tdm: np.ndarray) -> "WeightedAveraging":
        candidates = (self.weight,) if self.weight is not None else self.grid
        self.weight_, self.selection_ = _select(candidates, lambda w: weighted_average(p_tab, p_tdm, w), y)
        self.val_log_loss_ = float(self.selection_.set_index("value").loc[self.weight_, "val_log_loss"])
        return self

    def predict(self, p_tab: np.ndarray, p_tdm: np.ndarray) -> CombinedPrediction:
        return weighted_average(p_tab, p_tdm, self.weight_)


class ConfidenceCascade:
    """Classifier first; rows below the confidence threshold are averaged with the TDM."""

    def __init__(self, grid: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0), mix: float = 0.5) -> None:
        self.grid = grid
        self.mix = mix

    def fit(self, y: np.ndarray, p_tab: np.ndarray, p_tdm: np.ndarray) -> "ConfidenceCascade":
        self.threshold_, self.selection_ = _select(
            self.grid, lambda t: confidence_cascade(p_tab, p_tdm, t, self.mix), y)
        self.val_log_loss_ = float(self.selection_.set_index("value").loc[self.threshold_, "val_log_loss"])
        return self

    def predict(self, p_tab: np.ndarray, p_tdm: np.ndarray) -> CombinedPrediction:
        return confidence_cascade(p_tab, p_tdm, self.threshold_, self.mix)


def tdm_feature_block(p_tdm: np.ndarray) -> np.ndarray:
    """Binary: one column with p(positive). Multiclass: one column per class."""
    p_tdm = np.asarray(p_tdm, dtype=float)
    return p_tdm[:, [1]] if p_tdm.shape[1] == 2 else p_tdm


class TDMFeatureClassifier:
    """A tabular classifier with the zero-shot TDM probability as an extra feature."""

    def __init__(self, base: TabularClassifier) -> None:
        self.base = base

    def fit(self, X: pd.DataFrame, y: np.ndarray, p_tdm: np.ndarray) -> "TDMFeatureClassifier":
        self.base.fit(X, y, extra=tdm_feature_block(p_tdm))
        return self

    def predict_proba(self, X: pd.DataFrame, p_tdm: np.ndarray) -> np.ndarray:
        return self.base.predict_proba(X, extra=tdm_feature_block(p_tdm))
