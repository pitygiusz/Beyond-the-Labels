"""Experiment settings fixed by the project plan (Sections 3.3 and 4.2)."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    # Validation procedure (Section 3.3).
    seeds: tuple[int, ...] = (11, 22, 33)
    pool_size: int = 128
    budgets: tuple[int, ...] = (8, 16, 32, 64)
    n_folds: int = 4
    min_per_class: int = 4

    # Models (Section 3.2, Table 3).
    standalone_models: tuple[str, ...] = ("logreg", "rf", "lightgbm", "tabpfn")
    ensemble_models: tuple[str, ...] = ("lightgbm", "tabpfn")

    # Ensemble parameters (Section 4.2). Weight = share of the TDM in the average.
    equal_weight: float = 0.5
    weight_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    threshold_grid: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    cascade_mix: float = 0.5
    tdm_feature: bool = True  # also train the classifiers with the TDM probabilities as features

    # Recalibration of the TDM on budget rows (extension beyond the plan).
    # "identity": temperature + bias shrunk towards the raw TDM; "logistic": L2 logistic regression.
    calibrator: str = "identity"
    calibration_strength: float = 1.0

    def __post_init__(self) -> None:
        if max(self.budgets) > self.pool_size:
            raise ValueError("Every budget must fit in the labelled pool.")
        if self.min_per_class < self.n_folds:
            raise ValueError("min_per_class < n_folds breaks the stratified k-fold split.")
        if not set(self.ensemble_models) <= set(self.standalone_models):
            raise ValueError("Ensemble base models must also be run standalone.")
