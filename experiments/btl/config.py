"""Experiment settings from the project plan (Sections 3.3 and 4.2)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    # Validation procedure (Section 3.3).
    seeds: tuple = (11, 22, 33)
    pool_size: int = 128
    budgets: tuple = (8, 16, 32, 64)
    n_folds: int = 4
    min_per_class: int = 4

    # Models (Section 3.2, Table 3).
    standalone_models: tuple = ("logreg", "rf", "lightgbm", "tabpfn")
    ensemble_models: tuple = ("lightgbm", "tabpfn")

    # Ensemble parameters (Section 4.2). The weight is the share of the TDM in the average.
    equal_weight: float = 0.5
    weight_grid: tuple = (0.0, 0.25, 0.5, 0.75, 1.0)
    threshold_grid: tuple = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    cascade_mix: float = 0.5

    # Recalibration of the TDM on the labelled rows (not in the plan).
    # "identity": temperature + bias pulled towards the raw TDM, "logistic": L2 logistic regression.
    calibrator: str = "identity"
    calibration_strength: float = 1.0
