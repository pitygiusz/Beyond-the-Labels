"""Training pipeline: every configuration of Table 3 for each dataset, seed and budget.

Per (dataset, seed, budget):
  1. stratified 4-fold split of the budget rows, shared by all methods;
  2. out-of-fold classifier predictions -> choice of weight / threshold (no test data);
  3. classifiers refitted on all budget rows and evaluated on the fixed test set.
The TDM is zero-shot, so the test set and each seed's pool are scored once.

Recorded times: `fit_s` is the final fit of the classifier on all budget rows. `tune_s` is the
extra time a method needs on top of it: out-of-fold predictions, the search for the weight or
threshold, and fitting the TDM calibrator. It is 0 for methods without tuning and excludes the
TDM requests, whose time is part of `mean_latency_ms`.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import TabularDataset, draw_few_shot_split, make_folds
from .ensembles import (ConfidenceCascade, TDMFeatureClassifier, WeightedAveraging, calibrated_out_of_fold,
                        make_calibrator)
from .metrics import evaluate
from .models import TabularClassifier, check_available
from .tdm import TDMProvider, TDMScores

log = logging.getLogger(__name__)

RESULT_COLUMNS = [
    "dataset", "seed", "budget", "n_train", "tabular", "tdm", "method", "param",
    "val_log_loss", "log_loss", "brier", "balanced_accuracy", "tdm_call_rate",
    "mean_latency_ms", "fit_s", "tune_s",
]


class ExperimentRunner:
    def __init__(self, config: ExperimentConfig = ExperimentConfig(), tdm: TDMProvider | None = None,
                 model_params: dict[str, dict] | None = None, results_path: str | Path | None = None,
                 predictions_dir: str | Path | None = None) -> None:
        check_available(config.standalone_models)
        self.config = config
        self.tdm = tdm
        self.model_params = model_params or {}
        self.results_path = Path(results_path) if results_path else None
        self.predictions_dir = Path(predictions_dir) if predictions_dir else None
        self._done = self._load_done()

    # ------------------------------------------------------------------ public
    def run(self, datasets: Iterable[TabularDataset]) -> pd.DataFrame:
        records = []
        for dataset in datasets:
            records.extend(self.run_dataset(dataset))
        return pd.DataFrame(records, columns=RESULT_COLUMNS)

    def run_dataset(self, ds: TabularDataset) -> list[dict]:
        cfg = self.config
        todo = [(s, b) for s in cfg.seeds for b in cfg.budgets if (ds.name, s, b) not in self._done]
        if not todo:
            log.info("%s: all results present, skipping.", ds.name)
            return []
        self._check_columns()
        tdm_test = None
        if self.tdm is not None:
            tdm_test = self.tdm.scores(ds, "test", np.arange(len(ds.X_test)))

        records = []
        for seed in cfg.seeds:
            split = draw_few_shot_split(ds.y_train, seed, cfg.pool_size, cfg.budgets, cfg.min_per_class)
            for budget in split.infeasible_budgets:
                log.warning("%s seed %d: budget %d cannot hold %d rows per class for %d classes; skipped.",
                            ds.name, seed, budget, cfg.min_per_class, ds.n_classes)
            pool_tdm = self.tdm.scores(ds, "train", split.pool) if self.tdm is not None else None
            for budget, idx in split.subsets.items():
                if (ds.name, seed, budget) in self._done:
                    continue
                tdm_train = pool_tdm.take(np.searchsorted(split.pool, idx)) if pool_tdm is not None else None
                started = time.perf_counter()
                batch = self.run_budget(ds, seed, budget, idx, tdm_train, tdm_test)
                log.info("%s seed %d budget %d: %d results in %.1f s.", ds.name, seed, budget,
                         len(batch), time.perf_counter() - started)
                self._save(batch)
                records.extend(batch)
        return records

    def run_budget(self, ds: TabularDataset, seed: int, budget: int, idx: np.ndarray,
                   tdm_train: TDMScores | None, tdm_test: TDMScores | None) -> list[dict]:
        cfg = self.config
        X_b, y_b = ds.X_train.iloc[idx], ds.y_train[idx]
        folds = make_folds(y_b, cfg.n_folds, seed)
        base = {"dataset": ds.name, "seed": seed, "budget": budget, "n_train": len(idx)}
        tdm_name = self.tdm.name if self.tdm is not None else None
        records = []
        fold_of_row = np.empty(len(idx), dtype=int)
        for f, (_, val_pos) in enumerate(folds):
            fold_of_row[val_pos] = f
        saved = {"budget_index": idx, "y_budget": y_b, "y_test": ds.y_test, "fold_of_row": fold_of_row}

        def add(tabular, method, proba, *, uses_tdm, param=None, val_log_loss=None,
                tdm_call_rate=0.0, latency_s=float("nan"), fit_s=float("nan"), tune_s=0.0):
            records.append({
                **base, "tabular": tabular, "tdm": tdm_name if uses_tdm else None, "method": method,
                "param": param, "val_log_loss": val_log_loss, **evaluate(ds.y_test, proba),
                "tdm_call_rate": tdm_call_rate, "mean_latency_ms": 1000 * latency_s, "fit_s": fit_s,
                "tune_s": tune_s,
            })

        tdm_latency = float(np.nanmean(tdm_test.latency_s)) if tdm_test is not None else float("nan")
        if tdm_test is not None:
            add(None, "standalone", tdm_test.probabilities, uses_tdm=True,
                tdm_call_rate=1.0, latency_s=tdm_latency)
            # TDM recalibrated on the budget rows. Out-of-fold version for tuning,
            # full-budget version for the test set.
            p_tdm_b = tdm_train.probabilities
            started = time.perf_counter()
            cal_oof = calibrated_out_of_fold(p_tdm_b, y_b, folds, cfg.calibrator, cfg.calibration_strength)
            cal_oof_s = time.perf_counter() - started
            started = time.perf_counter()
            calibrator = make_calibrator(cfg.calibrator, cfg.calibration_strength).fit(p_tdm_b, y_b)
            cal_fit_s = time.perf_counter() - started
            cal_test = calibrator.transform(tdm_test.probabilities)
            saved.update(tdm_budget=p_tdm_b, tdm_test=tdm_test.probabilities)
            add(None, "calibrated", cal_test, uses_tdm=True, tdm_call_rate=1.0, latency_s=tdm_latency,
                tune_s=cal_fit_s)
            # suffix -> probabilities for tuning and testing, calibration time with and without tuning
            tdm_variants = {"": (p_tdm_b, tdm_test.probabilities, 0.0, 0.0),
                            "_cal": (cal_oof, cal_test, cal_oof_s + cal_fit_s, cal_fit_s)}

        for name in cfg.standalone_models:
            clf, fit_s = self._fit(name, ds, seed, X_b, y_b)
            p_tab, tab_latency = self._predict(clf, ds.X_test)
            add(name, "standalone", p_tab, uses_tdm=False, latency_s=tab_latency, fit_s=fit_s)
            saved[f"test_{name}"] = p_tab
            if tdm_test is None or name not in cfg.ensemble_models:
                continue

            started = time.perf_counter()
            oof = self.out_of_fold(name, ds, seed, X_b, y_b, folds)
            oof_s = time.perf_counter() - started
            saved[f"oof_{name}"] = oof
            for suffix, (p_tdm_val, p_tdm_test, cal_tuned_s, cal_fixed_s) in tdm_variants.items():
                ensembles = {
                    "equal_avg": WeightedAveraging(weight=cfg.equal_weight),
                    "weighted_avg": WeightedAveraging(grid=cfg.weight_grid),
                    "cascade": ConfidenceCascade(grid=cfg.threshold_grid, mix=cfg.cascade_mix),
                }
                for method, ensemble in ensembles.items():
                    started = time.perf_counter()
                    ensemble.fit(y_b, oof, p_tdm_val)
                    search_s = time.perf_counter() - started
                    # The equal weight is fixed; its out-of-fold loss is only a diagnostic.
                    tune_s = cal_fixed_s if method == "equal_avg" else oof_s + search_s + cal_tuned_s
                    out = ensemble.predict(p_tab, p_tdm_test)
                    param = ensemble.threshold_ if method == "cascade" else ensemble.weight_
                    add(name, method + suffix, out.probabilities, uses_tdm=True, param=param,
                        val_log_loss=ensemble.val_log_loss_, tdm_call_rate=out.tdm_call_rate,
                        latency_s=tab_latency + out.tdm_call_rate * tdm_latency, fit_s=fit_s,
                        tune_s=tune_s)

            if not cfg.tdm_feature:
                continue
            started = time.perf_counter()
            featured = TDMFeatureClassifier(self._classifier(name, ds, seed))
            featured.fit(X_b, y_b, tdm_train.probabilities)
            feat_fit_s = time.perf_counter() - started
            started = time.perf_counter()
            p_feat = featured.predict_proba(ds.X_test, tdm_test.probabilities)
            feat_latency = (time.perf_counter() - started) / max(len(ds.X_test), 1)
            add(name, "tdm_feature", p_feat, uses_tdm=True, tdm_call_rate=1.0,
                latency_s=feat_latency + tdm_latency, fit_s=feat_fit_s)
            saved[f"test_{name}_tdm_feature"] = p_feat
        self._save_predictions(ds.name, seed, budget, saved)
        return records

    def _save_predictions(self, dataset: str, seed: int, budget: int, arrays: dict) -> None:
        """One .npz per (dataset, seed, budget): budget rows, folds, TDM and classifier probabilities.

        New ways of combining the models can then be evaluated without retraining.
        """
        if self.predictions_dir is None:
            return
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.predictions_dir / f"{dataset}_seed{seed}_budget{budget}.npz", **arrays)

    def out_of_fold(self, name: str, ds: TabularDataset, seed: int, X: pd.DataFrame, y: np.ndarray,
                    folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """One held-out prediction per budget row; preprocessing refitted in every fold."""
        oof = np.full((len(y), ds.n_classes), np.nan)
        for train_pos, val_pos in folds:
            clf, _ = self._fit(name, ds, seed, X.iloc[train_pos], y[train_pos])
            oof[val_pos] = clf.predict_proba(X.iloc[val_pos])
        assert not np.isnan(oof).any(), "every row must get exactly one out-of-fold prediction"
        return oof

    # ----------------------------------------------------------------- helpers
    def _classifier(self, name: str, ds: TabularDataset, seed: int) -> TabularClassifier:
        return TabularClassifier(name, ds.n_classes, ds.categorical_features, ds.numeric_features,
                                 seed=seed, params=self.model_params.get(name))

    def _fit(self, name, ds, seed, X, y) -> tuple[TabularClassifier, float]:
        started = time.perf_counter()
        clf = self._classifier(name, ds, seed).fit(X, y)
        return clf, time.perf_counter() - started

    @staticmethod
    def _predict(clf: TabularClassifier, X: pd.DataFrame) -> tuple[np.ndarray, float]:
        started = time.perf_counter()
        proba = clf.predict_proba(X)
        return proba, (time.perf_counter() - started) / max(len(X), 1)

    def _load_done(self) -> set[tuple[str, int, int]]:
        if self.results_path is None or not self.results_path.is_file():
            return set()
        done = pd.read_csv(self.results_path, usecols=["dataset", "seed", "budget"]).drop_duplicates()
        log.info("Resuming: %d (dataset, seed, budget) runs already in %s.", len(done), self.results_path)
        return {(d, int(s), int(b)) for d, s, b in done.itertuples(index=False)}

    def _check_columns(self) -> None:
        """Refuse to append to a results file written with other columns."""
        if self.results_path is None or not self.results_path.is_file():
            return
        if list(pd.read_csv(self.results_path, nrows=0).columns) != RESULT_COLUMNS:
            raise ValueError(f"{self.results_path} has different columns than this version of the "
                             "pipeline; write to a new results file.")

    def _save(self, batch: list[dict]) -> None:
        if self.results_path is None or not batch:
            return
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(batch, columns=RESULT_COLUMNS)
        frame.to_csv(self.results_path, mode="a", header=not self.results_path.is_file(), index=False)
