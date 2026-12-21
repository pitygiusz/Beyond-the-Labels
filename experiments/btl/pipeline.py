"""Runs every method of Table 3 for each dataset, seed and budget.

For one (dataset, seed, budget):
  1. the budget rows are split into 4 stratified folds, the same for all methods;
  2. out-of-fold predictions of the classifier are used to choose the weight or threshold;
  3. the classifiers are refitted on all budget rows and evaluated on the test set.
The TDM is zero-shot, so the test set and the pool of each seed are scored only once.

fit_s is the time of the final fit. tune_s is the extra time for tuning (out-of-fold predictions,
search, calibrator); it is 0 for methods without tuning and does not include TDM requests.
"""
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .data import draw_few_shot_split, make_folds
from .ensembles import TDMFeatureClassifier, calibrated_out_of_fold, choose_value, combine, make_calibrator
from .metrics import evaluate
from .models import TabularClassifier

log = logging.getLogger(__name__)

RESULT_COLUMNS = [
    "dataset", "seed", "budget", "n_train", "tabular", "tdm", "method", "param",
    "val_log_loss", "log_loss", "brier", "balanced_accuracy", "tdm_call_rate",
    "mean_latency_ms", "fit_s", "tune_s",
]


def make_row(info, y_test, proba, tabular, tdm, method, param=None, val_log_loss=None, tdm_call_rate=0.0,
             latency_s=float("nan"), fit_s=float("nan"), tune_s=0.0):
    """One line of the results file."""
    row = dict(info)
    row["tabular"] = tabular
    row["tdm"] = tdm
    row["method"] = method
    row["param"] = param
    row["val_log_loss"] = val_log_loss
    row.update(evaluate(y_test, proba))
    row["tdm_call_rate"] = tdm_call_rate
    row["mean_latency_ms"] = 1000 * latency_s
    row["fit_s"] = fit_s
    row["tune_s"] = tune_s
    return row


class ExperimentRunner:
    def __init__(self, config=ExperimentConfig(), tdm=None, results_path=None, predictions_dir=None):
        self.config = config
        self.tdm = tdm
        self.results_path = Path(results_path) if results_path else None
        self.predictions_dir = Path(predictions_dir) if predictions_dir else None
        self.done = self.load_done()

    def run(self, datasets):
        records = []
        for dataset in datasets:
            records.extend(self.run_dataset(dataset))
        return pd.DataFrame(records, columns=RESULT_COLUMNS)

    def run_dataset(self, ds):
        cfg = self.config

        # Skip the dataset if all its results are already in the results file.
        all_done = True
        for seed in cfg.seeds:
            for budget in cfg.budgets:
                if (ds.name, seed, budget) not in self.done:
                    all_done = False
        if all_done:
            log.info("%s: all results present, skipping.", ds.name)
            return []
        self.check_columns()

        # The TDM does not see any labels, so the test rows are scored only once.
        p_tdm_test = None
        tdm_latency = float("nan")
        if self.tdm is not None:
            p_tdm_test, latency = self.tdm.scores(ds, "test", np.arange(len(ds.X_test)))
            tdm_latency = float(np.nanmean(latency))

        records = []
        for seed in cfg.seeds:
            pool, subsets, infeasible = draw_few_shot_split(ds.y_train, seed, cfg.pool_size, cfg.budgets,
                                                            cfg.min_per_class)
            for budget in infeasible:
                log.warning("%s seed %d: budget %d cannot hold %d rows per class for %d classes; skipped.",
                            ds.name, seed, budget, cfg.min_per_class, ds.n_classes)

            # Every budget is a subset of the pool, so the TDM scores the pool once.
            if self.tdm is not None:
                p_tdm_pool, _ = self.tdm.scores(ds, "train", pool)

            for budget, idx in subsets.items():
                if (ds.name, seed, budget) in self.done:
                    continue
                p_tdm_train = None
                if self.tdm is not None:
                    p_tdm_train = p_tdm_pool[np.searchsorted(pool, idx)]
                started = time.perf_counter()
                rows = self.run_budget(ds, seed, budget, idx, p_tdm_train, p_tdm_test, tdm_latency)
                log.info("%s seed %d budget %d: %d results in %.1f s.", ds.name, seed, budget,
                         len(rows), time.perf_counter() - started)
                self.save_rows(rows)
                records.extend(rows)
        return records

    def run_budget(self, ds, seed, budget, idx, p_tdm_train, p_tdm_test, tdm_latency):
        cfg = self.config
        X_train = ds.X_train.iloc[idx]
        y_train = ds.y_train[idx]
        folds = make_folds(y_train, cfg.n_folds, seed)
        info = {"dataset": ds.name, "seed": seed, "budget": budget, "n_train": len(idx)}
        tdm_name = self.tdm.name if self.tdm is not None else None
        rows = []

        # Everything needed to test new combinations later without retraining.
        fold_of_row = np.empty(len(idx), dtype=int)
        for fold, (_, val_pos) in enumerate(folds):
            fold_of_row[val_pos] = fold
        saved = {"budget_index": idx, "y_budget": y_train, "y_test": ds.y_test, "fold_of_row": fold_of_row}

        # --- The TDM alone, raw and recalibrated on the budget rows ---
        if p_tdm_test is not None:
            rows.append(make_row(info, ds.y_test, p_tdm_test, None, tdm_name, "standalone",
                                 tdm_call_rate=1.0, latency_s=tdm_latency))

            # Out-of-fold calibration is used for tuning, so no row is calibrated with its own label.
            started = time.perf_counter()
            cal_oof = calibrated_out_of_fold(p_tdm_train, y_train, folds, cfg.calibrator,
                                             cfg.calibration_strength)
            cal_oof_time = time.perf_counter() - started

            # The calibrator fitted on all budget rows is used for the test set.
            started = time.perf_counter()
            calibrator = make_calibrator(cfg.calibrator, cfg.calibration_strength)
            calibrator.fit(p_tdm_train, y_train)
            cal_fit_time = time.perf_counter() - started
            cal_test = calibrator.transform(p_tdm_test)

            saved["tdm_budget"] = p_tdm_train
            saved["tdm_test"] = p_tdm_test
            rows.append(make_row(info, ds.y_test, cal_test, None, tdm_name, "calibrated",
                                 tdm_call_rate=1.0, latency_s=tdm_latency, tune_s=cal_fit_time))

        # --- Every classifier alone, and the combinations with the TDM ---
        for name in cfg.standalone_models:
            started = time.perf_counter()
            clf = self.new_classifier(name, ds, seed).fit(X_train, y_train)
            fit_time = time.perf_counter() - started

            started = time.perf_counter()
            p_tab = clf.predict_proba(ds.X_test)
            tab_latency = (time.perf_counter() - started) / max(len(ds.X_test), 1)

            rows.append(make_row(info, ds.y_test, p_tab, name, None, "standalone",
                                 latency_s=tab_latency, fit_s=fit_time))
            saved[f"test_{name}"] = p_tab

            if p_tdm_test is None or name not in cfg.ensemble_models:
                continue

            # Out-of-fold predictions of the classifier, used to choose the weight or threshold.
            started = time.perf_counter()
            oof = self.out_of_fold(name, ds, seed, X_train, y_train, folds)
            oof_time = time.perf_counter() - started
            saved[f"oof_{name}"] = oof

            # Raw and calibrated TDM: (suffix of the method name, TDM for tuning, TDM for the test set,
            # calibration time when the method is tuned, calibration time when it is not).
            versions = [
                ("", p_tdm_train, p_tdm_test, 0.0, 0.0),
                ("_cal", cal_oof, cal_test, cal_oof_time + cal_fit_time, cal_fit_time),
            ]
            grids = {"equal_avg": [cfg.equal_weight], "weighted_avg": cfg.weight_grid,
                     "cascade": cfg.threshold_grid}

            for suffix, p_tdm_val, p_tdm_final, cal_time_tuned, cal_time_fixed in versions:
                for method, grid in grids.items():
                    started = time.perf_counter()
                    value, val_loss = choose_value(method, grid, y_train, oof, p_tdm_val, cfg.cascade_mix)
                    search_time = time.perf_counter() - started

                    if method == "equal_avg":
                        # The weight is fixed, so nothing is tuned; its out-of-fold loss is only reported.
                        tune_time = cal_time_fixed
                    else:
                        tune_time = oof_time + search_time + cal_time_tuned

                    p, tdm_used = combine(method, p_tab, p_tdm_final, value, cfg.cascade_mix)
                    call_rate = float(np.mean(tdm_used)) if len(tdm_used) > 0 else 0.0
                    latency = tab_latency + call_rate * tdm_latency
                    rows.append(make_row(info, ds.y_test, p, name, tdm_name, method + suffix, param=value,
                                         val_log_loss=val_loss, tdm_call_rate=call_rate, latency_s=latency,
                                         fit_s=fit_time, tune_s=tune_time))

            # The TDM probability as an extra feature of the classifier.
            started = time.perf_counter()
            featured = TDMFeatureClassifier(self.new_classifier(name, ds, seed))
            featured.fit(X_train, y_train, p_tdm_train)
            feat_fit_time = time.perf_counter() - started

            started = time.perf_counter()
            p_feat = featured.predict_proba(ds.X_test, p_tdm_test)
            feat_latency = (time.perf_counter() - started) / max(len(ds.X_test), 1)

            rows.append(make_row(info, ds.y_test, p_feat, name, tdm_name, "tdm_feature", tdm_call_rate=1.0,
                                 latency_s=feat_latency + tdm_latency, fit_s=feat_fit_time))
            saved[f"test_{name}_tdm_feature"] = p_feat

        self.save_predictions(ds.name, seed, budget, saved)
        return rows

    def out_of_fold(self, name, ds, seed, X, y, folds):
        """One held-out prediction per budget row; preprocessing is refitted in every fold."""
        oof = np.full((len(y), ds.n_classes), np.nan)
        for train_pos, val_pos in folds:
            clf = self.new_classifier(name, ds, seed).fit(X.iloc[train_pos], y[train_pos])
            oof[val_pos] = clf.predict_proba(X.iloc[val_pos])
        assert not np.isnan(oof).any(), "every row must get exactly one out-of-fold prediction"
        return oof

    def new_classifier(self, name, ds, seed):
        return TabularClassifier(name, ds.n_classes, ds.categorical_features, ds.numeric_features,
                                 seed=seed)

    # --- Results file ---

    def load_done(self):
        """(dataset, seed, budget) runs that are already in the results file, so a run can be resumed."""
        if self.results_path is None or not self.results_path.is_file():
            return set()
        done = pd.read_csv(self.results_path, usecols=["dataset", "seed", "budget"]).drop_duplicates()
        log.info("Resuming: %d (dataset, seed, budget) runs already in %s.", len(done), self.results_path)
        return {(d, int(s), int(b)) for d, s, b in done.itertuples(index=False)}

    def check_columns(self):
        """Do not append to a results file that has other columns."""
        if self.results_path is None or not self.results_path.is_file():
            return
        if list(pd.read_csv(self.results_path, nrows=0).columns) != RESULT_COLUMNS:
            raise ValueError(f"{self.results_path} has different columns than this version of the "
                             "pipeline; write to a new results file.")

    def save_rows(self, rows):
        if self.results_path is None or not rows:
            return
        self.results_path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(rows, columns=RESULT_COLUMNS)
        frame.to_csv(self.results_path, mode="a", header=not self.results_path.is_file(), index=False)

    def save_predictions(self, dataset, seed, budget, arrays):
        """Save the probabilities of one run as .npz."""
        if self.predictions_dir is None:
            return
        self.predictions_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.predictions_dir / f"{dataset}_seed{seed}_budget{budget}.npz", **arrays)
