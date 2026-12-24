"""Repeat the final experiments with another decision model, reusing the stored classifiers.

The classifiers do not depend on the decision model, so their test and out-of-fold predictions are
taken from results/predictions/jev_idcal and jev_new. Only the variant with the decision model as a
feature is trained again. Splits, folds, tuning and calibration are the same as in the main runs.

    python run_other_tdm.py --tdm-model typesafe/jev-1.16 --out results/jev116.csv --fetch-only
    python run_other_tdm.py --tdm-model typesafe/jev-1.16 --out results/jev116.csv

--fetch-only sends the API requests and stops; the answers are cached. An interrupted run resumes.
For the extra budget of 128 rows, first run the classifiers with Jev 1.13 (cached answers):

    python run_experiments.py --data-dir data/processed --datasets ... --tdm jev --budgets 128 --offline \\
        --out results/jev113_b128.csv
    python run_other_tdm.py --tdm-model typesafe/jev-1.16 --budgets 128 --out results/jev116_b128.csv

`tune_s` is empty for tuned methods, because the out-of-fold predictions are not computed again.
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from btl import DecisionTDM, ExperimentConfig, ExperimentRunner, JevClient, TabularDataset, export_tabpfn_token, load_api_key
from btl.data import draw_few_shot_split
from report_assets import DATASETS

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
KEYS = ["dataset", "seed", "budget"]


class StoredClassifier:
    def __init__(self, proba: np.ndarray, latency_s: float) -> None:
        self.proba, self.latency_s = proba, latency_s


class StoredClassifierRunner(ExperimentRunner):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        frames = [pd.read_csv(RESULTS / f) for f in ("jev_combined.csv", "jev_new.csv", "jev113_b128.csv") if (RESULTS / f).is_file()]
        stored = pd.concat(frames, ignore_index=True)
        self.standalone = stored[stored.tabular.notna() & stored.method.eq("standalone")]
        self.arrays: dict = {}
        self.rows = pd.DataFrame()

    def run_budget(self, ds, seed, budget, idx, tdm_train, tdm_test):
        file = f"{ds.name}_seed{seed}_budget{budget}.npz"
        path = next(p for p in (RESULTS / "predictions" / r / file for r in ("jev_idcal", "jev_new", "jev113_b128")) if p.is_file())
        self.arrays = dict(np.load(path))
        if not (np.array_equal(self.arrays["budget_index"], idx) and np.array_equal(self.arrays["y_test"], ds.y_test)
                and np.array_equal(self.arrays["y_budget"], ds.y_train[idx])):
            raise SystemExit(f"{path.name}: stored rows differ from the current split.")
        s = self.standalone
        self.rows = s[(s.dataset == ds.name) & (s.seed == seed) & (s.budget == budget)].set_index("tabular")
        if sorted(self.rows.index) != ["lightgbm", "logreg", "rf", "tabpfn"]:
            raise SystemExit(f"{path.name}: stored classifier results are incomplete.")
        records = super().run_budget(ds, seed, budget, idx, tdm_train, tdm_test)
        for r in records:
            if r["method"].startswith(("weighted_avg", "cascade")):
                r["tune_s"] = float("nan")
        extra = self.rows.loc[["logreg", "rf"]].reset_index()
        return records + extra.reindex(columns=records[0].keys()).to_dict(orient="records")

    def _fit(self, name, ds, seed, X, y):
        row = self.rows.loc[name]
        return StoredClassifier(self.arrays[f"test_{name}"], row.mean_latency_ms / 1000), row.fit_s

    @staticmethod
    def _predict(clf, X):
        return clf.proba, clf.latency_s

    def out_of_fold(self, name, ds, seed, X, y, folds):
        fold_of_row = np.empty(len(y), dtype=int)
        for f, (_, val_pos) in enumerate(folds):
            fold_of_row[val_pos] = f
        if not np.array_equal(fold_of_row, self.arrays["fold_of_row"]):
            raise SystemExit(f"{ds.name}: stored folds differ from the current ones.")
        return self.arrays[f"oof_{name}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tdm-model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--budgets", nargs="+", type=int, default=list(ExperimentConfig().budgets))
    parser.add_argument("--fetch-only", action="store_true")
    parser.add_argument("--no-feature", action="store_true", help="Skip the only variant that needs training.")
    parser.add_argument("--offline", action="store_true", help="Use cached answers only.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    export_tabpfn_token(HERE / ".env")
    client = JevClient(load_api_key(HERE / ".env", JevClient.key_env), model=args.tdm_model,
                       cache_dir=HERE / "tdm_cache", offline=args.offline)
    tdm = DecisionTDM(client)
    cfg = replace(ExperimentConfig(), budgets=tuple(args.budgets), standalone_models=("lightgbm", "tabpfn"),
                  tdm_feature=not args.no_feature)
    datasets = (TabularDataset.from_directory(HERE / "data" / "processed" / d) for d in args.datasets)
    if args.fetch_only:
        for ds in datasets:
            tdm.scores(ds, "test", np.arange(len(ds.X_test)))
            for seed in cfg.seeds:
                split = draw_few_shot_split(ds.y_train, seed, cfg.pool_size, cfg.budgets, cfg.min_per_class)
                tdm.scores(ds, "train", split.pool)
            logging.info("%s fetched; so far %d calls, $%.4f.", ds.name, client.api_calls, client.total_cost)
    else:
        runner = StoredClassifierRunner(cfg, tdm=tdm, results_path=args.out,
                                        predictions_dir=RESULTS / "predictions" / args.out.stem)
        for ds in datasets:
            runner.run_dataset(ds)
    logging.info("TDM API calls: %d, reported cost: %.6f credits.", client.api_calls, client.total_cost)


if __name__ == "__main__":
    main()
