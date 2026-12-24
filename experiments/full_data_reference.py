"""Plausibility check: decision models without labels against classifiers trained on many labelled rows.

    python full_data_reference.py     # writes results/full_data_reference.csv

A zero-shot model that beats classifiers trained on up to 10,000 rows may have seen the data.
Categorical columns with more than 200 levels are left out. The reference is the best of three classifiers on the test set, which favours the reference.
Needs the predictions saved by run_other_tdm.py --no-feature.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from btl import TabularDataset
from btl.metrics import log_loss
from btl.models import TabularClassifier
from report_assets import DATASETS, NEW, PREDICTIONS, RESULTS

HERE = Path(__file__).resolve().parent
RUNS = {"jev113": None, "jev116": "jev116_nofeature", "gemini2": "gemini2_nofeature"}


def auc(y: np.ndarray, p: np.ndarray) -> float:
    return roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else roc_auc_score(y, p, multi_class="ovr")


rng, rows = np.random.default_rng(2026), []
for name in DATASETS:
    started = time.perf_counter()
    ds = TabularDataset.from_directory(HERE / "data" / "processed" / name)
    y, row = ds.y_test, {"dataset": name, "new": name in NEW, "n_train": min(len(ds.X_train), 10_000), "n_test": len(ds.y_test)}
    keep = np.sort(rng.permutation(len(ds.X_train))[:10_000])
    X_train, y_train = ds.X_train.iloc[keep], ds.y_train[keep]
    categorical = [c for c in ds.categorical_features if X_train[c].nunique() <= 200]  # one-hot columns are dense
    row["dropped"] = len(ds.categorical_features) - len(categorical)
    probs = {}
    for model in ("logreg", "rf", "lightgbm"):
        clf = TabularClassifier(model, ds.n_classes, categorical, ds.numeric_features, seed=11)
        probs[model] = clf.fit(X_train, y_train).predict_proba(ds.X_test)
        row[model] = log_loss(y, probs[model])
    best = min(probs, key=lambda m: row[m])
    row.update(best_full=row[best], auc_full=max(auc(y, p) for p in probs.values()))
    for run, folder in RUNS.items():
        folder = folder or ("jev_new" if name in NEW else "jev_idcal")
        p = np.load(PREDICTIONS / folder / f"{name}_seed11_budget64.npz")["tdm_test"]
        row[run], row[f"auc_{run}"] = log_loss(y, p), auc(y, p)
        i = np.arange(len(y))
        d = np.log(np.clip(probs[best][i, y], 1e-15, 1)) - np.log(np.clip(p[i, y], 1e-15, 1))
        boot = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        row[f"{run}_minus_full_low"], row[f"{run}_minus_full_high"] = np.percentile(boot, [2.5, 97.5])
    rows.append(row)
    print(name, f"{time.perf_counter() - started:.0f} s", flush=True)
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "full_data_reference.csv", index=False)
pd.set_option("display.width", 220)
print(table[["dataset", "dropped", "n_train", "n_test", "best_full", "jev113", "jev116", "gemini2", "gemini2_minus_full_low",
             "gemini2_minus_full_high", "auc_full", "auc_jev113", "auc_jev116", "auc_gemini2"]].round(3).to_string(index=False))
