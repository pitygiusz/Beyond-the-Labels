"""Derived result files; no API calls and no model training.

    python derive_results.py       # rebuilds results/jev_combined.csv and results/calibration_quick_check.csv

jev_combined.csv: every method in one table. The identity-prior run (jev_idcal.csv) supplies the
shared methods; logistic regression, Random Forest and the logistic calibrator ("_lrcal") come
from jev_all_cal.csv.
calibration_quick_check.csv: log loss of Jev alone under each calibrator (needs saved predictions).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import method_label
from btl.ensembles import make_calibrator
from btl.metrics import log_loss

RESULTS = Path(__file__).resolve().parent / "results"


def combine() -> pd.DataFrame:
    identity = pd.read_csv(RESULTS / "jev_idcal.csv")
    logistic = pd.read_csv(RESULTS / "jev_all_cal.csv")
    extra = logistic[logistic.tabular.isin(["logreg", "rf"])]
    old = logistic[logistic.method.eq("calibrated") | logistic.method.str.endswith("_cal")].copy()
    old["method"] = old["method"].replace("calibrated", "calibrated_lr").str.replace(r"_cal$", "_lrcal", regex=True)
    out = pd.concat([identity, extra, old], ignore_index=True)
    out["model"] = out.apply(method_label, axis=1)
    return out


def calibrators() -> pd.DataFrame:
    rows = []
    for path in sorted((RESULTS / "predictions" / "jev_idcal").glob("*.npz")):
        name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
        f = np.load(path)
        row = {"dataset": name, "seed": int(seed), "budget": int(budget), "raw": log_loss(f["y_test"], f["tdm_test"])}
        for column, kind, strength in (("logreg_C1", "logistic", 1.0), ("identity_0.3", "identity", 0.3),
                                       ("identity_1.0", "identity", 1.0), ("identity_3.0", "identity", 3.0)):
            c = make_calibrator(kind, strength).fit(f["tdm_budget"], f["y_budget"])
            row[column] = log_loss(f["y_test"], c.transform(f["tdm_test"]))
            if column == "identity_1.0":
                row["t"] = c.temperature_
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "seed", "budget"], ignore_index=True)


if __name__ == "__main__":
    combine().to_csv(RESULTS / "jev_combined.csv", index=False)
    calibrators().to_csv(RESULTS / "calibration_quick_check.csv", index=False)
