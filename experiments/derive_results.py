"""Derived result files; no API calls and no model training.

    python derive_results.py       # rebuilds results/jev_combined.csv and results/calibration_quick_check.csv

jev_combined.csv: every method in one table. The identity-prior run (jev_idcal.csv) supplies the
shared methods; logistic regression, Random Forest and the logistic calibrator ("_lrcal") come
from jev_all_cal.csv.
calibration_quick_check.csv: log loss of Jev alone under each calibrator (needs saved predictions).
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analyze import method_label
from btl.ensembles import make_calibrator
from btl.metrics import log_loss

RESULTS = Path(__file__).resolve().parent / "results"


def combine():
    identity = pd.read_csv(RESULTS / "jev_idcal.csv")
    logistic = pd.read_csv(RESULTS / "jev_all_cal.csv")

    # Logistic regression and Random Forest come from the logistic run.
    extra = logistic[logistic.tabular.isin(["logreg", "rf"])]

    # The calibrated methods of the logistic run are renamed: calibrated -> calibrated_lr, x_cal -> x_lrcal.
    is_calibrated = (logistic.method == "calibrated") | logistic.method.str.endswith("_cal")
    old = logistic[is_calibrated].copy()
    old["method"] = old["method"].replace("calibrated", "calibrated_lr")
    old["method"] = old["method"].str.replace(r"_cal$", "_lrcal", regex=True)

    out = pd.concat([identity, extra, old], ignore_index=True)
    out["model"] = out.apply(method_label, axis=1)
    return out


def calibrators():
    rows = []
    for path in sorted((RESULTS / "predictions" / "jev_idcal").glob("*.npz")):
        name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
        f = np.load(path)
        row = {"dataset": name, "seed": int(seed), "budget": int(budget)}
        row["raw"] = log_loss(f["y_test"], f["tdm_test"])
        calibrators = [("logreg_C1", "logistic", 1.0), ("identity_0.3", "identity", 0.3),
                       ("identity_1.0", "identity", 1.0), ("identity_3.0", "identity", 3.0)]
        for column, kind, strength in calibrators:
            calibrator = make_calibrator(kind, strength)
            calibrator.fit(f["tdm_budget"], f["y_budget"])
            row[column] = log_loss(f["y_test"], calibrator.transform(f["tdm_test"]))
            if column == "identity_1.0":
                row["t"] = calibrator.temperature_
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dataset", "seed", "budget"], ignore_index=True)


if __name__ == "__main__":
    combine().to_csv(RESULTS / "jev_combined.csv", index=False)
    calibrators().to_csv(RESULTS / "calibration_quick_check.csv", index=False)
