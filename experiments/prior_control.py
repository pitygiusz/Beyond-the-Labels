"""Control: would a constant do the same job as Jev in the averaging, cascade and calibrated variants?

Jev is replaced by a constant and everything else is repeated: calibration on the budget rows,
choice of the weight or threshold on out-of-fold predictions, prediction on the test set.

  prior    class frequencies of the full train split. A strict control: with few labels these
           frequencies would not be known.

At small budgets the minimum of four rows per class makes the labelled rows more balanced than the
data, so a model that only knows better class rates could already help.

No API calls and no retraining; the script reuses results/predictions/. It first checks that the
same code with the real Jev gives the log loss stored in the result files.

    python prior_control.py
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from btl import TabularDataset
from btl.config import ExperimentConfig
from btl.ensembles import calibrated_out_of_fold, choose_value, combine, make_calibrator
from btl.metrics import log_loss
from report_assets import holm

RESULTS = Path(__file__).resolve().parent / "results"
DATA = RESULTS.parent / "data" / "processed"
RUNS = {"jev_idcal": "jev_combined.csv", "jev_new": "jev_new.csv"}
KEYS = ["dataset", "seed", "budget", "base", "method"]


def variants(f, source_budget, source_test, cfg):
    """Test log loss of every combination when the decision model gives these probabilities.

    f holds the saved predictions of one run. Returns a dict (base, method) -> log loss.
    """
    y_budget = f["y_budget"]
    y_test = f["y_test"]

    # Rebuild the folds from the saved fold number of every budget row.
    folds = []
    for k in np.unique(f["fold_of_row"]):
        train_pos = np.flatnonzero(f["fold_of_row"] != k)
        val_pos = np.flatnonzero(f["fold_of_row"] == k)
        folds.append((train_pos, val_pos))

    # Calibrated version of the source, the same way as in the pipeline.
    cal_oof = calibrated_out_of_fold(source_budget, y_budget, folds, cfg.calibrator, cfg.calibration_strength)
    calibrator = make_calibrator(cfg.calibrator, cfg.calibration_strength)
    calibrator.fit(source_budget, y_budget)
    cal_test = calibrator.transform(source_test)

    versions = [("", source_budget, source_test), ("_cal", cal_oof, cal_test)]
    grids = {"equal_avg": [cfg.equal_weight], "weighted_avg": cfg.weight_grid, "cascade": cfg.threshold_grid}
    out = {}
    for base in ("lightgbm", "tabpfn"):
        for suffix, p_val, p_test in versions:
            for method, grid in grids.items():
                value, _ = choose_value(method, grid, y_budget, f[f"oof_{base}"], p_val, cfg.cascade_mix)
                p, _ = combine(method, f[f"test_{base}"], p_test, value, cfg.cascade_mix)
                out[base, method + suffix] = log_loss(y_test, p)
    return out


def compare(budget, base, method, test, first, second):
    """Wilcoxon test of first against second (mean log loss per dataset); negative change = first is better."""
    d = first - second
    return {"budget": budget, "base": base, "method": method, "test": test,
            "wins": int((d < -1e-12).sum()), "n": len(d),
            "mean_first": first.mean(), "mean_second": second.mean(),
            "change": 100 * (d / second).median(), "p": wilcoxon(d).pvalue}


def main():
    cfg = ExperimentConfig()
    rows = []
    priors = {}  # dataset -> class frequencies of the full train split
    for run in RUNS:
        for path in sorted((RESULTS / "predictions" / run).glob("*.npz")):
            name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
            f = dict(np.load(path))
            k = f["tdm_test"].shape[1]
            n_budget = len(f["y_budget"])
            n_test = len(f["y_test"])
            if name not in priors:
                y = TabularDataset.from_directory(DATA / name).y_train
                priors[name] = np.bincount(y, minlength=k) / len(y)

            # Each source gives probabilities for the budget rows and for the test rows.
            sources = {
                "jev": (f["tdm_budget"], f["tdm_test"]),
                "prior": (np.tile(priors[name], (n_budget, 1)), np.tile(priors[name], (n_test, 1))),
            }
            losses = {}
            for source, (p_budget, p_test) in sources.items():
                losses[source] = variants(f, p_budget, p_test, cfg)

            for base, method in losses["jev"]:
                row = {"dataset": name, "seed": int(seed), "budget": int(budget), "base": base, "method": method}
                row["alone"] = log_loss(f["y_test"], f[f"test_{base}"])
                row["constant"] = log_loss(f["y_test"], sources["prior"][1])
                for source in sources:
                    row[source] = losses[source][base, method]
                rows.append(row)
    table = pd.DataFrame(rows)

    # Check: the same code with the real Jev must give the stored log loss.
    stored = pd.concat([pd.read_csv(RESULTS / c) for c in RUNS.values()]).rename(columns={"tabular": "base"})
    check = table.merge(stored[KEYS + ["log_loss"]], on=KEYS, how="left", validate="one_to_one")
    gap = (check["jev"] - check["log_loss"]).abs()
    print(f"Check against the stored results: {len(check)} rows, {gap.isna().sum()} missing, "
          f"largest difference {gap.max():.1e}")
    if gap.isna().any() or gap.max() > 1e-4:
        print(check.assign(gap=gap).nlargest(10, "gap").to_string())
        raise SystemExit("The stored results are not reproduced.")
    table.to_csv(RESULTS / "prior_control.csv", index=False)

    # Mean over seeds for every dataset, then Wilcoxon tests across datasets.
    mean = table.groupby(["budget", "base", "method", "dataset"])[["alone", "jev", "prior"]].mean()
    tests = []
    pairs = [("jev", "prior"), ("prior", "alone")]
    for (budget, base, method), g in mean.groupby(level=["budget", "base", "method"]):
        for first, second in pairs:
            tests.append(compare(budget, base, method, f"{first} vs {second}", g[first], g[second]))

    # Calibration pulls the true frequencies towards the balanced budget rows, which weakens the
    # constant. The harder comparison: calibrated Jev against the constant left uncalibrated.
    for (budget, base), g in mean.groupby(level=["budget", "base"]):
        for method in ("equal_avg", "weighted_avg", "cascade"):
            jev = g.xs(method + "_cal", level="method")["jev"].droplevel(["budget", "base"])
            prior = g.xs(method, level="method")["prior"].droplevel(["budget", "base"])
            tests.append(compare(budget, base, method + "_cal", "jev vs uncalibrated prior", jev, prior))
    tests = pd.DataFrame(tests)

    # Holm correction within each budget, comparison and family (planned or calibrated methods).
    calibrated = tests["method"].str.endswith("_cal")
    tests["p_holm"] = tests.groupby([tests["budget"], tests["test"], calibrated])["p"].transform(holm)
    tests.to_csv(RESULTS / "prior_control_tests.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 300)
    for base in ("tabpfn", "lightgbm"):
        print(f"\n{base}: Holm within budget, comparison and family (6 tests)")
        print(tests[tests["base"] == base].drop(columns="base").sort_values(["test", "budget", "method"])
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
