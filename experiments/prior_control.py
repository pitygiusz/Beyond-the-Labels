"""Control: would a constant do the same job as Jev in the averaging, cascade and calibrated variants?

Jev is replaced by a constant and everything else is repeated: calibration on the budget rows,
choice of the weight or threshold on out-of-fold predictions, prediction on the test set.

  prior    class frequencies of the full train split. A strict control: with few labels these
           frequencies would not be known.
  uniform  1/K for every class. A model that knows nothing about the rows or the data.

At small budgets the minimum of four rows per class makes the labelled rows more balanced than the
data, so a model that only knows better class rates could already help.

No API calls and no retraining; the script reuses results/predictions/. It first checks that the
same code with the real Jev gives the log loss stored in the result files.

    python prior_control.py
    python prior_control.py --run jev116        # another decision model, see run_other_tdm.py
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from btl import TabularDataset
from btl.config import ExperimentConfig
from btl.ensembles import ConfidenceCascade, WeightedAveraging, calibrated_out_of_fold, make_calibrator
from btl.metrics import log_loss
from report_assets import holm

RESULTS = Path(__file__).resolve().parent / "results"
DATA = RESULTS.parent / "data" / "processed"
RUNS = {"jev_idcal": "jev_combined.csv", "jev_new": "jev_new.csv"}
KEYS = ["dataset", "seed", "budget", "base", "method"]


def variants(f, source_budget: np.ndarray, source_test: np.ndarray, cfg: ExperimentConfig) -> dict:
    """Test log loss of every combination when the decision model gives these probabilities."""
    y_b, y, fold = f["y_budget"], f["y_test"], f["fold_of_row"]
    folds = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in np.unique(fold)]
    args = (cfg.calibrator, cfg.calibration_strength)
    cal_oof = calibrated_out_of_fold(source_budget, y_b, folds, *args)
    cal_test = make_calibrator(*args).fit(source_budget, y_b).transform(source_test)
    out = {}
    for base in ("lightgbm", "tabpfn"):
        for suffix, val, test in (("", source_budget, source_test), ("_cal", cal_oof, cal_test)):
            for method, ensemble in (("equal_avg", WeightedAveraging(weight=cfg.equal_weight)),
                                     ("weighted_avg", WeightedAveraging(grid=cfg.weight_grid)),
                                     ("cascade", ConfidenceCascade(cfg.threshold_grid, cfg.cascade_mix))):
                ensemble.fit(y_b, f[f"oof_{base}"], val)
                out[base, method + suffix] = log_loss(y, ensemble.predict(f[f"test_{base}"], test).probabilities)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="Results file and predictions folder of another model (default: Jev 1.13).")
    run_name = parser.parse_args().run
    runs = {run_name: f"{run_name}.csv"} if run_name else RUNS
    tail = f"_{run_name}" if run_name else ""
    cfg, rows, priors = ExperimentConfig(), [], {}
    for run in runs:
        for path in sorted((RESULTS / "predictions" / run).glob("*.npz")):
            name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
            f = dict(np.load(path))
            k = f["tdm_test"].shape[1]
            if name not in priors:
                y = TabularDataset.from_directory(DATA / name).y_train
                priors[name] = np.bincount(y, minlength=k) / len(y)
            n_b, n = len(f["y_budget"]), len(f["y_test"])
            sources = {"jev": (f["tdm_budget"], f["tdm_test"]),
                       "prior": (np.tile(priors[name], (n_b, 1)), np.tile(priors[name], (n, 1))),
                       "uniform": (np.full((n_b, k), 1 / k), np.full((n, k), 1 / k))}
            losses = {s: variants(f, *p, cfg) for s, p in sources.items()}
            for base, method in losses["jev"]:
                rows.append({"dataset": name, "seed": int(seed), "budget": int(budget), "base": base,
                             "method": method, "alone": log_loss(f["y_test"], f[f"test_{base}"]),
                             "constant": log_loss(f["y_test"], sources["prior"][1]),
                             **{s: losses[s][base, method] for s in sources}})
    table = pd.DataFrame(rows)

    stored = pd.concat([pd.read_csv(RESULTS / c) for c in runs.values()]).rename(columns={"tabular": "base"})
    check = table.merge(stored[KEYS + ["log_loss"]], on=KEYS, how="left", validate="one_to_one")
    gap = (check["jev"] - check["log_loss"]).abs()
    print(f"Check against the stored results: {len(check)} rows, {gap.isna().sum()} missing, "
          f"largest difference {gap.max():.1e}")
    if gap.isna().any() or gap.max() > 1e-4:
        print(check.assign(gap=gap).nlargest(10, "gap").to_string())
        raise SystemExit("The stored results are not reproduced.")
    table.to_csv(RESULTS / f"prior_control{tail}.csv", index=False)

    mean = table.groupby(["budget", "base", "method", "dataset"])[["alone", "jev", "prior", "uniform"]].mean()
    tests = []
    for (budget, base, method), g in mean.groupby(level=["budget", "base", "method"]):
        for a, b in (("jev", "prior"), ("jev", "uniform"), ("prior", "alone"), ("uniform", "alone")):
            d = g[a] - g[b]
            tests.append({"budget": budget, "base": base, "method": method, "test": f"{a} vs {b}",
                          "wins": int((d < -1e-12).sum()), "n": len(d),
                          "mean_first": g[a].mean(), "mean_second": g[b].mean(),
                          "change": 100 * (d / g[b]).median(), "p": wilcoxon(d).pvalue})
    # Calibration pulls the true frequencies towards the balanced budget rows, which weakens the
    # constant. The harder comparison: calibrated Jev against the constant left uncalibrated.
    for (budget, base), g in mean.groupby(level=["budget", "base"]):
        for method in ("equal_avg", "weighted_avg", "cascade"):
            jev = g.xs(method + "_cal", level="method")["jev"].droplevel(["budget", "base"])
            prior = g.xs(method, level="method")["prior"].droplevel(["budget", "base"])
            d = jev - prior
            tests.append({"budget": budget, "base": base, "method": method + "_cal",
                          "test": "jev vs uncalibrated prior", "wins": int((d < -1e-12).sum()), "n": len(d),
                          "mean_first": jev.mean(), "mean_second": prior.mean(),
                          "change": 100 * (d / prior).median(), "p": wilcoxon(d).pvalue})
    tests = pd.DataFrame(tests)
    family = [tests["budget"], tests["test"], tests["method"].str.endswith("_cal")]
    tests["p_holm"] = tests.groupby(family)["p"].transform(lambda p: holm(p.to_numpy()))
    tests.to_csv(RESULTS / f"prior_control_tests{tail}.csv", index=False)
    pd.set_option("display.width", 200, "display.max_rows", 300)
    for base in ("tabpfn", "lightgbm"):
        print(f"\n{base}: Holm within budget, comparison and family (6 tests)")
        print(tests[tests["base"] == base].drop(columns="base").sort_values(["test", "budget", "method"])
              .round(4).to_string(index=False))


if __name__ == "__main__":
    main()
