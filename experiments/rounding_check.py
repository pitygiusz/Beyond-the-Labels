"""Sensitivity check: Jev rounds its probabilities to two decimals, so some of them are exactly 0.

A zero for the true class costs 34.5 in log loss. Here all Jev probabilities below 0.005 (half of the
rounding step) are raised to 0.005, and every averaging and cascade variant is tuned and tested again
from the saved predictions. "Jev as feature" is taken from the stored results.

    python rounding_check.py
"""
import re

import numpy as np
import pandas as pd

from btl.config import ExperimentConfig
from btl.metrics import log_loss
from prior_control import RESULTS, RUNS, variants
from report_assets import CALIBRATED, PLANNED, load_all, per_dataset, test_rows


def floor(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 0.005, None)
    return p / p.sum(axis=1, keepdims=True)


def main() -> None:
    rows, zeros = [], {}
    for run in RUNS:
        for path in sorted((RESULTS / "predictions" / run).glob("*.npz")):
            name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
            f = dict(np.load(path))
            zeros[name] = np.mean((f["tdm_test"] == 0).any(axis=1))
            budget_p, test_p = floor(f["tdm_budget"]), floor(f["tdm_test"])
            losses = {f"{b}+{m}": v for (b, m), v in variants(f, budget_p, test_p, ExperimentConfig()).items()}
            losses["TDM"] = log_loss(f["y_test"], test_p)
            rows += [{"budget": int(budget), "dataset": name, "model": m, "loss": v} for m, v in losses.items()]
    floored = pd.DataFrame(rows).pivot_table(index=["budget", "dataset"], columns="model", values="loss")
    stored = per_dataset(load_all(), "log_loss")
    changed = stored.copy()
    changed[floored.columns] = floored
    print("Share of test rows with a zero:", {k: round(v, 2) for k, v in zeros.items() if v > 0})
    print("Mean log loss of Jev alone, stored and floored:")
    print(pd.concat([t["TDM"].groupby("budget").mean() for t in (stored, changed)], axis=1).round(3).to_string())
    for family, methods in (("planned", PLANNED), ("calibrated", CALIBRATED)):
        a, b = test_rows(stored, methods), test_rows(changed, methods)
        both = a.assign(change_floored=b.change, p_holm_floored=b.p_holm)
        flips = both[(a.p_holm < 0.05) != (b.p_holm < 0.05)]
        print(f"\n{family}: {len(flips)} of {len(a)} significance decisions change")
        if len(flips):
            print(flips.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
