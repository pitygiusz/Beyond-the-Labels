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


def floor(p):
    """Raise every probability to at least 0.005, then scale the rows to sum to 1 again."""
    p = np.clip(p, 0.005, None)
    return p / p.sum(axis=1, keepdims=True)


def main():
    cfg = ExperimentConfig()
    rows = []
    zeros = {}  # dataset -> share of test rows where Jev gives some class exactly 0
    for run in RUNS:
        for path in sorted((RESULTS / "predictions" / run).glob("*.npz")):
            name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
            f = dict(np.load(path))
            zeros[name] = np.mean((f["tdm_test"] == 0).any(axis=1))

            budget_p = floor(f["tdm_budget"])
            test_p = floor(f["tdm_test"])
            losses = {}
            for (base, method), loss in variants(f, budget_p, test_p, cfg).items():
                losses[f"{base}+{method}"] = loss
            losses["TDM"] = log_loss(f["y_test"], test_p)
            for model, loss in losses.items():
                rows.append({"budget": int(budget), "dataset": name, "model": model, "loss": loss})

    # The stored results, with the averaging and cascade methods replaced by the floored ones.
    floored = pd.DataFrame(rows).pivot_table(index=["budget", "dataset"], columns="model", values="loss")
    stored = per_dataset(load_all(), "log_loss")
    changed = stored.copy()
    changed[floored.columns] = floored

    with_zeros = {}
    for name, share in zeros.items():
        if share > 0:
            with_zeros[name] = round(share, 2)
    print("Share of test rows with a zero:", with_zeros)
    print("Mean log loss of Jev alone, stored and floored:")
    jev_stored = stored["TDM"].groupby("budget").mean()
    jev_floored = changed["TDM"].groupby("budget").mean()
    print(pd.concat([jev_stored, jev_floored], axis=1).round(3).to_string())

    for family, methods in (("planned", PLANNED), ("calibrated", CALIBRATED)):
        stored_tests = test_rows(stored, methods)
        floored_tests = test_rows(changed, methods)
        both = stored_tests.assign(change_floored=floored_tests.change, p_holm_floored=floored_tests.p_holm)
        flips = both[(stored_tests.p_holm < 0.05) != (floored_tests.p_holm < 0.05)]
        print(f"\n{family}: {len(flips)} of {len(stored_tests)} significance decisions change")
        if len(flips):
            print(flips.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
