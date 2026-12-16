"""Control: how much of the gain from equal averaging is only a better class rate?

At small budgets the minimum of four rows per class makes the labelled rows more balanced than
the data. Here Jev is replaced by a constant, the class frequencies of the full train split, and
averaged with TabPFN with weight 0.5. No API calls and no retraining: the script reuses the saved
predictions in results/predictions/jev_idcal/.

    python prior_control.py        # writes results/prior_control.csv
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from btl import TabularDataset
from btl.metrics import log_loss

HERE = Path(__file__).resolve().parent


def main() -> None:
    rows, priors = [], {}
    for path in sorted((HERE / "results" / "predictions" / "jev_idcal").glob("*.npz")):
        name, seed, budget = re.fullmatch(r"(\w+)_seed(\d+)_budget(\d+)", path.stem).groups()
        f = np.load(path)
        if name not in priors:
            y = TabularDataset.from_directory(HERE / "data" / "processed" / name).y_train
            priors[name] = np.bincount(y, minlength=f["tdm_test"].shape[1]) / len(y)
        constant = np.tile(priors[name], (len(f["y_test"]), 1))
        tab = f["test_tabpfn"]
        rows.append({"dataset": name, "seed": int(seed), "budget": int(budget),
                     "prior_alone": log_loss(f["y_test"], constant),
                     "tabpfn": log_loss(f["y_test"], tab),
                     "tabpfn_avg_prior": log_loss(f["y_test"], (tab + constant) / 2),
                     "tabpfn_avg_jev": log_loss(f["y_test"], (tab + f["tdm_test"]) / 2)})
    out = pd.DataFrame(rows).sort_values(["dataset", "seed", "budget"])
    out.to_csv(HERE / "results" / "prior_control.csv", index=False)
    mean = out.groupby(["budget", "dataset"]).mean(numeric_only=True).drop(columns="seed")
    print(mean.groupby("budget").mean().round(3).to_string())


if __name__ == "__main__":
    main()
