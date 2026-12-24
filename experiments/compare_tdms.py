"""Compare decision models in the final experiments: log loss, significance tests, model against model.

    python compare_tdms.py                      # full results
    python compare_tdms.py --suffix _nofeature  # files written with run_other_tdm.py --no-feature

Writes results/tdm_comparison.csv (tests against the parts, Holm within model, family and budget)
and results/tdm_pairs.csv (newer models against Jev 1.13, Holm within model and budget).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from analyze import load, per_dataset
from report_assets import BUDGETS, CALIBRATED, DATASETS, MULTICLASS, PLANNED, RESULTS, holm, load_all, test_rows

NEWER = {"Jev 1.16": "jev116", "Gemini Decision 2": "gemini2"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suffix", default="")
    suffix = parser.parse_args().suffix
    pd.set_option("display.width", 200, "display.max_rows", 400)
    planned = tuple(m for m in PLANNED if not suffix or m != "tdm_feature")

    tables = {"Jev 1.13": per_dataset(load_all(), "log_loss")}
    expected = {(b, d) for b in BUDGETS for d in DATASETS if b > 8 or d not in MULTICLASS}
    for model, run in NEWER.items():
        results = load(RESULTS / f"{run}{suffix}.csv")
        seeds = results.groupby(["budget", "dataset"])["seed"].nunique()
        if set(seeds.index) != expected or (seeds != 3).any():
            raise SystemExit(f"{model}: incomplete results.")
        tables[model] = per_dataset(results, "log_loss")

    shown = ["tabpfn", "TDM", "TDM_calibrated"] + [f"tabpfn+{m}" for m in planned + CALIBRATED]
    mean = pd.concat({m: t[shown].groupby(level="budget").mean().T for m, t in tables.items()}, axis=1)
    print("Mean log loss over datasets\n", mean.round(3).to_string())

    tests = pd.concat([test_rows(t, methods).assign(tdm=m, family=family) for m, t in tables.items()
                       for family, methods in (("planned", planned), ("calibrated", CALIBRATED))])
    tests["significant"] = (tests.p_holm < 0.05) & (tests.change < 0)
    key = ["base", "family", "method", "tdm", "budget"]
    for reference in ("base", "TDM"):
        t = tests[tests.reference == reference].assign(
            cell=lambda x: x.change.map("{:+.1f}".format) + np.where(x.significant, "*", ""))
        print(f"\nMedian change [%] against {'the classifier' if reference == 'base' else 'the TDM'}, "
              "* significantly better after Holm")
        print(t.set_index(key).cell.unstack().to_string())
    tests.to_csv(RESULTS / f"tdm_comparison{suffix}.csv", index=False)

    pairs = []
    for model in NEWER:
        for b in BUDGETS:
            family = []
            for m in shown[1:]:
                old, new = tables["Jev 1.13"].loc[b][m], tables[model].loc[b][m]
                d = new - old
                family.append({"tdm": model, "budget": b, "method": m, "wins": int((d < 0).sum()), "n": len(d),
                               "change": 100 * float(np.median(d / old)), "p": float(wilcoxon(d).pvalue)})
            for row, p in zip(family, holm([r["p"] for r in family])):
                pairs.append({**row, "p_holm": p})
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(RESULTS / f"tdm_pairs{suffix}.csv", index=False)
    print("\nNewer models against Jev 1.13\n", pairs.round(4).to_string(index=False))
    alone = pd.DataFrame({m: t.loc[64]["TDM"] for m, t in tables.items()})
    print("\nDecision model alone, log loss per dataset\n", alone.loc[list(DATASETS)].round(3).to_string())


if __name__ == "__main__":
    main()
