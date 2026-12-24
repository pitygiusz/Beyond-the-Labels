"""Results with 128 labelled rows, an extension that is not part of the project plan.

    python compare_b128.py

Same tests as for the planned budgets (Holm within model and family). Skips models with incomplete runs.
Writes results/tdm_comparison_b128.csv.
"""
import numpy as np
import pandas as pd

from analyze import load, per_dataset
from report_assets import CALIBRATED, DATASETS, PLANNED, RESULTS, test_rows

RUNS = {"Jev 1.13": "jev113", "Jev 1.16": "jev116", "Gemini Decision 2": "gemini2"}


def main() -> None:
    pd.set_option("display.width", 200)
    means, tests = {}, []
    for model, run in RUNS.items():
        results = load(RESULTS / f"{run}_b128.csv")
        seeds = results.groupby("dataset")["seed"].nunique()
        if set(seeds.index) != set(DATASETS) or (seeds != 3).any():
            print(f"{model}: incomplete, skipped.")
            continue
        table = per_dataset(results, "log_loss")
        means[model] = table.loc[128].mean()
        for family, methods in (("planned", PLANNED), ("calibrated", CALIBRATED)):
            tests.append(test_rows(table, methods, (128,)).assign(tdm=model, family=family))
    print("Mean log loss, 128 rows\n", pd.DataFrame(means).round(3).to_string())
    tests = pd.concat(tests, ignore_index=True)
    tests["significant"] = (tests.p_holm < 0.05) & (tests.change < 0)
    tests["cell"] = tests.change.map("{:+.1f}".format) + np.where(tests.significant, "*", "")
    print("\nMedian change [%], * significantly better after Holm\n",
          tests.set_index(["base", "family", "method", "tdm", "reference"]).cell.unstack(["tdm", "reference"]).to_string())
    print("\nSignificantly better\n", tests.groupby(["family", "tdm", "reference"]).significant.agg(["sum", "size"]).to_string())
    tests.drop(columns="cell").to_csv(RESULTS / "tdm_comparison_b128.csv", index=False)
    print("\n", tests[(tests.base == "tabpfn") & (tests.reference == "base")]
          [["tdm", "method", "wins", "n", "change", "p", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
