"""Aggregate experiment results (project plan, Section 8).

    python analyze.py results/jev_all.csv [--metric log_loss]

Prints, per label budget: mean metric over seeds for every dataset and method,
average rank across datasets (1 = best), how often each combination beats its
standalone base classifier, and the Friedman test across methods.
"""
import argparse

import pandas as pd
from scipy.stats import friedmanchisquare

LOWER_IS_BETTER = {"log_loss": True, "brier": True, "balanced_accuracy": False}


def method_label(row):
    """Short name of a method, e.g. "TDM", "TDM_calibrated", "tabpfn" or "tabpfn+equal_avg"."""
    if pd.isna(row["tabular"]):
        if row["method"] == "standalone":
            return "TDM"
        return f"TDM_{row['method']}"
    if row["method"] == "standalone":
        return row["tabular"]
    return f"{row['tabular']}+{row['method']}"


def load(path):
    results = pd.read_csv(path)
    results["model"] = results.apply(method_label, axis=1)
    return results


def per_dataset(results, metric):
    """Mean over seeds: rows (budget, dataset), columns model."""
    return results.pivot_table(index=["budget", "dataset"], columns="model", values=metric, aggfunc="mean")


def average_ranks(table, metric):
    ranks = table.rank(axis=1, ascending=LOWER_IS_BETTER[metric])
    return ranks.groupby(level="budget").mean().T


def wins_over_base(table, metric):
    rows = []
    if LOWER_IS_BETTER[metric]:
        sign = 1
    else:
        sign = -1
    for model in table.columns:
        if "+" not in model:
            continue
        base = model.split("+")[0]
        diff = sign * (table[base] - table[model])  # > 0: the combination is better
        for budget, d in diff.groupby(level="budget"):
            d = d.dropna()
            rows.append({"model": model, "budget": budget, "wins": int((d > 0).sum()), "datasets": len(d)})
    frame = pd.DataFrame(rows)
    frame["wins"] = frame["wins"].astype(str) + "/" + frame["datasets"].astype(str)
    return frame.pivot(index="model", columns="budget", values="wins")


def friedman(table):
    rows = []
    for budget, block in table.groupby(level="budget"):
        block = block.dropna(axis=1)
        if block.shape[0] < 3:
            continue
        columns = [block[c] for c in block.columns]
        stat, p = friedmanchisquare(*columns)
        rows.append({"budget": budget, "datasets": block.shape[0], "methods": block.shape[1],
                     "chi2": round(stat, 2), "p": p})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--metric", default="log_loss", choices=sorted(LOWER_IS_BETTER))
    args = parser.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)

    results = load(args.path)
    table = per_dataset(results, args.metric)
    print(f"\n=== {args.metric}: mean over seeds ===")
    print(table.round(3).to_string())
    print(f"\n=== average rank across datasets (1 = best, {args.metric}) ===")
    ranks = average_ranks(table, args.metric)
    smallest_budget = table.index.levels[0].min()
    print(ranks.round(2).sort_values(smallest_budget).to_string())
    print("\n=== combination better than its standalone base (datasets) ===")
    print(wins_over_base(table, args.metric).to_string())
    print("\n=== Friedman test across methods ===")
    print(friedman(table).to_string(index=False))
    cascade_rows = results[results.method == "cascade"]
    cascade = cascade_rows.pivot_table(index="tabular", columns="budget", values="tdm_call_rate", aggfunc="mean")
    print("\n=== cascade: share of rows sent to the TDM ===")
    print(cascade.round(2).to_string())


if __name__ == "__main__":
    main()
