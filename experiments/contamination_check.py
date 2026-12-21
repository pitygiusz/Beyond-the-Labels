"""Perturbation test for row-level memorisation of benchmark data by the TDM.

    python contamination_check.py --datasets adult bank titanic

Every test row is scored three times: as in the benchmark (cached from the main
run), with small changes to continuous values (semantics kept, exact row gone),
and with the feature order shuffled (format-sensitivity control). A model that
memorised rows should get systematically worse on the jittered copies; format
sensitivity alone changes answers without a systematic loss in quality.

With --recall the TDM also has to pick the true value of a hidden feature among four
values that occur in the dataset. A model that memorised the rows should be almost
always right; a random forest trained on the training rows shows how far the
relations between the features alone lead (chance is 25 %).

    python contamination_check.py --datasets heart --recall --out results/contamination_heart_jev.csv
"""
import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import roc_auc_score

from btl import TDM_SETTINGS, DecisionClient, DecisionTDM, TabularDataset, format_value, load_api_key, serialize_row
from btl.metrics import evaluate

HERE = Path(__file__).resolve().parent
SEED = 2026

# Continuous columns that get jittered; counts and categories stay as they are.
JITTER = {
    "adult": {"age": "age", "fnlwgt": "relative", "capital_gain": "relative", "capital_loss": "relative",
              "hours_per_week": "unit"},
    "bank": {"age": "age", "balance": "relative", "duration": "relative", "day": "day", "pdays": "relative"},
    "titanic": {"Age": "age", "Fare": "relative"},
    "heart": {"Age": "age", "RestingBP": "relative", "Cholesterol": "relative", "MaxHR": "relative"},
}

# Columns with many distinct values that are hidden in the recall test.
RECALL = {"heart": ["Cholesterol", "MaxHR"]}


def jitter_frame(X, spec, rng):
    """Small random changes to the continuous columns in spec; the meaning of the row stays the same."""
    X = X.copy()
    n = len(X)
    for column, kind in spec.items():
        values = X[column].astype(float)
        step = rng.choice([-1.0, 1.0], size=n)
        if kind == "age":
            new = (values + step).where(values >= 2, values)  # infants keep their age
        elif kind == "unit":
            new = values + step
        elif kind == "day":
            new = np.clip(values + step, 1, 31)
        else:  # relative: 2-5 % up or down, rounded like the source; zeros and -1 codes kept
            factor = 1 + step * rng.uniform(0.02, 0.05, size=n)
            decimals = 2 if (values.dropna() % 1 != 0).any() else 0
            new = (values * factor).round(decimals)
            new = new.where(values > 0, values)
        X[column] = new.where(values.notna())
    return X


def shuffled_texts(ds, X, rng):
    """The rows as text, with the features in a random order."""
    texts = []
    for row in X.to_dict(orient="records"):
        names = list(row)
        order = rng.permutation(len(names))
        shuffled = {}
        for i in order:
            shuffled[names[i]] = row[names[i]]
        texts.append(serialize_row(shuffled, ds.feature_labels, ds.context))
    return texts


def summarise(name, variant, y, base, other, rng, n_boot=2000):
    """Compare the original answers with the changed ones; bootstrap interval for the change in log loss."""
    m_base = evaluate(y, base)
    m_other = evaluate(y, other)
    idx = np.arange(len(y))

    def ll(p, i):
        return -np.mean(np.log(np.clip(p[i, y[i]], 1e-15, 1)))

    diffs = []
    for _ in range(n_boot):
        i = rng.choice(idx, size=len(idx))
        diffs.append(ll(other, i) - ll(base, i))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    row = {
        "dataset": name, "variant": variant, "n": len(y),
        "log_loss_orig": m_base["log_loss"], "log_loss_new": m_other["log_loss"],
        "delta_log_loss": m_other["log_loss"] - m_base["log_loss"], "delta_ci_low": lo, "delta_ci_high": hi,
        "bal_acc_orig": m_base["balanced_accuracy"], "bal_acc_new": m_other["balanced_accuracy"],
        "flip_rate": float(np.mean(base.argmax(1) != other.argmax(1))),
        "mean_abs_dp": float(np.mean(np.abs(base[:, 1] - other[:, 1]))),
    }
    if base.shape[1] == 2:
        row["auc_orig"] = roc_auc_score(y, base[:, 1])
        row["auc_new"] = roc_auc_score(y, other[:, 1])
    return row


def recall_test(ds, column, client, rng, max_workers):
    """Accuracy in finding the true value of a hidden feature among four values from the dataset."""
    rows = ds.X_test[ds.X_test[column].notna()]
    truth = rows[column].to_numpy(float)
    pool = np.unique(ds.X_train[column].dropna().to_numpy(float))
    marginal = ds.X_train[column].dropna().to_numpy(float)

    # Four options per row: the true value and three wrong values, drawn with their natural frequency.
    options = []
    for true in truth:
        wrong = []
        while len(wrong) < min(3, len(pool) - 1):
            value = float(rng.choice(marginal))
            if value != true and value not in wrong:
                wrong.append(value)
        options.append(rng.permutation([true, *wrong]))

    # The rows as text, without the hidden column.
    label = ds.feature_labels.get(column, column)
    texts = []
    for row in rows.drop(columns=column).to_dict(orient="records"):
        texts.append(serialize_row(row, ds.feature_labels, ds.context))

    def ask(item):
        text, opts = item
        names = [f"{label}: {format_value(v)}" for v in opts]
        probabilities, _, _ = client.decide(text, f"Which {label} was recorded for this patient?", names)
        return probabilities

    with ThreadPoolExecutor(max_workers) as pool_exec:
        probs = list(pool_exec.map(ask, zip(texts, options)))

    hits = []
    p_true = []
    for opts, p, true in zip(options, probs, truth):
        hits.append(opts[p.argmax()] == true)
        p_true.append(p[opts == true][0])
    hits = np.array(hits)

    # Baseline: a random forest predicts the hidden value from the other features; take the closest option.
    known = ds.X_train[ds.X_train[column].notna()]
    both = pd.get_dummies(pd.concat([known, rows]).drop(columns=column)).fillna(-1).astype(float)
    forest = RandomForestRegressor(500, min_samples_leaf=5, random_state=SEED, n_jobs=4)
    forest.fit(both.iloc[:len(known)], known[column].astype(float))
    guess = forest.predict(both.iloc[len(known):])
    rf_hits = []
    for opts, g, true in zip(options, guess, truth):
        rf_hits.append(opts[np.abs(opts - g).argmin()] == true)
    rf_hits = np.array(rf_hits)

    half = 1.96 * np.sqrt(hits.mean() * (1 - hits.mean()) / len(hits))  # 95 % normal interval
    return {"dataset": ds.name, "variant": f"recall:{column}", "n": len(hits), "recall_acc": hits.mean(),
            "recall_ci_low": hits.mean() - half, "recall_ci_high": hits.mean() + half,
            "recall_mean_p_true": float(np.mean(p_true)), "recall_rf_acc": rf_hits.mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=HERE / "data" / "processed")
    parser.add_argument("--datasets", nargs="+", default=["adult", "bank", "titanic"])
    parser.add_argument("--tdm", choices=sorted(TDM_SETTINGS), default="jev")
    parser.add_argument("--recall", action="store_true", help="Also run the hidden-value recall test.")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "tdm_cache")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "contamination_check.csv")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    key = load_api_key(HERE / ".env", TDM_SETTINGS[args.tdm]["key_env"])
    client = DecisionClient(args.tdm, api_key=key, cache_dir=args.cache_dir)
    tdm = DecisionTDM(client, max_workers=args.max_workers)
    rows = []
    for name in args.datasets:
        ds = TabularDataset.from_directory(args.data_dir / name)
        rng = np.random.default_rng(SEED)
        positions = np.arange(len(ds.X_test))
        base, _ = tdm.scores(ds, "test", positions)
        jittered = jitter_frame(ds.X_test, JITTER[name], rng)
        jittered_texts = []
        for row in jittered.to_dict(orient="records"):
            jittered_texts.append(serialize_row(row, ds.feature_labels, ds.context))
        p_jitter, _ = tdm.score_texts(jittered_texts, ds.task_instructions, ds.class_names, f"{name}/jitter")
        p_shuffle, _ = tdm.score_texts(shuffled_texts(ds, ds.X_test, rng), ds.task_instructions,
                                       ds.class_names, f"{name}/shuffle")
        rows.append(summarise(name, "jitter", ds.y_test, base, p_jitter, rng))
        rows.append(summarise(name, "shuffle", ds.y_test, base, p_shuffle, rng))
        if args.recall:
            for column in RECALL.get(name, []):
                rows.append(recall_test(ds, column, client, np.random.default_rng(SEED), args.max_workers))
    result = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out, index=False)
    pd.set_option("display.width", 220)
    print(result.round(3).to_string(index=False))
    logging.info("TDM API calls: %d, reported cost: %.6f credits.", client.api_calls, client.total_cost)


if __name__ == "__main__":
    main()
