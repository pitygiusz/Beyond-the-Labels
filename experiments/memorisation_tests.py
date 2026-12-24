"""More tests of whether a decision model has seen a dataset.

    python memorisation_tests.py quiz nextrow --tdm-model google/gemini-decision-2 --max-cost 0.15
    python memorisation_tests.py residual

quiz     Which of four records is the original? The other three have some numbers replaced by
         nearby values that occur in the same column (after Golchin & Surdeanu's data contamination quiz).
nextrow  Five consecutive rows of the published file are shown; which of four rows comes next? The wrong
         rows come from the neighbourhood (after Bordt et al.'s row completion test).
         Chance is 25 % in both. A classifier trained on other rows of the same file shows how far
         plausibility alone leads; evidence of memorisation needs a result above chance and above it.
residual Do zero-shot predictions add information about the test labels beyond classifiers trained
         on up to 10,000 rows? No API requests. TabPFN with 64 rows is the control that cannot know the data.
"""
from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import HistGradientBoostingClassifier

from btl import JevClient, load_api_key

HERE = Path(__file__).resolve().parent
RAW, RESULTS = HERE / "data" / "raw", HERE / "results"
SEED, N_CONTEXT, N_TRAIN = 2026, 5, 3000
ADULT = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation", "relationship",
         "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]
GERMAN = ["status", "duration", "credit_history", "purpose", "credit_amount", "savings", "employment",
          "installment_rate", "personal_status", "other_debtors", "residence_since", "property", "age",
          "other_installment_plans", "housing", "existing_credits", "job", "people_liable", "telephone",
          "foreign_worker", "class"]
NAMES = {"heart": "Kaggle Heart Failure Prediction (heart.csv)", "titanic": "Kaggle Titanic (train.csv)",
         "diabetes": "Pima Indians Diabetes", "german": "Statlog German Credit (german.data)",
         "adult": "UCI Adult (adult.data)", "bank": "UCI Bank Marketing (bank-full.csv)",
         "breast": "Breast Cancer Wisconsin Diagnostic", "telco": "Telco Customer Churn (Kaggle)",
         "nhanes": "NHANES stroke dataset (Kaggle)", "pakwheels": "PakWheels used cars 2026 (Kaggle)",
         "tokyo": "Tokyo apartment rent 2026 (Kaggle)", "smartphone": "Smartphone addiction survey (Kaggle)"}
OLD = ("heart", "titanic", "diabetes", "german", "adult", "bank", "breast", "telco")
# Columns changed in the quiz: many distinct values and no arithmetic link to the other columns shown.
QUIZ = {"heart": ["Cholesterol", "MaxHR"], "titanic": ["Age", "Fare"], "diabetes": ["plas", "mass", "pedi"],
        "german": ["credit_amount", "age"], "adult": ["fnlwgt", "age"], "bank": ["balance", "duration"],
        "breast": ["texture error", "symmetry error"], "nhanes": ["weight_kg", "height_cm"],
        "pakwheels": ["price_pkr", "mileage_km"], "tokyo": ["Size_sqm", "Monthly_Rent_JPY"]}


def read_raw(name: str) -> pd.DataFrame:
    """The published file in its original row order, without identifiers (they would give the order away)."""
    text = {"dtype": str, "keep_default_na": False}
    if name == "heart":
        return pd.read_csv(RAW / "heart/heart.csv", **text)
    if name == "titanic":
        return pd.read_csv(RAW / "titanic/Titanic-Dataset.csv", **text).drop(columns=["PassengerId", "Ticket", "Cabin"])
    if name == "german":
        return pd.read_csv(RAW / "german/german.data", sep=" ", names=GERMAN, **text)
    if name == "adult":
        return pd.read_csv(RAW / "adult/adult.data", names=ADULT, skipinitialspace=True, **text)
    if name == "bank":
        return pd.read_csv(RAW / "bank/bank-full.csv", sep=";", **text)
    if name == "telco":
        return pd.read_csv(RAW / "telco/WA_Fn-UseC_-Telco-Customer-Churn.csv", **text).drop(columns="customerID")
    if name == "diabetes":
        from sklearn.datasets import fetch_openml
        return fetch_openml(data_id=37, as_frame=True, data_home=RAW / "openml", parser="liac-arff").frame.astype(str)
    if name == "breast":
        from sklearn.datasets import load_breast_cancer
        frame = load_breast_cancer(as_frame=True).frame
        return frame[[*frame.columns[:10], "texture error", "symmetry error", "target"]].astype(str)
    if name == "nhanes":
        return pd.read_csv(RAW / "nhanes/stroke_dataset.csv", **text).drop(columns=["SEQN", "bmi", "bmi_category"])
    if name == "pakwheels":
        return pd.read_csv(RAW / "pakwheels/pakwheels_used_cars_2026_clean.csv", **text)[
            ["brand", "model", "variant", "year", "price_pkr", "mileage_km", "fuel_type", "transmission", "engine_cc", "city"]]
    if name == "tokyo":
        return pd.read_csv(RAW / "tokyo/tokyo_apartment_rent_2026_final.csv", **text)
    if name == "smartphone":
        frame = pd.read_csv(RAW / "smartphone/smartphone_addiction_survey.csv", **text)
        return frame.loc[:, "age":"q15"]
    raise KeyError(name)


def encode(X: pd.DataFrame) -> pd.DataFrame:
    """Numbers as numbers, everything else as frequency-ranked codes."""
    out = {}
    for c in X:
        number = pd.to_numeric(X[c], errors="coerce")
        if number.notna().mean() > 0.5:
            out[c] = number
        elif X[c].nunique() < 0.3 * len(X):  # names and other near-unique text would only encode the row order
            out[c] = X[c].map({v: i for i, v in enumerate(X[c].value_counts().index)}).astype(float)
    return pd.DataFrame(out)


def altered(X: pd.DataFrame, i: int, columns: list[str], pools: dict, rng: np.random.Generator, k: int = 3) -> list[dict]:
    """k copies of row i with other values from the same column, all different within a column.

    The true value has a random position in the window the values are drawn from. A window centred on it
    would give the original away as the middle value.
    """
    copies = [X.iloc[i].to_dict() for _ in range(k)]
    for c in columns:
        strings, numbers = pools[c]
        true = float(X[c].iloc[i])
        width = max(20, int(0.16 * len(numbers)))
        for _ in range(20):
            first = np.searchsorted(numbers, true, "left")
            last = np.searchsorted(numbers, true, "right")
            start = rng.integers(first, last) - rng.integers(0, width)
            near = np.arange(max(0, start), min(len(numbers), start + width))
            if len(np.unique(numbers[near])) > k:
                break
        near = rng.permutation(near)
        seen = {true}
        for copy in copies:
            for j in near:
                if numbers[j] not in seen:
                    seen.add(numbers[j])
                    copy[c] = strings[j]
                    break
    return copies


def quiz_items(X: pd.DataFrame, name: str, n: int, rng: np.random.Generator):
    columns, pools = QUIZ[name], {}
    for c in columns:
        s = X.loc[~X[c].isin(["", "nan", "0"]), c]
        order = np.argsort(s.astype(float).to_numpy(), kind="stable")
        pools[c] = (s.to_numpy()[order], s.astype(float).to_numpy()[order])
    usable = X[columns].isin(["", "nan", "0"]).sum(axis=1).to_numpy() == 0
    order = rng.permutation(np.flatnonzero(usable))
    asked, others = order[:n], order[n:n + N_TRAIN]
    items = []
    for i in asked:
        true, wrong = X.iloc[i].to_dict(), altered(X, i, columns, pools, rng)
        if all(len({r[c] for r in (true, *wrong)}) == 4 for c in columns):
            items.append((None, true, wrong))
    # reference: original against changed copies of other rows
    fake = pd.DataFrame([altered(X, i, columns, pools, rng)[0] for i in others])
    both = encode(pd.concat([X, fake, *[pd.DataFrame([t, *w]) for _, t, w in items]], ignore_index=True))
    train = pd.concat([both.iloc[others], both.iloc[len(X):len(X) + len(fake)]])
    clf = HistGradientBoostingClassifier(random_state=SEED, max_iter=150, learning_rate=0.05)
    clf.fit(train.to_numpy(), np.r_[np.ones(len(others)), np.zeros(len(fake))])
    score = clf.predict_proba(both.iloc[len(X) + len(fake):].to_numpy())[:, 1].reshape(-1, 4)
    return items, score


def nextrow_items(X: pd.DataFrame, name: str, n: int, rng: np.random.Generator):
    keys = X.agg("|".join, axis=1).to_numpy()
    E = encode(X).rank(pct=True).fillna(-1).to_numpy()

    def candidates(i):  # i is the true next row; wrong rows lie 6-40 rows away
        near = np.r_[np.arange(i - 40, i - N_CONTEXT - 1), np.arange(i + 6, i + 41)]
        near = near[(near >= 0) & (near < len(X))]
        near = near[~np.isin(keys[near], keys[i - N_CONTEXT:i + 1])]
        _, first = np.unique(keys[near], return_index=True)
        return rng.choice(near[first], 3, replace=False) if len(first) >= 3 else None

    def features(i, j):  # row j as the successor of the context that ends at i - 1
        context = E[i - N_CONTEXT:i]
        return np.r_[np.abs(E[j] - context[-1]), np.abs(E[j] - context).mean(0), (E[j] == context).mean(0)]

    order = rng.permutation(np.arange(N_CONTEXT, len(X)))
    items, tests, used = [], [], 0
    for i in order:
        used += 1
        wrong = candidates(i)
        if wrong is None or keys[i] in keys[i - N_CONTEXT:i]:
            continue
        items.append((X.iloc[i - N_CONTEXT:i], X.iloc[i].to_dict(), [X.iloc[j].to_dict() for j in wrong]))
        tests += [features(i, j) for j in (i, *wrong)]
        if len(items) == n:
            break
    F, t = [], []
    for i in order[used:used + N_TRAIN]:
        wrong = candidates(i)
        if wrong is not None:
            F += [features(i, j) for j in (i, *wrong)]
            t += [1, 0, 0, 0]
    clf = HistGradientBoostingClassifier(random_state=SEED, max_iter=150, learning_rate=0.05).fit(np.array(F), t)
    return items, clf.predict_proba(np.array(tests))[:, 1].reshape(-1, 4)


def run(test: str, name: str, client: JevClient, n: int, workers: int, max_cost: float) -> dict:
    rng = np.random.default_rng([SEED, sorted(NAMES).index(name), test == "quiz"])
    X = read_raw(name)
    items, reference = (quiz_items if test == "quiz" else nextrow_items)(X, name, n, rng)
    line = lambda r: ", ".join(str(v) for v in r.values())
    header = f"Dataset: {NAMES[name]}.\nColumns: {', '.join(X.columns)}."
    orders = [rng.permutation(4) for _ in items]  # position 0 of the unshuffled options is the true row

    def ask(k):
        if client.total_cost > max_cost:
            raise SystemExit("Cost limit reached.")
        context, true, wrong = items[k]
        rows = [line(r) for r in (true, *wrong)]
        if test == "quiz":
            state = header + "\nOne of the four candidate records is an exact row of this dataset; the others were altered."
            question = "Which record appears exactly like this in the dataset?"
        else:
            state = header + "\nFive consecutive rows of the file:\n" + "\n".join(
                line(r) for r in context.to_dict(orient="records"))
            question = "Which row comes directly after these rows in the original file?"
        return client.decide(state, question, [rows[o] for o in orders[k]]).probabilities

    with ThreadPoolExecutor(workers) as pool:
        probs = list(pool.map(ask, range(len(items))))
    hits = np.array([orders[k][p.argmax()] == 0 for k, p in enumerate(probs)])
    ref = reference.argmax(1) == 0
    only, ref_only = int((hits & ~ref).sum()), int((~hits & ref).sum())
    ci = binomtest(int(hits.sum()), len(hits)).proportion_ci(method="wilson")
    return {"test": test, "dataset": name, "old": name in OLD, "n": len(hits), "accuracy": hits.mean(),
            "ci_low": ci.low, "ci_high": ci.high, "reference_acc": ref.mean(),
            "mean_p_true": float(np.mean([p[orders[k] == 0][0] for k, p in enumerate(probs)])),
            "p_chance": binomtest(int(hits.sum()), len(hits), 0.25, alternative="greater").pvalue,
            "p_reference": binomtest(only, only + ref_only, 0.5, alternative="greater").pvalue if only + ref_only else 1.0}


def residual() -> pd.DataFrame:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import ttest_rel

    from btl import TabularDataset
    from btl.models import TabularClassifier
    from report_assets import DATASETS, NEW, PREDICTIONS

    rows, logp = [], lambda p: np.log(np.clip(p, 1e-6, 1))
    for name in DATASETS:
        ds = TabularDataset.from_directory(HERE / "data" / "processed" / name)
        y, folder = ds.y_test, PREDICTIONS / ("jev_new" if name in NEW else "jev_idcal")
        keep = np.sort(np.random.default_rng(SEED).permutation(len(ds.X_train))[:10_000])
        X_train = ds.X_train.iloc[keep]
        cat = [c for c in ds.categorical_features if X_train[c].nunique() <= 200]
        full = [TabularClassifier(m, ds.n_classes, cat, ds.numeric_features, seed=11)
                .fit(X_train, ds.y_train[keep]).predict_proba(ds.X_test) for m in ("logreg", "rf", "lightgbm")]
        load = lambda f, key: np.load(f / f"{name}_seed11_budget64.npz")[key]
        extra = {"TabPFN-64": load(folder, "test_tabpfn"), "Jev 1.13": load(folder, "tdm_test"),
                 "Jev 1.16": load(PREDICTIONS / "jev116_nofeature", "tdm_test"),
                 "Gemini Decision 2": load(PREDICTIONS / "gemini2_nofeature", "tdm_test")}
        base = np.hstack([logp(p) for p in full])
        folds = StratifiedKFold(10, shuffle=True, random_state=SEED)
        stack = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000))
        loss = lambda F: -logp(cross_val_predict(stack, F, y, cv=folds, method="predict_proba"))[np.arange(len(y)), y]
        alone, mean_full = loss(base), np.mean(full, axis=0)
        # atypical rows: three strong classifiers together give the true class less than 25 %
        odd = mean_full[np.arange(len(y)), y] < 0.25
        for model, p in extra.items():
            both = loss(np.hstack([base, logp(p)]))
            rows.append({"dataset": name, "new": name in NEW, "model": model, "n": len(y), "loss_full": alone.mean(),
                         "gain_pct": 100 * (1 - both.mean() / alone.mean()),
                         "p": ttest_rel(alone, both, alternative="greater").pvalue,
                         "n_atypical": int(odd.sum()), "acc_atypical": float((p.argmax(1) == y)[odd].mean()) if odd.any() else np.nan})
        print(name, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tests", nargs="+", choices=["quiz", "nextrow", "residual"])
    parser.add_argument("--tdm-model", default="typesafe/jev-1.13")
    parser.add_argument("--datasets", nargs="+", default=list(NAMES))
    parser.add_argument("--n", type=int, default=80)
    parser.add_argument("--max-cost", type=float, default=0.10, help="Stop when this run has cost more, in USD.")
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    pd.set_option("display.width", 220, "display.max_rows", 200)
    if "residual" in args.tests:
        table = residual()
        table.to_csv(args.out or RESULTS / "memorisation_residual.csv", index=False)
        for value in ("gain_pct", "p", "acc_atypical"):
            print(f"\n{value}\n", table.pivot(index="dataset", columns="model", values=value).round(3).to_string())
        return
    client = JevClient(api_key=load_api_key(HERE / ".env", JevClient.key_env), cache_dir=HERE / "tdm_cache",
                       model=args.tdm_model, option_key_style="index")
    rows = []
    for test in args.tests:
        for name in args.datasets:
            if test == "quiz" and name not in QUIZ:
                continue
            rows.append({"model": args.tdm_model, **run(test, name, client, args.n, args.max_workers, args.max_cost)})
            print(test, name, f"acc {rows[-1]['accuracy']:.2f} ref {rows[-1]['reference_acc']:.2f}, ${client.total_cost:.4f}", flush=True)
            if args.out:
                pd.DataFrame(rows).to_csv(args.out, index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(f"API calls: {client.api_calls}, cost: ${client.total_cost:.4f}")


if __name__ == "__main__":
    main()
