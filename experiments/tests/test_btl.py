"""Tests for the training pipeline. Run: ``python -m pytest tests`` or ``python tests/test_btl.py``."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))

from btl import (BasalClient, ConfidenceCascade, ExperimentConfig, ExperimentRunner, PrecomputedTDM,  # noqa: E402
                 RowSerializer, TabularDataset, WeightedAveraging, allocate_counts, draw_few_shot_split,
                 evaluate, make_folds)

SMALL = ExperimentConfig(standalone_models=("logreg", "rf", "lightgbm"), ensemble_models=("lightgbm",))


def synthetic(name: str, n_classes: int = 2, n: int = 600, seed: int = 0):
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    colour = rng.choice(["red", "green", "blue"], size=n)
    score = x1 + 0.5 * x2 + (colour == "red")
    y = np.digitize(score, np.quantile(score, np.linspace(0, 1, n_classes + 1)[1:-1]))
    if n_classes == 2:
        y = (score > np.quantile(score, 0.7)).astype(int)  # 30 % positive
    X = pd.DataFrame({"x1": x1, "x2": x2, "colour": colour})
    X.loc[rng.random(n) < 0.1, "x2"] = np.nan
    X.loc[rng.random(n) < 0.05, "colour"] = np.nan
    cut = int(0.7 * n)
    ds = TabularDataset(name, X[:cut], y[:cut], X[cut:], y[cut:],
                        class_names=[f"class {c}" for c in range(n_classes)],
                        task_instructions="Which class?", categorical_features=["colour"])
    # Simulated TDM: informative but noisy, like a zero-shot prior.
    logits = np.stack([-(score - c) ** 2 for c in range(n_classes)], axis=1) + rng.normal(0, 1, (n, n_classes))
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    return ds, {"train": p[:cut], "test": p[cut:]}


def test_allocation_follows_proportions_with_minimum():
    counts = allocate_counts(np.array([900, 100]), 8, 4)
    assert counts.tolist() == [4, 4]
    counts = allocate_counts(np.array([700, 300]), 64, 4)
    assert counts.sum() == 64 and counts.tolist() == [45, 19]


def test_split_is_nested_stratified_and_skips_infeasible_budgets():
    y = np.repeat([0, 1, 2], [500, 300, 200])
    split = draw_few_shot_split(y, seed=1, pool_size=128, budgets=(8, 16, 32, 64), min_per_class=4)
    assert split.infeasible_budgets == (8,)  # 3 classes x 4 rows > 8
    assert len(split.pool) == 128 and len(set(split.pool)) == 128
    for small, large in [(16, 32), (32, 64)]:
        assert set(split.subsets[small]) <= set(split.subsets[large])
    for budget, idx in split.subsets.items():
        assert len(idx) == budget and np.bincount(y[idx]).min() >= 4
        assert set(idx) <= set(split.pool)
    again = draw_few_shot_split(y, seed=1, pool_size=128, budgets=(16,), min_per_class=4)
    assert np.array_equal(again.subsets[16], split.subsets[16])


def test_folds_cover_each_row_once():
    y = np.array([0] * 5 + [1] * 3 + [0] * 0 + [1] * 1 + [0] * 7)
    folds = make_folds(y, 4, seed=0)
    held_out = np.sort(np.concatenate([val for _, val in folds]))
    assert np.array_equal(held_out, np.arange(len(y)))


def test_tuning_tie_breaks_towards_fewer_tdm_calls():
    y = np.array([0, 1, 1, 0])
    p = np.array([[0.8, 0.2], [0.3, 0.7], [0.2, 0.8], [0.6, 0.4]])
    avg = WeightedAveraging().fit(y, p, p.copy())  # identical models: every weight ties
    assert avg.weight_ == 0.0
    cascade = ConfidenceCascade().fit(y, p, p.copy())
    assert cascade.threshold_ == 0.5 and cascade.predict(p, p).tdm_call_rate == 0.0


def test_calibrator_fixes_shifted_tdm():
    from btl import TDMCalibrator
    from btl.metrics import log_loss
    rng = np.random.default_rng(0)
    y = (rng.random(400) < 0.3).astype(int)
    score = np.clip(0.75 + 0.2 * (y - 0.5) + rng.normal(0, 0.05, 400), 0.01, 0.99)  # informative, biased to 1
    p = np.column_stack([1 - score, score])
    cal = TDMCalibrator().fit(p[:200], y[:200]).transform(p[200:])
    assert log_loss(y[200:], cal) < log_loss(y[200:], p[200:]) - 0.2
    assert abs(cal[:, 1].mean() - y[200:].mean()) < 0.1


def test_identity_calibrator_keeps_a_good_tdm_and_drops_a_useless_one():
    from btl.ensembles import IdentityPriorCalibrator
    from btl.metrics import log_loss
    rng = np.random.default_rng(1)
    y = (rng.random(64) < 0.5).astype(int)
    good = np.column_stack([np.where(y == 1, 0.1, 0.9), np.where(y == 1, 0.9, 0.1)])
    cal = IdentityPriorCalibrator().fit(good[:8], y[:8])
    assert cal.temperature_ > 0.7 and log_loss(y, cal.transform(good)) < 0.2  # 8 rows: TDM kept
    useless = np.tile([0.05, 0.95], (64, 1))
    cal = IdentityPriorCalibrator().fit(useless, y)
    assert abs(cal.transform(useless)[:, 1].mean() - y.mean()) < 0.1  # shrunk to the class rate


def test_metrics():
    y = np.array([0, 1])
    perfect = evaluate(y, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert perfect["brier"] == 0 and perfect["balanced_accuracy"] == 1 and perfect["log_loss"] < 1e-10
    coin = evaluate(y, np.full((2, 2), 0.5))
    assert np.isclose(coin["log_loss"], np.log(2)) and np.isclose(coin["brier"], 0.25)


def test_serializer_omits_missing_values():
    text = RowSerializer({"age": "age in years"})({"age": 63.0, "chol": np.nan, "sex": "male", "x": " "})
    assert text == "The age in years is 63. The sex is male."


def test_pipeline_binary_and_multiclass(tmp_path=None):
    tmp_path = Path(tmp_path or EXPERIMENTS / "results" / "_test")
    out = tmp_path / "results.csv"
    out.unlink(missing_ok=True)
    binary, p_bin = synthetic("toy_binary", 2)
    multi, p_multi = synthetic("toy_multi", 3, seed=1)
    tdm = PrecomputedTDM({"toy_binary": p_bin, "toy_multi": p_multi})

    results = ExperimentRunner(SMALL, tdm=tdm, results_path=out, predictions_dir=tmp_path / "pred").run([binary, multi])
    # binary: 4 budgets; multiclass: budget 8 infeasible -> 3 budgets
    per_budget = 2 + 3 + 7  # TDM raw + calibrated, 3 standalone, 7 LightGBM combinations
    assert len(results) == 3 * (4 + 3) * per_budget
    assert results[["log_loss", "brier", "balanced_accuracy"]].notna().all().all()
    weighted = results[results.method == "weighted_avg"]
    assert weighted.param.isin(SMALL.weight_grid).all()
    cascade = results[results.method == "cascade"]
    assert cascade.param.isin(SMALL.threshold_grid).all() and cascade.tdm_call_rate.between(0, 1).all()

    files = sorted((tmp_path / "pred").glob("*.npz"))
    assert len(files) == 3 * (4 + 3)
    with np.load(files[0]) as arrays:
        assert {"oof_lightgbm", "test_lightgbm", "test_rf", "tdm_budget", "fold_of_row"} <= set(arrays.files)
    tuned = results.method.str.startswith(("weighted_avg", "cascade"))
    assert (results.loc[tuned, "tune_s"] > 0).all()
    assert (results.loc[results.method.isin(["equal_avg", "tdm_feature", "standalone"]), "tune_s"] == 0).all()
    assert "tune_s" in pd.read_csv(out).columns
    old = tmp_path / "old_format.csv"
    pd.read_csv(out).drop(columns="tune_s").head(0).to_csv(old, index=False)
    try:
        ExperimentRunner(SMALL, tdm=tdm, results_path=old).run([binary])
        raise AssertionError("a results file with other columns must be refused")
    except ValueError:
        pass
    old.unlink()
    rerun = ExperimentRunner(SMALL, tdm=tdm, results_path=out).run([binary, multi])
    assert rerun.empty and len(pd.read_csv(out)) == len(results)
    out.unlink()


def test_pipeline_with_tabpfn():
    import importlib.util
    from btl import export_tabpfn_token
    if importlib.util.find_spec("tabpfn") is None:
        return
    if not export_tabpfn_token(EXPERIMENTS / ".env") and not any(Path.home().glob(".cache/tabpfn*")):
        print("skip test_pipeline_with_tabpfn: no TABPFN_TOKEN (env or .env) and no cached weights")
        return
    config = ExperimentConfig(seeds=(11,), budgets=(16,), standalone_models=("tabpfn",),
                              ensemble_models=("tabpfn",))
    ds, p = synthetic("toy_tabpfn", 2, n=300)
    results = ExperimentRunner(config, tdm=PrecomputedTDM({"toy_tabpfn": p})).run([ds])
    assert len(results) == 2 + 1 + 7
    assert results[["log_loss", "brier", "balanced_accuracy"]].notna().all().all()


def test_client_reads_notebook_cache_offline():
    cache = EXPERIMENTS / "basal_iris_cache"
    if not cache.is_dir():
        return
    client = BasalClient(cache_dir=cache, offline=True)
    state = ("A single iris flower was measured. sepal length (cm) = 5.1; sepal width (cm) = 3.8; "
             "petal length (cm) = 1.6; petal width (cm) = 0.2.")
    result = client.decide(state, "Which iris species is most likely given these measurements?",
                           ["setosa", "versicolor", "virginica"])
    assert result.cache_hit and np.isclose(result.probabilities[0], 0.716704785823822)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
