"""Processed dataset container, few-shot sampling and fold construction."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass
class TabularDataset:
    """One processed benchmark, ready for the training pipeline.

    Labels are integer codes ``0..K-1`` in the order of ``class_names``. For binary
    tasks code 1 is the positive class. ``class_names`` are also the options shown
    to the decision model, so write them as answers to ``task_instructions``.
    ``feature_labels`` maps column names to readable names used in the text
    serialisation. If preprocessing already produced the text, pass it as
    ``text_train``/``text_test``; it is used instead of the built-in serialiser.
    """

    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    class_names: list[str]
    task_instructions: str
    categorical_features: list[str] = field(default_factory=list)
    feature_labels: dict[str, str] = field(default_factory=dict)
    context: str = ""
    text_train: pd.Series | None = None
    text_test: pd.Series | None = None

    def __post_init__(self) -> None:
        self.X_train = self.X_train.reset_index(drop=True)
        self.X_test = self.X_test.reset_index(drop=True)
        self.y_train = np.asarray(self.y_train, dtype=int)
        self.y_test = np.asarray(self.y_test, dtype=int)
        self.class_names = [str(c) for c in self.class_names]
        if list(self.X_train.columns) != list(self.X_test.columns):
            raise ValueError(f"{self.name}: train and test columns differ.")
        if len(self.X_train) != len(self.y_train) or len(self.X_test) != len(self.y_test):
            raise ValueError(f"{self.name}: features and labels have different lengths.")
        k = self.n_classes
        if k < 2:
            raise ValueError(f"{self.name}: at least two classes are required.")
        for split, y in (("train", self.y_train), ("test", self.y_test)):
            if len(y) and (y.min() < 0 or y.max() >= k):
                raise ValueError(f"{self.name}: {split} labels outside 0..{k - 1}.")
        if set(np.unique(self.y_train)) != set(range(k)):
            raise ValueError(f"{self.name}: every class must occur in the train split.")
        unknown = set(self.categorical_features) - set(self.X_train.columns)
        if unknown:
            raise ValueError(f"{self.name}: unknown categorical columns {sorted(unknown)}.")
        for split, text, X in (("train", self.text_train, self.X_train),
                               ("test", self.text_test, self.X_test)):
            if text is not None and len(text) != len(X):
                raise ValueError(f"{self.name}: text_{split} length does not match X_{split}.")
        if self.text_train is not None:
            self.text_train = self.text_train.reset_index(drop=True)
        if self.text_test is not None:
            self.text_test = self.text_test.reset_index(drop=True)

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def numeric_features(self) -> list[str]:
        cats = set(self.categorical_features)
        return [c for c in self.X_train.columns if c not in cats]

    def split(self, split: str) -> tuple[pd.DataFrame, np.ndarray]:
        if split == "train":
            return self.X_train, self.y_train
        if split == "test":
            return self.X_test, self.y_test
        raise ValueError(f"Unknown split {split!r}.")

    def texts(self, split: str, positions: np.ndarray) -> list[str] | None:
        """Pre-serialised rows, or None when the serialiser should build them."""
        text = self.text_train if split == "train" else self.text_test
        return None if text is None else text.iloc[positions].astype(str).tolist()

    @classmethod
    def from_directory(cls, path: str | Path) -> "TabularDataset":
        """Load ``train`` and ``test`` (.parquet or .csv) plus ``meta.json``.

        meta.json keys: ``name``, ``target``, ``class_values`` (raw target values,
        positive class last for binary tasks), ``task_instructions``; optional:
        ``class_names``, ``categorical_features``, ``feature_labels``, ``context``,
        ``text_column`` (column with a ready serialisation for the TDM).
        """
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        train, test = _read_table(path, "train"), _read_table(path, "test")
        target = meta["target"]
        class_values = [str(v) for v in meta["class_values"]]
        codes = {v: i for i, v in enumerate(class_values)}

        def encode(series: pd.Series, split: str) -> np.ndarray:
            mapped = series.astype(str).map(codes)
            if mapped.isna().any():
                bad = sorted(series[mapped.isna()].astype(str).unique())[:5]
                raise ValueError(f"{path.name}/{split}: target values not in class_values: {bad}")
            return mapped.to_numpy(dtype=int)

        text_column = meta.get("text_column")
        drop = [target] + ([text_column] if text_column else [])
        return cls(
            name=meta.get("name", path.name),
            X_train=train.drop(columns=drop),
            y_train=encode(train[target], "train"),
            X_test=test.drop(columns=drop),
            y_test=encode(test[target], "test"),
            class_names=meta.get("class_names", class_values),
            task_instructions=meta["task_instructions"],
            categorical_features=meta.get("categorical_features", []),
            feature_labels=meta.get("feature_labels", {}),
            context=meta.get("context", ""),
            text_train=train[text_column] if text_column else None,
            text_test=test[text_column] if text_column else None,
        )


def _read_table(directory: Path, stem: str) -> pd.DataFrame:
    if (directory / f"{stem}.parquet").is_file():
        return pd.read_parquet(directory / f"{stem}.parquet")
    if (directory / f"{stem}.csv").is_file():
        return pd.read_csv(directory / f"{stem}.csv")
    raise FileNotFoundError(f"No {stem}.parquet or {stem}.csv in {directory}.")


class InfeasibleBudgetError(ValueError):
    """The budget cannot give every class the required minimum of rows."""


def allocate_counts(weights: np.ndarray, n: int, min_per_class: int,
                    capacity: np.ndarray | None = None) -> np.ndarray:
    """Per-class counts summing to ``n``, as close as possible to ``weights``.

    Largest-remainder rounding, then every class is raised to ``min_per_class``
    and kept within ``capacity`` by moving rows between classes.
    """
    weights = np.asarray(weights, dtype=float)
    k = len(weights)
    capacity = np.full(k, n) if capacity is None else np.asarray(capacity, dtype=int)
    if n < k * min_per_class:
        raise InfeasibleBudgetError(f"{n} rows cannot hold {min_per_class} rows for each of {k} classes.")
    if (capacity < min_per_class).any():
        raise InfeasibleBudgetError(f"A class has fewer than {min_per_class} available rows.")
    if capacity.sum() < n:
        raise InfeasibleBudgetError(f"Only {capacity.sum()} rows available, {n} requested.")

    ideal = n * weights / weights.sum()
    counts = np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal - counts), kind="stable")[: n - counts.sum()]:
        counts[i] += 1
    counts = np.minimum(np.maximum(counts, min_per_class), capacity)
    while counts.sum() > n:
        i = np.argmax(np.where(counts > min_per_class, counts - ideal, -np.inf))
        counts[i] -= 1
    while counts.sum() < n:
        i = np.argmax(np.where(counts < capacity, ideal - counts, -np.inf))
        counts[i] += 1
    return counts


@dataclass(frozen=True)
class FewShotSplit:
    """Labelled rows for one seed: the pool and nested budget subsets.

    All indices are positions in ``X_train``. Budgets that cannot meet the
    per-class minimum are listed in ``infeasible_budgets`` and have no subset.
    """

    seed: int
    pool: np.ndarray
    subsets: dict[int, np.ndarray]
    infeasible_budgets: tuple[int, ...] = ()


def draw_few_shot_split(y: np.ndarray, seed: int, pool_size: int, budgets: tuple[int, ...],
                        min_per_class: int) -> FewShotSplit:
    """Stratified pool from the train split, then stratified subsets of the pool.

    Class proportions follow the full train split. Each class is shuffled once and
    every budget takes a prefix of it, so smaller budgets are contained in larger
    ones whenever the per-class counts grow with the budget.
    """
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    k = int(y.max()) + 1
    class_counts = np.bincount(y, minlength=k)
    pool_counts = allocate_counts(class_counts, min(pool_size, len(y)), min_per_class, class_counts)
    ordered = [rng.permutation(np.flatnonzero(y == c))[: pool_counts[c]] for c in range(k)]

    subsets, infeasible = {}, []
    for budget in sorted(budgets):
        try:
            counts = allocate_counts(class_counts, budget, min_per_class, pool_counts)
        except InfeasibleBudgetError:
            infeasible.append(budget)
            continue
        subsets[budget] = np.sort(np.concatenate([ordered[c][: counts[c]] for c in range(k)]))
    return FewShotSplit(seed, np.sort(np.concatenate(ordered)), subsets, tuple(infeasible))


def make_folds(y: np.ndarray, n_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds as positions within ``y``; shared by every method."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))
