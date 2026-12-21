"""Loading a processed dataset, drawing the few-shot rows and making the folds."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


@dataclass
class TabularDataset:
    """One processed dataset. Labels are 0..K-1 in the order of class_names; for binary tasks 1 is positive.

    class_names are also the answers shown to the TDM. text_train / text_test are optional ready-made
    texts for the TDM; without them the rows are written with the "The <feature> is <value>." template.
    """

    name: str
    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    class_names: list
    task_instructions: str
    categorical_features: list = field(default_factory=list)
    feature_labels: dict = field(default_factory=dict)
    context: str = ""
    text_train: pd.Series = None
    text_test: pd.Series = None

    def __post_init__(self):
        self.X_train = self.X_train.reset_index(drop=True)
        self.X_test = self.X_test.reset_index(drop=True)
        self.y_train = np.asarray(self.y_train, dtype=int)
        self.y_test = np.asarray(self.y_test, dtype=int)
        self.class_names = [str(c) for c in self.class_names]
        if self.text_train is not None:
            self.text_train = self.text_train.reset_index(drop=True)
        if self.text_test is not None:
            self.text_test = self.text_test.reset_index(drop=True)

    @property
    def n_classes(self):
        return len(self.class_names)

    @property
    def numeric_features(self):
        return [c for c in self.X_train.columns if c not in self.categorical_features]

    def split(self, split):
        if split == "train":
            return self.X_train, self.y_train
        return self.X_test, self.y_test

    def texts(self, split, positions):
        """Ready-made texts for these rows, or None if there are none."""
        text = self.text_train if split == "train" else self.text_test
        if text is None:
            return None
        return text.iloc[positions].astype(str).tolist()

    @classmethod
    def from_directory(cls, path):
        """Load train.csv, test.csv and meta.json from one folder."""
        path = Path(path)
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        train = pd.read_csv(path / "train.csv")
        test = pd.read_csv(path / "test.csv")
        target = meta["target"]

        # Target values -> class codes 0..K-1, in the order of class_values.
        codes = {}
        for i, value in enumerate(meta["class_values"]):
            codes[str(value)] = i
        y_train = train[target].astype(str).map(codes).to_numpy(dtype=int)
        y_test = test[target].astype(str).map(codes).to_numpy(dtype=int)

        # Some datasets have a ready-made text for the TDM in an extra column.
        drop = [target]
        text_train = None
        text_test = None
        text_column = meta.get("text_column")
        if text_column:
            drop.append(text_column)
            text_train = train[text_column]
            text_test = test[text_column]

        return cls(
            name=meta.get("name", path.name),
            X_train=train.drop(columns=drop),
            y_train=y_train,
            X_test=test.drop(columns=drop),
            y_test=y_test,
            class_names=meta.get("class_names", list(codes)),
            task_instructions=meta["task_instructions"],
            categorical_features=meta.get("categorical_features", []),
            feature_labels=meta.get("feature_labels", {}),
            context=meta.get("context", ""),
            text_train=text_train,
            text_test=text_test,
        )


def allocate_counts(weights, n, min_per_class, capacity=None):
    """Number of rows per class: they sum to n and follow the class proportions (weights) as closely
    as possible, with at least min_per_class rows and at most capacity rows per class.

    Returns None if this is not possible, e.g. 8 rows for 3 classes with at least 4 rows each.
    """
    weights = np.asarray(weights, dtype=float)
    k = len(weights)
    if capacity is None:
        capacity = np.full(k, n)
    capacity = np.asarray(capacity, dtype=int)

    if n < k * min_per_class:
        return None
    if (capacity < min_per_class).any():
        return None
    if capacity.sum() < n:
        return None

    # Ideal (fractional) number of rows per class, rounded down.
    ideal = n * weights / weights.sum()
    counts = np.floor(ideal).astype(int)

    # Give the rows that are left to the classes with the largest remainders.
    rows_left = n - counts.sum()
    remainders = ideal - counts
    order = np.argsort(-remainders, kind="stable")
    for i in order[:rows_left]:
        counts[i] += 1

    # Respect the minimum and the capacity of every class.
    counts = np.maximum(counts, min_per_class)
    counts = np.minimum(counts, capacity)

    # That can change the total, so move rows until it is n again.
    while counts.sum() > n:
        # Take a row from the class that is furthest above its ideal share (but still above the minimum).
        above = np.where(counts > min_per_class, counts - ideal, -np.inf)
        counts[np.argmax(above)] -= 1
    while counts.sum() < n:
        # Give a row to the class that is furthest below its ideal share (and still has rows available).
        below = np.where(counts < capacity, ideal - counts, -np.inf)
        counts[np.argmax(below)] += 1
    return counts


def draw_few_shot_split(y, seed, pool_size, budgets, min_per_class):
    """Stratified pool from the train split, then stratified subsets of the pool.

    Each class is shuffled once and every budget takes the first rows of it, so the smaller
    budgets are contained in the larger ones. Returns the pool, a dict budget -> rows (positions
    in X_train) and the list of budgets that are too small.
    """
    y = np.asarray(y, dtype=int)
    rng = np.random.default_rng(seed)
    k = int(y.max()) + 1
    class_counts = np.bincount(y, minlength=k)

    # The pool: for every class, shuffle its rows and keep as many as the pool needs.
    pool_counts = allocate_counts(class_counts, min(pool_size, len(y)), min_per_class, class_counts)
    shuffled = []
    for c in range(k):
        rows_of_class = np.flatnonzero(y == c)
        shuffled.append(rng.permutation(rows_of_class)[:pool_counts[c]])
    pool = np.sort(np.concatenate(shuffled))

    # Every budget takes the first rows of each shuffled class.
    subsets = {}
    infeasible = []
    for budget in sorted(budgets):
        counts = allocate_counts(class_counts, budget, min_per_class, pool_counts)
        if counts is None:
            infeasible.append(budget)
            continue
        parts = []
        for c in range(k):
            parts.append(shuffled[c][:counts[c]])
        subsets[budget] = np.sort(np.concatenate(parts))
    return pool, subsets, infeasible


def make_folds(y, n_folds, seed):
    """Stratified folds (positions in y), shared by all methods."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y))
