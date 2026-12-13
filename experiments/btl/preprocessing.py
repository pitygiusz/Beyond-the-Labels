"""Preprocessing for the tabular classifiers, fitted on training rows only."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_CATEGORY = "__missing__"


class TabularPreprocessor:
    """One-hot categorical columns; optionally impute and scale numeric columns.

    Missing categories become their own level. Numeric NaNs are kept when
    ``impute=False`` (LightGBM and TabPFN handle them natively).
    """

    def __init__(self, categorical_features: list[str], numeric_features: list[str],
                 impute: bool = True, scale: bool = False) -> None:
        self.categorical_features = list(categorical_features)
        self.numeric_features = list(numeric_features)
        self.impute = impute
        self.scale = scale

    def fit(self, X: pd.DataFrame) -> "TabularPreprocessor":
        numeric_steps = []
        if self.impute:
            numeric_steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
        if self.scale:
            numeric_steps.append(("scale", StandardScaler()))
        transformers = []
        if self.numeric_features:
            transformers.append(
                ("num", Pipeline(numeric_steps) if numeric_steps else "passthrough", self.numeric_features)
            )
        if self.categorical_features:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), self.categorical_features)
            )
        self.transformer_ = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
        self.transformer_.fit(self._prepare(X))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.transformer_.transform(self._prepare(X)), dtype=float)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)

    @property
    def feature_names_out(self) -> list[str]:
        return list(self.transformer_.get_feature_names_out())

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in self.numeric_features:
            X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)
        for column in self.categorical_features:
            X[column] = X[column].map(lambda v: MISSING_CATEGORY if pd.isna(v) else str(v)).astype(object)
        return X
