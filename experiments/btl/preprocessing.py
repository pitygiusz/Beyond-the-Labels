"""Preprocessing for the tabular classifiers, fitted on the training rows only."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MISSING_CATEGORY = "__missing__"


def category_text(value):
    """Categories as text; a missing category becomes its own level."""
    if pd.isna(value):
        return MISSING_CATEGORY
    return str(value)


class TabularPreprocessor:
    """One-hot encodes categories; can impute (median) and scale numbers."""

    def __init__(self, categorical_features, numeric_features, impute=True, scale=False):
        self.categorical_features = list(categorical_features)
        self.numeric_features = list(numeric_features)
        self.impute = impute
        self.scale = scale

    def fit(self, X):
        numeric_steps = []
        if self.impute:
            numeric_steps.append(("impute", SimpleImputer(strategy="median", keep_empty_features=True)))
        if self.scale:
            numeric_steps.append(("scale", StandardScaler()))

        transformers = []
        if self.numeric_features:
            if numeric_steps:
                numeric = Pipeline(numeric_steps)
            else:
                numeric = "passthrough"  # LightGBM and TabPFN get the numbers as they are
            transformers.append(("num", numeric, self.numeric_features))
        if self.categorical_features:
            one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            transformers.append(("cat", one_hot, self.categorical_features))

        self.transformer_ = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
        self.transformer_.fit(self.prepare(X))
        return self

    def transform(self, X):
        return np.asarray(self.transformer_.transform(self.prepare(X)), dtype=float)

    def prepare(self, X):
        """Numbers as floats and categories as text, the same way at fit and at transform."""
        X = X.copy()
        for column in self.numeric_features:
            X[column] = pd.to_numeric(X[column], errors="coerce").astype(float)
        for column in self.categorical_features:
            X[column] = X[column].map(category_text).astype(object)
        return X
