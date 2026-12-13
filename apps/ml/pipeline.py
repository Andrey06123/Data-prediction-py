"""Preprocessing and model in one scikit-learn pipeline.

Everything that learns from data (imputation values, scaling, categories) is a
pipeline step. It is therefore fitted on training rows only, also inside each
cross-validation fold, and no information leaks from the test rows.
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MAX_CATEGORIES = 30


class DatePartsTransformer(TransformerMixin, BaseEstimator):
    """Replace each date column with its year, month and day."""

    parts = ("year", "month", "day")

    def fit(self, X: pd.DataFrame, y: Any = None) -> "DatePartsTransformer":
        """Remember the column names. Nothing is learned from the values."""
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Return the date parts as floats, with NaN for missing dates."""
        columns = [
            getattr(X[name].dt, part).astype(float).to_numpy()
            for name in X.columns
            for part in self.parts
        ]
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Return names such as ``listed_date_month``."""
        return np.asarray(
            [f"{name}_{part}" for name in self.feature_names_in_ for part in self.parts],
            dtype=object,
        )


def build_preprocessor(schema: list[dict[str, Any]]) -> ColumnTransformer:
    """Create the transformer that turns the feature columns into numbers."""
    names: dict[str, list[str]] = {"numeric": [], "datetime": [], "categorical": []}
    for spec in schema:
        names[spec["kind"]].append(spec["name"])

    numeric = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    dates = Pipeline(
        [
            ("parts", DatePartsTransformer()),
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            (
                "encode",
                # Rare and unseen categories share one column instead of failing.
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    max_categories=MAX_CATEGORIES,
                    sparse_output=False,
                ),
            ),
        ]
    )
    steps = {"numeric": numeric, "datetime": dates, "categorical": categorical}
    return ColumnTransformer(
        [(kind, steps[kind], columns) for kind, columns in names.items() if columns]
    )


def build_pipeline(estimator: BaseEstimator, schema: list[dict[str, Any]]) -> Pipeline:
    """Combine preprocessing and an estimator."""
    return Pipeline([("preprocess", build_preprocessor(schema)), ("model", estimator)])
