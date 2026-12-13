"""The algorithms that are compared for each problem type."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier

from .models import ProblemType

try:
    from xgboost import XGBClassifier, XGBRegressor
except (ImportError, OSError, ValueError):
    # Not installed, or its native library cannot be loaded (XGBoostError is a
    # ValueError). The other algorithms work without it.
    XGBClassifier = XGBRegressor = None


@dataclass(frozen=True)
class Algorithm:
    """An algorithm and the values tried when tuning is enabled."""

    label: str
    create: Callable[[int, int], BaseEstimator]
    search_space: dict[str, list[Any]] = field(default_factory=dict)


# Depth and leaf limits keep the saved forests at a reasonable file size.
FOREST = {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 2}
FOREST_SPACE = {
    "n_estimators": [100, 150, 250],
    "max_depth": [6, 10, 16],
    "min_samples_leaf": [1, 2, 5],
    "max_features": ["sqrt", 0.5, 1.0],
}
BOOSTING_SPACE = {
    "learning_rate": [0.03, 0.05, 0.1, 0.2],
    "max_iter": [100, 200, 300],
    "max_leaf_nodes": [7, 15, 31],
    "l2_regularization": [0.0, 0.1, 1.0],
}
XGB = {
    "n_estimators": 250,
    "learning_rate": 0.05,
    "max_depth": 5,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "tree_method": "hist",
}
XGB_SPACE = {
    "n_estimators": [150, 250, 400],
    "learning_rate": [0.03, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.9, 1.0],
}

REGRESSION = [
    Algorithm("Linear Regression", lambda seed, jobs: LinearRegression()),
    Algorithm(
        "Ridge",
        lambda seed, jobs: Ridge(alpha=1.0),
        {"alpha": [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]},
    ),
    Algorithm(
        "Random Forest",
        lambda seed, jobs: RandomForestRegressor(**FOREST, random_state=seed, n_jobs=jobs),
        FOREST_SPACE,
    ),
    Algorithm(
        "Gradient Boosting",
        lambda seed, jobs: HistGradientBoostingRegressor(random_state=seed),
        BOOSTING_SPACE,
    ),
]
CLASSIFICATION = [
    Algorithm(
        "Logistic Regression",
        lambda seed, jobs: LogisticRegression(max_iter=2000, random_state=seed),
        {"C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]},
    ),
    Algorithm(
        "Random Forest",
        lambda seed, jobs: RandomForestClassifier(**FOREST, random_state=seed, n_jobs=jobs),
        FOREST_SPACE,
    ),
    Algorithm(
        "Gradient Boosting",
        lambda seed, jobs: HistGradientBoostingClassifier(random_state=seed),
        BOOSTING_SPACE,
    ),
    Algorithm(
        "KNN",
        lambda seed, jobs: KNeighborsClassifier(n_neighbors=7),
        {"n_neighbors": [3, 5, 7, 9, 11], "weights": ["uniform", "distance"]},
    ),
]
if XGBRegressor is not None:
    REGRESSION.append(
        Algorithm(
            "XGBoost",
            lambda seed, jobs: XGBRegressor(**XGB, random_state=seed, n_jobs=jobs),
            XGB_SPACE,
        )
    )
    CLASSIFICATION.append(
        Algorithm(
            "XGBoost",
            lambda seed, jobs: XGBClassifier(**XGB, random_state=seed, n_jobs=jobs),
            XGB_SPACE,
        )
    )


def algorithms_for(problem_type: str) -> list[Algorithm]:
    """Return the algorithms to compare."""
    return REGRESSION if problem_type == ProblemType.REGRESSION else CLASSIFICATION
