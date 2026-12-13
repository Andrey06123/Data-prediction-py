"""Splitting the data, fitting algorithms and evaluating them.

This module works on plain frames and arrays and knows nothing about the database.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from apps.core.exceptions import UserFacingError
from apps.datasets.io import column_kind, to_text

from .metrics import (
    classification_evaluation,
    classification_metrics,
    regression_evaluation,
    regression_metrics,
)
from .models import ProblemType
from .pipeline import build_pipeline
from .registry import Algorithm
from .schema import build_schema, prepare_features

logger = logging.getLogger(__name__)

CV_FOLDS = 5
TUNING_ITERATIONS = 10
MIN_ROWS = 30
MIN_ROWS_PER_CLASS = 10
MAX_CLASSES = 50
IMPORTANCE_ROWS = 500

# Main metric of each problem type: used for cross-validation and the ranking.
# scikit-learn scores are always "higher is better", hence the negative RMSE.
SCORING = {
    ProblemType.REGRESSION: "neg_root_mean_squared_error",
    ProblemType.CLASSIFICATION: "f1_weighted",
}


@dataclass(frozen=True)
class TrainingData:
    """Prepared training and test rows."""

    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    schema: list[dict[str, Any]]
    classes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FittedModel:
    """A fitted pipeline and everything that is stored about it."""

    pipeline: Pipeline
    cv_score: float
    metrics: dict[str, Any]
    evaluation: dict[str, Any]
    importance: list[dict[str, Any]]
    seconds: float


def split_data(
    frame: pd.DataFrame,
    *,
    target: str,
    features: list[str],
    problem_type: str,
    test_size: float,
    seed: int,
    max_rows: int,
) -> TrainingData:
    """Clean the target, split the rows and build the input schema.

    The schema describes training rows only, so it contains nothing from the test rows.
    """
    absent = [name for name in [target, *features] if name not in frame.columns]
    if absent:
        raise UserFacingError(f"These columns are missing from the dataset: {', '.join(absent)}.")

    notes = []
    rows = frame[frame[target].notna()]
    if len(rows) < len(frame):
        notes.append(f"{len(frame) - len(rows):,} rows without a value in {target} were skipped.")

    if problem_type == ProblemType.REGRESSION:
        if column_kind(rows[target]) != "numeric":
            raise UserFacingError(f"{target} is not a number column, so regression is impossible.")
    else:
        rows, skipped = _drop_rare_classes(rows, target)
        notes.extend(skipped)

    if len(rows) > max_rows:
        notes.append(f"Trained on a random sample of {max_rows:,} of {len(rows):,} rows.")
        rows = rows.sample(max_rows, random_state=seed)
        if problem_type == ProblemType.CLASSIFICATION:
            rows, skipped = _drop_rare_classes(rows, target)
            notes.extend(skipped)
    if len(rows) < MIN_ROWS:
        raise UserFacingError(
            f"Only {len(rows)} usable rows are left. At least {MIN_ROWS} are needed to train."
        )

    classes: list[str] = []
    if problem_type == ProblemType.REGRESSION:
        y = rows[target].to_numpy(dtype=float)
    else:
        labels = to_text(rows[target])
        classes = _sorted_classes(labels.unique().tolist())
        y = labels.map({label: number for number, label in enumerate(classes)}).to_numpy(dtype=int)

    x_train, x_test, y_train, y_test = train_test_split(
        rows[features],
        y,
        test_size=test_size,
        random_state=seed,
        stratify=y if classes else None,
    )
    schema = build_schema(x_train)
    return TrainingData(
        x_train=prepare_features(x_train, schema),
        x_test=prepare_features(x_test, schema),
        y_train=y_train,
        y_test=y_test,
        schema=schema,
        classes=classes,
        notes=notes,
    )


def _drop_rare_classes(rows: pd.DataFrame, target: str) -> tuple[pd.DataFrame, list[str]]:
    """Remove classes that are too small for a stratified split and cross-validation."""
    labels = to_text(rows[target])
    counts = labels.value_counts()
    kept = counts[counts >= MIN_ROWS_PER_CLASS]
    if len(kept) < 2:
        raise UserFacingError(
            f"{target} needs at least two different values that each appear in "
            f"{MIN_ROWS_PER_CLASS} or more rows."
        )
    if len(kept) > MAX_CLASSES:
        raise UserFacingError(
            f"{target} has {len(kept)} different values. Classification supports up to "
            f"{MAX_CLASSES}. Choose another target, or regression if it is a number."
        )
    if len(kept) == len(counts):
        return rows, []
    rare = ", ".join(map(str, counts.index.difference(kept.index)[:5]))
    note = (
        f"{len(counts) - len(kept)} values of {target} with fewer than {MIN_ROWS_PER_CLASS} rows "
        f"were left out, for example {rare}. The models never predict them."
    )
    return rows[labels.isin(kept.index)], [note]


def _sorted_classes(labels: list[str]) -> list[str]:
    """Sort numerically when every label is a number, alphabetically otherwise."""
    try:
        return sorted(labels, key=float)
    except ValueError:
        return sorted(labels)


def fit_algorithm(
    algorithm: Algorithm,
    data: TrainingData,
    *,
    problem_type: str,
    seed: int,
    tune: bool,
    n_jobs: int,
) -> FittedModel:
    """Cross-validate, fit on all training rows and evaluate on the test rows."""
    started = time.perf_counter()
    scoring = SCORING[ProblemType(problem_type)]
    splitter = KFold if problem_type == ProblemType.REGRESSION else StratifiedKFold
    folds = splitter(n_splits=CV_FOLDS, shuffle=True, random_state=seed)
    pipeline = build_pipeline(algorithm.create(seed, n_jobs), data.schema)

    parameters: dict[str, Any] = {}
    if tune and algorithm.search_space:
        search = RandomizedSearchCV(
            pipeline,
            {f"model__{name}": values for name, values in algorithm.search_space.items()},
            n_iter=min(TUNING_ITERATIONS, _space_size(algorithm)),
            scoring=scoring,
            cv=folds,
            random_state=seed,
            error_score="raise",
        )
        search.fit(data.x_train, data.y_train)
        pipeline = search.best_estimator_
        cv_mean = float(search.best_score_)
        cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
        parameters = {
            name.removeprefix("model__"): value for name, value in search.best_params_.items()
        }
    else:
        scores = cross_val_score(
            pipeline, data.x_train, data.y_train, scoring=scoring, cv=folds, error_score="raise"
        )
        cv_mean, cv_std = float(scores.mean()), float(scores.std())
        pipeline.fit(data.x_train, data.y_train)
    seconds = time.perf_counter() - started

    predicted = np.asarray(pipeline.predict(data.x_test))
    if problem_type == ProblemType.REGRESSION:
        metrics: dict[str, Any] = regression_metrics(data.y_test, predicted)
        evaluation: dict[str, Any] = regression_evaluation(data.y_test, predicted, seed)
    else:
        probabilities = np.asarray(pipeline.predict_proba(data.x_test))
        metrics = classification_metrics(data.y_test, predicted, probabilities)
        evaluation = classification_evaluation(
            data.y_test, predicted, probabilities, data.classes
        )
    metrics.update(cv_mean=abs(cv_mean), cv_std=cv_std, parameters=parameters)
    return FittedModel(
        pipeline=pipeline,
        cv_score=cv_mean,
        metrics=metrics,
        evaluation=evaluation,
        importance=feature_importance(pipeline, data, scoring=scoring, seed=seed),
        seconds=seconds,
    )


def _space_size(algorithm: Algorithm) -> int:
    size = 1
    for values in algorithm.search_space.values():
        size *= len(values)
    return size


def feature_importance(
    pipeline: Pipeline, data: TrainingData, *, scoring: str, seed: int
) -> list[dict[str, Any]]:
    """Measure how much worse the model gets when one column is shuffled.

    Permutation importance works for every algorithm and gives one value per
    original column, not one per encoded category. Values are shares of the total.
    """
    x, y = data.x_test, data.y_test
    if len(x) > IMPORTANCE_ROWS:
        chosen = np.random.default_rng(seed).choice(len(x), IMPORTANCE_ROWS, replace=False)
        x, y = x.iloc[chosen], y[chosen]
    result = permutation_importance(
        pipeline,
        x,
        y,
        scoring=scoring,
        n_repeats=5 if x.shape[1] <= 30 else 2,
        random_state=seed,
    )
    values = np.clip(np.nan_to_num(result.importances_mean), 0, None)
    total = values.sum()
    shares = values / total if total > 0 else values
    return [
        {"feature": str(x.columns[index]), "importance": float(shares[index])}
        for index in np.argsort(-shares, kind="stable")
    ]
