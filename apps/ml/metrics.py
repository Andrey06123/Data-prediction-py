"""Evaluation metrics and the data behind the evaluation charts."""

import logging
import math
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)

MAX_POINTS = 1000
MAX_CURVE_POINTS = 200
MAX_ROC_CLASSES = 8

# key, column title, display filter
REGRESSION_COLUMNS = [("mae", "MAE", "number"), ("rmse", "RMSE", "number"), ("r2", "R²", "ratio")]
CLASSIFICATION_COLUMNS = [
    ("accuracy", "Accuracy", "percent"),
    ("precision", "Precision", "percent"),
    ("recall", "Recall", "percent"),
    ("f1", "F1", "percent"),
    ("roc_auc", "ROC-AUC", "ratio"),
]


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return MAE, RMSE and R²."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": math.sqrt(mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
    }


def classification_metrics(
    actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray
) -> dict[str, float | None]:
    """Return accuracy, weighted precision, recall and F1, and ROC-AUC.

    ``actual`` and ``predicted`` hold class numbers that index the columns of
    ``probabilities``. Each class is weighted by its number of rows.
    """
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": _roc_auc(actual, probabilities),
    }


def _roc_auc(actual: np.ndarray, probabilities: np.ndarray) -> float | None:
    classes = probabilities.shape[1]
    try:
        if classes == 2:
            score = roc_auc_score(actual, probabilities[:, 1])
        else:
            score = roc_auc_score(
                actual,
                probabilities,
                multi_class="ovr",
                average="weighted",
                labels=np.arange(classes),
            )
    except ValueError:
        logger.info("ROC-AUC is undefined: a class is missing from the test rows")
        return None
    return float(score) if math.isfinite(score) else None


def regression_evaluation(
    actual: np.ndarray, predicted: np.ndarray, seed: int
) -> dict[str, list[float]]:
    """Return (a sample of) the test rows for the scatter and residual plots."""
    indexes = np.arange(len(actual))
    if len(indexes) > MAX_POINTS:
        indexes = np.random.default_rng(seed).choice(indexes, MAX_POINTS, replace=False)
    return {"actual": actual[indexes].tolist(), "predicted": predicted[indexes].tolist()}


def classification_evaluation(
    actual: np.ndarray, predicted: np.ndarray, probabilities: np.ndarray, classes: list[str]
) -> dict[str, Any]:
    """Return the confusion matrix and ROC curves."""
    labels = np.arange(len(classes))
    # With two classes one curve tells everything: the one of the second class.
    curve_classes = [1] if len(classes) == 2 else list(labels[:MAX_ROC_CLASSES])
    curves = []
    for number in curve_classes:
        is_class = actual == number
        if not is_class.any() or is_class.all():
            continue
        false_rate, true_rate, _ = roc_curve(is_class, probabilities[:, number])
        step = np.unique(
            np.linspace(0, len(false_rate) - 1, min(MAX_CURVE_POINTS, len(false_rate))).astype(int)
        )
        curves.append(
            {
                "label": classes[number],
                "fpr": false_rate[step].round(4).tolist(),
                "tpr": true_rate[step].round(4).tolist(),
                "auc": float(roc_auc_score(is_class, probabilities[:, number])),
            }
        )
    return {
        "classes": classes,
        "confusion": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "roc": curves,
    }
