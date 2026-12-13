"""Metric calculations."""

import numpy as np
import pytest

from apps.ml.metrics import (
    classification_evaluation,
    classification_metrics,
    regression_evaluation,
    regression_metrics,
)


def test_regression_metrics():
    metrics = regression_metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 6.0]))
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(3**0.5)
    assert metrics["r2"] == pytest.approx(1 - 9 / 2)


def test_binary_classification_metrics():
    actual = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])
    metrics = classification_metrics(actual, np.array([0, 1, 1, 1]), probabilities)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert metrics["recall"] == pytest.approx(0.75)
    assert metrics["f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert metrics["roc_auc"] == pytest.approx(1.0)


def test_roc_auc_is_none_when_undefined():
    actual = np.array([1, 1])
    metrics = classification_metrics(actual, actual, np.array([[0.1, 0.9], [0.2, 0.8]]))
    assert metrics["roc_auc"] is None


def test_classification_evaluation():
    actual = np.array([0, 0, 1, 1])
    probabilities = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7], [0.2, 0.8]])
    data = classification_evaluation(actual, np.array([0, 1, 1, 1]), probabilities, ["no", "yes"])
    assert data["confusion"] == [[1, 1], [0, 2]]
    assert [curve["label"] for curve in data["roc"]] == ["yes"]


def test_regression_evaluation_limits_points():
    values = np.arange(5000, dtype=float)
    data = regression_evaluation(values, values, seed=1)
    assert len(data["actual"]) == 1000
    assert data["actual"] == data["predicted"]
