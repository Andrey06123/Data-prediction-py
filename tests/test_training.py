"""Training on the sample data."""

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from apps.core.exceptions import UserFacingError
from apps.core.jobs import run_job
from apps.datasets.io import clean_frame
from apps.ml import registry
from apps.ml.models import TrainedModel, TrainingJob
from apps.ml.registry import Algorithm, algorithms_for
from apps.ml.services import activate_model, create_training_job, run_training, suggest_features
from apps.ml.summary import describe_model, model_card
from apps.ml.training import fit_algorithm, split_data

from .conftest import train

HOUSE_FEATURES = ["area_sqm", "bedrooms", "location", "year_built", "listed_date"]


def split(frame: pd.DataFrame, **overrides):
    options = {
        "target": "price",
        "features": HOUSE_FEATURES,
        "problem_type": "regression",
        "test_size": 0.2,
        "seed": 42,
        "max_rows": 50_000,
    }
    return split_data(clean_frame(frame), **{**options, **overrides})


def fit(algorithm: Algorithm, data, problem_type: str = "regression", tune: bool = False):
    return fit_algorithm(
        algorithm, data, problem_type=problem_type, seed=42, tune=tune, n_jobs=1
    )


def test_split_sizes_and_reproducibility(houses):
    first, second = split(houses), split(houses)
    assert (len(first.x_train), len(first.x_test)) == (640, 160)
    assert not set(first.x_train.index) & set(first.x_test.index)
    pd.testing.assert_frame_equal(first.x_test, second.x_test)
    assert not first.x_test.index.equals(split(houses, seed=7).x_test.index)


def test_schema_uses_training_rows_only(houses):
    data = split(houses)
    area = next(spec for spec in data.schema if spec["name"] == "area_sqm")
    assert area["maximum"] == data.x_train["area_sqm"].max()


def test_classification_split_is_stratified(churn):
    data = split(churn, target="churned", features=["contract"], problem_type="classification")
    assert data.classes == ["no", "yes"]
    assert data.y_train.mean() == pytest.approx(data.y_test.mean(), abs=0.01)


def test_rare_classes_are_left_out_with_a_note(churn):
    churn.loc[:2, "churned"] = "maybe"
    data = split(churn, target="churned", features=["contract"], problem_type="classification")
    assert data.classes == ["no", "yes"]
    assert "maybe" in data.notes[0]


def test_row_limit_is_noted(houses):
    data = split(houses, max_rows=100)
    assert len(data.x_train) + len(data.x_test) == 100
    assert "random sample" in data.notes[0]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"target": "location"}, "not a number"),
        ({"target": "missing_column"}, "missing from the dataset"),
        ({"target": "house_id", "problem_type": "classification"}, "at least two different"),
    ],
)
def test_unsuitable_targets_are_rejected(houses, overrides, message):
    with pytest.raises(UserFacingError, match=message):
        split(houses, **overrides)


def test_too_few_rows_are_rejected(houses):
    with pytest.raises(UserFacingError, match="At least 30"):
        split(houses.head(20))


@pytest.mark.parametrize("algorithm", algorithms_for("regression"), ids=lambda item: item.label)
def test_every_regression_algorithm_learns(houses, algorithm):
    fitted = fit(algorithm, split(houses))
    assert fitted.metrics["r2"] > 0.8
    assert fitted.metrics["cv_mean"] > 0
    assert fitted.importance[0]["feature"] in {"area_sqm", "location"}
    assert sum(item["importance"] for item in fitted.importance) == pytest.approx(1)


@pytest.mark.parametrize(
    "algorithm", algorithms_for("classification"), ids=lambda item: item.label
)
def test_every_classification_algorithm_learns(churn, algorithm):
    features = ["contract", "support_calls", "late_payments", "tenure_months", "payment_method"]
    data = split(churn, target="churned", features=features, problem_type="classification")
    fitted = fit(algorithm, data, "classification")
    assert fitted.metrics["roc_auc"] > 0.7
    assert np.array(fitted.evaluation["confusion"]).sum() == len(data.x_test)


def test_three_classes(houses):
    data = split(
        houses,
        target="property_type",
        features=["area_sqm", "location"],
        problem_type="classification",
    )
    fitted = fit(registry.CLASSIFICATION[0], data, "classification")
    assert len(fitted.evaluation["roc"]) == 3
    assert fitted.metrics["roc_auc"] > 0.7


def test_tuning_stores_the_chosen_parameters(houses):
    ridge = next(item for item in registry.REGRESSION if item.label == "Ridge")
    fitted = fit(ridge, split(houses.head(200)), tune=True)
    assert fitted.metrics["parameters"]["alpha"] in ridge.search_space["alpha"]


def test_job_stores_models_and_marks_the_best(make_dataset, houses, fast_algorithms):
    job = train(make_dataset(houses.head(200)), "price")
    models = list(job.models.all())
    assert len(models) == 2
    best = job.best_model
    assert [model.is_best for model in models].count(True) == 1
    assert best.metrics["cv_mean"] == min(model.metrics["cv_mean"] for model in models)
    assert best.is_active
    assert "house_id" not in job.feature_columns
    bundle = joblib.load(best.model_file.path)
    assert bundle["target"] == "price"
    assert [spec["name"] for spec in bundle["schema"]] == job.feature_columns


def test_one_failing_algorithm_does_not_stop_the_job(
    make_dataset, houses, fast_algorithms, monkeypatch
):
    class Broken(LinearRegression):
        def fit(self, X, y, sample_weight=None):
            raise RuntimeError("boom")

    broken = Algorithm("Broken", lambda seed, jobs: Broken())
    monkeypatch.setattr(registry, "REGRESSION", [broken, registry.REGRESSION[0]])
    job = train(make_dataset(houses.head(100)), "price")
    assert job.models.count() == 1
    assert "Broken could not be trained on this data." in job.notes


def test_failed_job_stores_the_message(make_dataset, houses):
    dataset = make_dataset(houses.head(25))
    job = create_training_job(
        dataset.owner,
        dataset,
        target="price",
        features=["area_sqm"],
        problem_type="regression",
    )
    run_job(TrainingJob, job.pk, run_training)
    job.refresh_from_db()
    assert job.is_failed
    assert "At least 30" in job.error_message


def test_create_job_validates_columns(make_dataset, houses):
    dataset = make_dataset(houses.head(50))
    for features, message in (([], "at least one"), (["price"], "also be"), (["x"], "Unknown")):
        with pytest.raises(UserFacingError, match=message):
            create_training_job(
                dataset.owner,
                dataset,
                target="price",
                features=features,
                problem_type="regression",
            )


def test_suggested_features_skip_target_identifiers_and_constants(make_dataset, houses):
    dataset = make_dataset(houses.head(50).assign(country="Bulgaria"))
    features = suggest_features(dataset, "price")
    assert "area_sqm" in features
    assert not {"price", "house_id", "country"} & set(features)


def test_only_one_model_is_active_per_dataset(house_model):
    other = house_model.job.models.exclude(pk=house_model.pk).get()
    activate_model(other)
    active = TrainedModel.objects.filter(job__dataset=house_model.job.dataset, is_active=True)
    assert list(active) == [other]


def test_summary_and_card(house_model, churn_model):
    text = describe_model(house_model)
    assert text.startswith(f"The best model is {house_model.algorithm}.")
    assert "price predictions are off by" in text
    assert "The most important factor is" in text
    assert "correctly for" in describe_model(churn_model)
    card = model_card(house_model)
    assert "- Target: price" in card
    assert "| area_sqm | numeric |" in card
