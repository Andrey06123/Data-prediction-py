"""Shared fixtures."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from django.conf import settings as django_settings
from django.contrib.auth.models import User
from django.test import Client

from apps.core.jobs import run_job
from apps.datasets.models import Dataset
from apps.datasets.services import profile_dataset
from apps.forecasting.models import Forecast
from apps.forecasting.services import run_forecast
from apps.ml import registry
from apps.ml.models import TrainedModel, TrainingJob
from apps.ml.services import (
    create_training_job,
    run_training,
    suggest_features,
    suggest_problem_type,
)

from .factories import DatasetFactory, UserFactory

SAMPLE_DIR: Path = django_settings.BASE_DIR / "sample_data"


@pytest.fixture(autouse=True)
def private_media(settings, tmp_path: Path) -> None:
    """Give every test its own media folder."""
    settings.MEDIA_ROOT = tmp_path / "media"


@pytest.fixture
def user(db) -> User:
    """The user who owns the test data."""
    return UserFactory()


@pytest.fixture
def stranger_client(db) -> Client:
    """A client logged in as somebody else."""
    client = Client()
    client.force_login(UserFactory())
    return client


@pytest.fixture
def owner_client(user: User) -> Client:
    """A client logged in as the owner."""
    client = Client()
    client.force_login(user)
    return client


@pytest.fixture
def fast_algorithms(monkeypatch: pytest.MonkeyPatch) -> None:
    """Train only the first two algorithms, which keeps view tests quick."""
    monkeypatch.setattr(registry, "REGRESSION", registry.REGRESSION[:2])
    monkeypatch.setattr(registry, "CLASSIFICATION", [registry.CLASSIFICATION[0]])


@pytest.fixture
def houses() -> pd.DataFrame:
    """The house price sample."""
    return pd.read_csv(SAMPLE_DIR / "house_prices.csv")


@pytest.fixture
def churn() -> pd.DataFrame:
    """The customer churn sample."""
    return pd.read_csv(SAMPLE_DIR / "customer_churn.csv")


@pytest.fixture
def sales() -> pd.DataFrame:
    """The monthly sales sample."""
    return pd.read_csv(SAMPLE_DIR / "monthly_sales.csv")


@pytest.fixture
def make_dataset(user: User) -> Callable[[pd.DataFrame], Dataset]:
    """Return a function that uploads and profiles a frame."""

    def make(frame: pd.DataFrame) -> Dataset:
        dataset = DatasetFactory(owner=user, file__data=frame.to_csv(index=False).encode())
        run_job(Dataset, dataset.pk, profile_dataset)
        dataset.refresh_from_db()
        assert dataset.is_completed, dataset.error_message
        return dataset

    return make


def train(dataset: Dataset, target: str) -> TrainingJob:
    """Run a training job with the suggested settings."""
    job = create_training_job(
        dataset.owner,
        dataset,
        target=target,
        features=suggest_features(dataset, target),
        problem_type=suggest_problem_type(dataset.columns.get(name=target)),
    )
    run_job(TrainingJob, job.pk, run_training)
    job.refresh_from_db()
    assert job.is_completed, job.error_message
    return job


@pytest.fixture
def house_model(make_dataset, houses: pd.DataFrame, fast_algorithms) -> TrainedModel:
    """The best regression model of a quick training job."""
    return train(make_dataset(houses.head(200)), "price").best_model


@pytest.fixture
def churn_model(make_dataset, churn: pd.DataFrame, fast_algorithms) -> TrainedModel:
    """The best classification model of a quick training job."""
    return train(make_dataset(churn.head(400)), "churned").best_model


@pytest.fixture
def sales_forecast(make_dataset, sales: pd.DataFrame) -> Forecast:
    """A finished forecast with the fastest method."""
    dataset = make_dataset(sales)
    forecast = Forecast.objects.create(
        owner=dataset.owner,
        dataset=dataset,
        date_column="month",
        value_column="sales",
        horizon=6,
        method="naive",
    )
    run_job(Forecast, forecast.pk, run_forecast)
    forecast.refresh_from_db()
    assert forecast.is_completed, forecast.error_message
    return forecast
