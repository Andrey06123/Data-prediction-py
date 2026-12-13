"""Shared helpers, background jobs, migrations and the demo command."""

import json

import numpy as np
import pandas as pd
import pytest
from django.contrib.auth.models import User
from django.core.management import CommandError, call_command
from kombu.exceptions import OperationalError

from apps.core import jobs
from apps.core.exceptions import UserFacingError
from apps.core.formatting import format_number
from apps.core.models import JobStatus
from apps.core.serialization import json_safe
from apps.datasets.models import Dataset
from apps.datasets.tasks import profile_dataset_task
from apps.forecasting.models import Forecast
from apps.ml.models import TrainingJob

from .factories import DatasetFactory


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12400.4, "12,400"),
        (3, "3"),
        (3.14159, "3.14"),
        (0.01234567, "0.01235"),
        (None, "–"),
        (float("nan"), "–"),
        ("yes", "yes"),
    ],
)
def test_format_number(value, expected):
    assert format_number(value) == expected


def test_json_safe_removes_numpy_types_and_nan():
    value = {
        "a": np.int64(1),
        "b": [np.float64("nan"), np.float64(1.5)],
        "c": pd.Timestamp("2024-01-02"),
        "d": np.array([1.0, np.inf]),
    }
    assert json_safe(value) == {
        "a": 1,
        "b": [None, 1.5],
        "c": "2024-01-02T00:00:00",
        "d": [1.0, None],
    }
    json.dumps(json_safe(value), allow_nan=False)


@pytest.mark.django_db
def test_migrations_match_the_models():
    call_command("makemigrations", check=True, dry_run=True, verbosity=0)


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (UserFacingError("Please fix the file."), "Please fix the file."),
        (RuntimeError("secret detail"), jobs.GENERIC_FAILURE),
    ],
)
def test_failed_jobs_store_a_safe_message(user, error, message):
    dataset = DatasetFactory(owner=user)

    def work(job):
        raise error

    jobs.run_job(Dataset, dataset.pk, work)
    dataset.refresh_from_db()
    assert dataset.is_failed
    assert dataset.error_message == message
    assert dataset.finished_at is not None


def test_a_job_runs_only_once(user):
    dataset = DatasetFactory(owner=user)
    calls = []
    jobs.run_job(Dataset, dataset.pk, calls.append)
    jobs.run_job(Dataset, dataset.pk, calls.append)
    assert len(calls) == 1


def test_unreachable_broker_marks_the_job_as_failed(user, monkeypatch):
    def refuse(*args):
        raise OperationalError("connection refused")

    monkeypatch.setattr(profile_dataset_task, "delay", refuse)
    dataset = DatasetFactory(owner=user)
    jobs.enqueue(profile_dataset_task, dataset)
    assert dataset.status == JobStatus.FAILED
    assert dataset.error_message == jobs.QUEUE_FAILURE


def test_deleting_a_dataset_removes_its_files(
    house_model, django_capture_on_commit_callbacks, settings
):
    assert any(path.is_file() for path in settings.MEDIA_ROOT.rglob("*"))
    with django_capture_on_commit_callbacks(execute=True):
        house_model.job.dataset.delete()
    assert not any(path.is_file() for path in settings.MEDIA_ROOT.rglob("*"))


def test_seed_demo_is_repeatable(db, settings, fast_algorithms):
    settings.DEMO_PASSWORD = "private-demo-password"
    call_command("seed_demo", verbosity=0)
    call_command("seed_demo", verbosity=0)
    demo = User.objects.get(username="demo")
    assert demo.check_password("private-demo-password")
    assert Dataset.objects.filter(owner=demo, status=JobStatus.COMPLETED).count() == 3
    assert TrainingJob.objects.filter(owner=demo, status=JobStatus.COMPLETED).count() == 2
    assert Forecast.objects.get(owner=demo).is_completed


def test_seed_demo_refuses_the_public_password_outside_debug(db):
    with pytest.raises(CommandError, match="DEMO_PASSWORD"):
        call_command("seed_demo")
