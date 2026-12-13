"""Create a demo user with sample datasets, trained models and a forecast."""

from argparse import ArgumentParser
from typing import Any

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.models import AbstractBaseUser
from django.core.files import File
from django.core.management.base import BaseCommand, CommandError

from apps.core.jobs import run_job
from apps.core.models import BackgroundJob
from apps.datasets.models import Dataset
from apps.datasets.services import create_dataset, profile_dataset
from apps.forecasting.models import Forecast
from apps.forecasting.services import run_forecast
from apps.ml.models import TrainingJob
from apps.ml.services import (
    create_training_job,
    run_training,
    suggest_features,
    suggest_problem_type,
)

USERNAME = "demo"
DEFAULT_PASSWORD = "demo-predictlab"
SAMPLE_DIR = settings.BASE_DIR / "sample_data"


class Command(BaseCommand):
    """``python manage.py seed_demo``"""

    help = "Create a demo user, upload the sample datasets and train example models."

    def add_arguments(self, parser: ArgumentParser) -> None:
        """Define the command-line options."""
        parser.add_argument(
            "--reset", action="store_true", help="Delete the demo user's data first."
        )

    def handle(self, *args: Any, **options: Any) -> None:
        """Run every step here instead of in the worker, so the command works without Redis."""
        if not settings.DEBUG and settings.DEMO_PASSWORD == DEFAULT_PASSWORD:
            raise CommandError("Set DEMO_PASSWORD to a private value before seeding production.")
        user = self._demo_user()
        if options["reset"]:
            Dataset.objects.filter(owner=user).delete()

        for filename, name, target in (
            ("house_prices.csv", "House prices", "price"),
            ("customer_churn.csv", "Customer churn", "churned"),
        ):
            dataset = self._dataset(user, filename, name)
            if not dataset.training_jobs.exists():
                self._train(user, dataset, target)

        sales = self._dataset(user, "monthly_sales.csv", "Monthly sales")
        if not sales.forecasts.exists():
            self.stdout.write("Forecasting monthly sales ...")
            forecast = Forecast.objects.create(
                owner=user, dataset=sales, date_column="month", value_column="sales", horizon=12
            )
            run_job(Forecast, forecast.pk, run_forecast)
            self._check(forecast)

        self.stdout.write(
            self.style.SUCCESS(f"Done. Log in as “{USERNAME}” with the DEMO_PASSWORD setting.")
        )

    def _demo_user(self) -> AbstractBaseUser:
        """Create the demo user, or reset its password."""
        user, _ = get_user_model().objects.get_or_create(
            username=USERNAME, defaults={"email": "demo@example.com"}
        )
        user.set_password(settings.DEMO_PASSWORD)
        user.save(update_fields=["password"])
        return user

    def _dataset(self, user: AbstractBaseUser, filename: str, name: str) -> Dataset:
        """Upload a sample file unless it is already there."""
        existing = Dataset.objects.filter(owner=user, name=name).first()
        if existing and existing.is_completed:
            self.stdout.write(f"{name} already exists.")
            return existing
        self.stdout.write(f"Uploading {filename} ...")
        with (SAMPLE_DIR / filename).open("rb") as handle:
            dataset = create_dataset(user, name, File(handle, name=filename))
        run_job(Dataset, dataset.pk, profile_dataset)
        self._check(dataset)
        return dataset

    def _train(self, user: AbstractBaseUser, dataset: Dataset, target: str) -> None:
        """Train all algorithms on one dataset."""
        self.stdout.write(f"Training models that predict {target} ...")
        job = create_training_job(
            user,
            dataset,
            target=target,
            features=suggest_features(dataset, target),
            problem_type=suggest_problem_type(dataset.columns.get(name=target)),
        )
        run_job(TrainingJob, job.pk, run_training)
        self._check(job)
        self.stdout.write(f"Best model: {job.best_model.algorithm}")

    def _check(self, job: BackgroundJob) -> None:
        """Stop with the stored message when a step failed."""
        job.refresh_from_db()
        if job.is_failed:
            raise CommandError(f"{job}: {job.error_message}")
