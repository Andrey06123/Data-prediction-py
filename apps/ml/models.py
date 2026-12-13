"""Training jobs and the models they produce."""

from typing import Any

from django.conf import settings
from django.db import models
from django.urls import reverse

from apps.core.files import private_path
from apps.core.models import BackgroundJob


class ProblemType(models.TextChoices):
    """What kind of value is predicted."""

    REGRESSION = "regression", "Regression (predict a number)"
    CLASSIFICATION = "classification", "Classification (predict a category)"


def model_path(instance: "TrainedModel", filename: str) -> str:
    """Storage path of a fitted pipeline."""
    return private_path("models", instance.job.owner_id, filename)


class TrainingJob(BackgroundJob):
    """One run that trains and compares several algorithms."""

    dataset = models.ForeignKey(
        "datasets.Dataset", on_delete=models.CASCADE, related_name="training_jobs"
    )
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="training_jobs"
    )
    target_column = models.CharField(max_length=200)
    feature_columns = models.JSONField(default=list)
    problem_type = models.CharField(max_length=20, choices=ProblemType.choices)
    test_size = models.FloatField(default=0.2)
    random_seed = models.PositiveBigIntegerField(default=42)
    tune_hyperparameters = models.BooleanField(default=False)
    # A list, not an object: PostgreSQL does not keep the key order of JSON objects.
    feature_schema = models.JSONField(default=list, blank=True)
    train_rows = models.PositiveIntegerField(default=0)
    test_rows = models.PositiveIntegerField(default=0)
    notes = models.JSONField(default=list, blank=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return f"{self.target_column} from {self.dataset.name}"

    def get_absolute_url(self) -> str:
        """URL of the status and results page."""
        return reverse("ml:job", args=[self.pk])

    @property
    def is_regression(self) -> bool:
        """Whether the job predicts a number."""
        return self.problem_type == ProblemType.REGRESSION

    @property
    def best_model(self) -> "TrainedModel | None":
        """The winner of the comparison, if it still exists."""
        return self.models.filter(is_best=True).first()


class TrainedModel(models.Model):
    """A fitted pipeline with its evaluation on the test rows."""

    job = models.ForeignKey(TrainingJob, on_delete=models.CASCADE, related_name="models")
    name = models.CharField(max_length=150)
    algorithm = models.CharField(max_length=100)
    metrics = models.JSONField(default=dict)
    evaluation = models.JSONField(default=dict, blank=True)
    is_best = models.BooleanField(default=False)
    is_active = models.BooleanField(default=False)
    model_file = models.FileField(upload_to=model_path, max_length=255)
    feature_importance = models.JSONField(default=list, blank=True)
    training_seconds = models.FloatField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return self.name

    def get_absolute_url(self) -> str:
        """URL of the model page."""
        return reverse("ml:model", args=[self.pk])

    @property
    def schema(self) -> list[dict[str, Any]]:
        """Input columns that the model expects."""
        return self.job.feature_schema
