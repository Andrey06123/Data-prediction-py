"""Single predictions and predictions for whole files."""

from typing import Any

from django.conf import settings
from django.db import models
from django.urls import reverse

from apps.core.files import private_path
from apps.core.models import BackgroundJob


def batch_path(instance: "BatchPrediction", filename: str) -> str:
    """Storage path of batch input and output files."""
    return private_path("batches", instance.owner_id, filename)


class Prediction(models.Model):
    """One row entered by hand and what the model predicted."""

    trained_model = models.ForeignKey(
        "ml.TrainedModel", on_delete=models.CASCADE, related_name="predictions"
    )
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="predictions"
    )
    input_data = models.JSONField(default=dict)
    output = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return f"{self.trained_model.job.target_column}: {self.value}"

    def get_absolute_url(self) -> str:
        """URL of the result page."""
        return reverse("predictions:detail", args=[self.pk])

    @property
    def value(self) -> Any:
        """The predicted number or class."""
        return self.output.get("prediction")

    @property
    def input_items(self) -> list[tuple[str, Any]]:
        """Input values in the column order of the training data."""
        return [
            (spec["name"], self.input_data.get(spec["name"]))
            for spec in self.trained_model.schema
        ]


class BatchPrediction(BackgroundJob):
    """Predictions for every row of an uploaded CSV file."""

    trained_model = models.ForeignKey(
        "ml.TrainedModel", on_delete=models.CASCADE, related_name="batch_predictions"
    )
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="batch_predictions"
    )
    original_name = models.CharField(max_length=255, blank=True, default="")
    input_file = models.FileField(upload_to=batch_path, max_length=255)
    output_file = models.FileField(upload_to=batch_path, max_length=255, blank=True)
    row_count = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return self.original_name or f"Batch {self.pk}"

    def get_absolute_url(self) -> str:
        """URL of the status page."""
        return reverse("predictions:batch_detail", args=[self.pk])
