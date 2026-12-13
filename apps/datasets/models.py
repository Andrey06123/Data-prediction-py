"""Uploaded datasets and the profile of their columns."""

from django.conf import settings
from django.db import models
from django.urls import reverse

from apps.core.files import private_path
from apps.core.models import BackgroundJob


def original_path(instance: "Dataset", filename: str) -> str:
    """Storage path of the file as uploaded."""
    return private_path("datasets", instance.owner_id, filename)


def parquet_path(instance: "Dataset", filename: str) -> str:
    """Storage path of the cleaned copy that the app works with."""
    return private_path("parquet", instance.owner_id, filename)


class Dataset(BackgroundJob):
    """A table uploaded by a user. ``status`` tracks the profiling job."""

    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="datasets"
    )
    name = models.CharField(max_length=150)
    file = models.FileField(upload_to=original_path, max_length=255)
    parquet_file = models.FileField(upload_to=parquet_path, max_length=255, blank=True)
    row_count = models.PositiveIntegerField(default=0)
    column_count = models.PositiveIntegerField(default=0)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return self.name

    def get_absolute_url(self) -> str:
        """URL of the dataset page."""
        return reverse("datasets:detail", args=[self.pk])


class ColumnProfile(models.Model):
    """Type and quality information about one column."""

    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE, related_name="columns")
    name = models.CharField(max_length=200)
    position = models.PositiveIntegerField()
    dtype = models.CharField(max_length=50)
    null_count = models.PositiveIntegerField(default=0)
    unique_count = models.PositiveIntegerField(default=0)
    is_numeric = models.BooleanField(default=False)
    is_categorical = models.BooleanField(default=False)
    is_datetime = models.BooleanField(default=False)
    is_id_like = models.BooleanField(default=False)

    class Meta:
        ordering = ["position"]
        constraints = [
            models.UniqueConstraint(fields=["dataset", "name"], name="unique_column_per_dataset"),
        ]

    def __str__(self) -> str:
        return self.name

    @property
    def kind(self) -> str:
        """Human-readable column type."""
        if self.is_numeric:
            return "Number"
        return "Date" if self.is_datetime else "Category"

    @property
    def is_constant(self) -> bool:
        """Whether the column holds at most one distinct value."""
        return self.unique_count <= 1
