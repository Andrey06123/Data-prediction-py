"""Time-series forecasts."""

from django.conf import settings
from django.core.validators import MaxValueValidator, MinValueValidator
from django.db import models
from django.urls import reverse

from apps.core.models import BackgroundJob

MAX_HORIZON = 120


class ForecastMethod(models.TextChoices):
    """Available methods. ``AUTO`` is replaced by the winner when the job ends."""

    AUTO = "auto", "Automatic (best on recent history)"
    HOLT_WINTERS = "holt_winters", "Holt-Winters"
    SARIMA = "sarima", "SARIMA"
    NAIVE = "naive", "Naive baseline"


class Forecast(BackgroundJob):
    """A forecast of one value column over time."""

    dataset = models.ForeignKey(
        "datasets.Dataset", on_delete=models.CASCADE, related_name="forecasts"
    )
    owner = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="forecasts"
    )
    date_column = models.CharField(max_length=200)
    value_column = models.CharField(max_length=200)
    horizon = models.PositiveIntegerField(
        default=12, validators=[MinValueValidator(1), MaxValueValidator(MAX_HORIZON)]
    )
    method = models.CharField(
        max_length=20, choices=ForecastMethod.choices, default=ForecastMethod.AUTO
    )
    result = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at", "-pk"]

    def __str__(self) -> str:
        return f"{self.value_column} from {self.dataset.name}"

    def get_absolute_url(self) -> str:
        """URL of the result page."""
        return reverse("forecasting:detail", args=[self.pk])
