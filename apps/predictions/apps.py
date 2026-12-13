"""App configuration."""

from django.apps import AppConfig


class PredictionsConfig(AppConfig):
    """Configuration of the predictions app."""

    name = "apps.predictions"
    verbose_name = "Predictions"

    def ready(self) -> None:
        """Connect signal handlers."""
        from . import signals  # noqa: F401
