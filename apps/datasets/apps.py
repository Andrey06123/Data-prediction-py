"""App configuration."""

from django.apps import AppConfig


class DatasetsConfig(AppConfig):
    """Configuration of the datasets app."""

    name = "apps.datasets"
    verbose_name = "Datasets"

    def ready(self) -> None:
        """Connect signal handlers."""
        from . import signals  # noqa: F401
