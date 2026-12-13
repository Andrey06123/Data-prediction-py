"""App configuration."""

from django.apps import AppConfig


class MlConfig(AppConfig):
    """Configuration of the ml app."""

    name = "apps.ml"
    verbose_name = "Machine learning"

    def ready(self) -> None:
        """Connect signal handlers."""
        from . import signals  # noqa: F401
