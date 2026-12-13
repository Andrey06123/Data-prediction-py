"""Project configuration. Importing the Celery app here registers shared tasks."""

from .celery import app as celery_app

__all__ = ("celery_app",)
