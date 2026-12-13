"""Celery tasks of the predictions app."""

from celery import shared_task

from apps.core.jobs import run_job

from .models import BatchPrediction
from .services import run_batch


@shared_task
def predict_batch_task(batch_id: int) -> None:
    """Predict all rows of an uploaded file."""
    run_job(BatchPrediction, batch_id, run_batch)
