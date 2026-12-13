"""Celery tasks of the ml app."""

from celery import shared_task

from apps.core.jobs import run_job

from .models import TrainingJob
from .services import run_training


@shared_task
def train_models_task(job_id: int) -> None:
    """Train and compare the models of one job."""
    run_job(TrainingJob, job_id, run_training)
