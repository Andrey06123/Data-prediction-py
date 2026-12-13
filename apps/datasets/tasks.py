"""Celery tasks of the datasets app."""

from celery import shared_task

from apps.core.jobs import run_job

from .models import Dataset
from .services import profile_dataset


@shared_task
def profile_dataset_task(dataset_id: int) -> None:
    """Profile a newly uploaded dataset."""
    run_job(Dataset, dataset_id, profile_dataset)
