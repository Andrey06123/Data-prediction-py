"""Dispatch and bookkeeping of Celery jobs."""

import logging
from collections.abc import Callable
from typing import Any

from celery import Task
from celery.exceptions import SoftTimeLimitExceeded
from django.utils import timezone
from kombu.exceptions import OperationalError

from .exceptions import UserFacingError
from .models import BackgroundJob, JobStatus

logger = logging.getLogger(__name__)

GENERIC_FAILURE = "Something went wrong while processing this job. The details were logged."
TIMEOUT_FAILURE = "The job took too long and was stopped. Try a smaller dataset or fewer columns."
QUEUE_FAILURE = "The background worker could not be reached. Please try again in a moment."


def _finish(job: BackgroundJob, error: str) -> None:
    """Store the outcome. ``update`` is a no-op when the row was deleted meanwhile."""
    type(job).objects.filter(pk=job.pk).update(
        status=JobStatus.FAILED if error else JobStatus.COMPLETED,
        error_message=error,
        finished_at=timezone.now(),
    )


def enqueue(task: Task, job: BackgroundJob) -> None:
    """Queue ``task`` for ``job``, marking the job as failed when the broker is down."""
    try:
        task.delay(job.pk)
    except OperationalError:
        logger.exception("Could not queue %s for %s", task.name, job.pk)
        _finish(job, QUEUE_FAILURE)
    job.refresh_from_db()


def run_job(model: type[BackgroundJob], pk: int, work: Callable[[Any], None]) -> None:
    """Claim a pending job, run ``work`` on it and record success or failure.

    Claiming with a conditional update means a task that the broker delivers
    twice does its work only once.
    """
    claimed = model.objects.filter(pk=pk, status=JobStatus.PENDING).update(
        status=JobStatus.RUNNING, started_at=timezone.now(), error_message=""
    )
    job = model.objects.filter(pk=pk).first() if claimed else None
    if job is None:
        logger.info("%s %s is not pending, skipping", model.__name__, pk)
        return

    error = ""
    try:
        work(job)
    except UserFacingError as problem:
        logger.info("%s %s failed: %s", model.__name__, pk, problem)
        error = str(problem)
    except SoftTimeLimitExceeded:
        logger.warning("%s %s exceeded the time limit", model.__name__, pk)
        error = TIMEOUT_FAILURE
    except Exception:
        logger.exception("%s %s failed unexpectedly", model.__name__, pk)
        error = GENERIC_FAILURE
    _finish(job, error)
