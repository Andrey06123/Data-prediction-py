"""Celery tasks of the forecasting app."""

from celery import shared_task

from apps.core.jobs import run_job

from .models import Forecast
from .services import run_forecast


@shared_task
def forecast_task(forecast_id: int) -> None:
    """Compute one forecast."""
    run_job(Forecast, forecast_id, run_forecast)
