"""Running and evaluating forecasts."""

import csv
import io
import logging
from typing import Any

import numpy as np
import pandas as pd
from django.conf import settings

from apps.core.exceptions import UserFacingError
from apps.core.serialization import json_safe
from apps.datasets.services import load_frame

from .methods import METHODS, MethodError, Projection, project
from .models import Forecast, ForecastMethod
from .series import prepare_series

logger = logging.getLogger(__name__)

MIN_HOLDOUT = 3


def forecast_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | None]:
    """Return MAE and MAPE. MAPE ignores zeros and is ``None`` when all values are zero."""
    errors = np.abs(actual - predicted)
    nonzero = actual != 0
    mape = float(np.mean(errors[nonzero] / np.abs(actual[nonzero]))) if nonzero.any() else None
    return {"mae": float(errors.mean()), "mape": mape}


def compute_forecast(
    frame: pd.DataFrame,
    *,
    date_column: str,
    value_column: str,
    horizon: int,
    method: str = ForecastMethod.AUTO,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare the methods on the latest part of the history, then forecast.

    The holdout decides the winner. The winner is then fitted again on the whole
    history, so that the forecast also uses the most recent values.
    """
    absent = [name for name in (date_column, value_column) if name not in frame.columns]
    if absent:
        raise UserFacingError(f"These columns are missing from the dataset: {', '.join(absent)}.")
    series = prepare_series(frame, date_column, value_column)
    values = series.values
    if horizon > len(values):
        raise UserFacingError(
            f"The history has {len(values)} periods, so at most {len(values)} can be forecast."
        )

    holdout = min(max(horizon, MIN_HOLDOUT), len(values) // 4)
    history, recent = values.iloc[:-holdout], values.iloc[-holdout:]
    notes = list(series.notes)
    metrics: dict[str, dict[str, float | None]] = {}
    predictions: dict[str, list[float]] = {}
    for name in METHODS:
        try:
            mean = project(name, history, holdout, series.period, seed).mean
        except MethodError as error:
            logger.warning("%s failed on the holdout: %s", name, error)
            notes.append(f"{ForecastMethod(name).label} could not be used with this data.")
            continue
        metrics[name] = forecast_metrics(recent.to_numpy(), mean)
        predictions[name] = mean.tolist()

    ranking = sorted(metrics, key=lambda name: metrics[name]["mae"])
    chosen, final = _final_projection(
        ranking if method == ForecastMethod.AUTO else [str(method)],
        values,
        horizon,
        series.period,
        seed,
    )
    future = pd.date_range(values.index[-1], periods=horizon + 1, freq=values.index.freq)[1:]
    return json_safe(
        {
            "method": chosen,
            "best_method": ranking[0] if ranking else None,
            "unit": series.unit,
            "season_length": series.period,
            "notes": notes,
            "metrics": metrics,
            "history": {"dates": _labels(values.index), "values": values.to_numpy()},
            "holdout": {
                "dates": _labels(recent.index),
                "actual": recent.to_numpy(),
                "predictions": predictions,
            },
            "forecast": {
                "dates": _labels(future),
                "values": final.mean,
                "lower": final.lower,
                "upper": final.upper,
            },
        }
    )


def _final_projection(
    candidates: list[str], values: pd.Series, horizon: int, period: int, seed: int
) -> tuple[str, Projection]:
    """Use the first candidate that works on the full history."""
    for name in candidates:
        try:
            return name, project(name, values, horizon, period, seed)
        except MethodError as error:
            logger.warning("%s failed on the full history: %s", name, error)
    raise UserFacingError("This method could not be used with this data. Try another one.")


def _labels(index: pd.DatetimeIndex) -> list[str]:
    """Format dates, with the time of day only when it carries information."""
    has_time = bool((index != index.normalize()).any())
    return list(index.strftime("%Y-%m-%d %H:%M" if has_time else "%Y-%m-%d"))


def run_forecast(forecast: Forecast) -> None:
    """Compute a forecast and store its result."""
    forecast.result = compute_forecast(
        load_frame(forecast.dataset),
        date_column=forecast.date_column,
        value_column=forecast.value_column,
        horizon=forecast.horizon,
        method=forecast.method,
        seed=settings.ML_RANDOM_SEED,
    )
    forecast.method = forecast.result["method"]
    forecast.save(update_fields=["result", "method"])


def forecast_rows(forecast: Forecast) -> list[tuple[str, float, float | None, float | None]]:
    """Return date, value and interval of every forecast period."""
    data = forecast.result.get("forecast", {})
    return list(
        zip(
            data.get("dates", []),
            data.get("values", []),
            data.get("lower", []),
            data.get("upper", []),
            strict=True,
        )
    )


def forecast_csv(forecast: Forecast) -> str:
    """Return the forecast as CSV text."""
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow([forecast.date_column, "forecast", "lower_95", "upper_95"])
    writer.writerows(forecast_rows(forecast))
    return buffer.getvalue()
