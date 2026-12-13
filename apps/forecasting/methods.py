"""Forecasting methods. Each returns values with a 95% interval."""

import logging
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .models import ForecastMethod

logger = logging.getLogger(__name__)

Z_95 = 1.96
SIMULATIONS = 500
SARIMA_MAX_POINTS = 500
SARIMA_MAX_PERIOD = 24
SARIMA_ORDERS = [(0, 1, 1), (1, 1, 1), (2, 1, 1)]
SARIMA_SEASONAL_ORDERS = [(0, 1, 1), (1, 1, 0)]


class MethodError(Exception):
    """A method could not produce usable values for this series."""


@dataclass(frozen=True)
class Projection:
    """Forecast values and their interval."""

    mean: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def _has_seasons(history: pd.Series, period: int) -> bool:
    """A seasonal pattern needs at least two full cycles to be learned."""
    return period > 1 and len(history) >= 2 * period


def naive(history: pd.Series, horizon: int, period: int, seed: int) -> Projection:
    """Repeat the last season, or the last value when there are no seasons."""
    values = history.to_numpy(dtype=float)
    lag = period if _has_seasons(history, period) else 1
    steps = np.arange(horizon)
    mean = values[len(values) - lag + steps % lag]
    # The error of a random walk grows with the number of repeated cycles.
    spread = np.std(values[lag:] - values[:-lag]) * np.sqrt(steps // lag + 1)
    return Projection(mean, mean - Z_95 * spread, mean + Z_95 * spread)


def holt_winters(history: pd.Series, horizon: int, period: int, seed: int) -> Projection:
    """Exponential smoothing with a damped trend and, when possible, seasons."""
    seasonal = None
    if _has_seasons(history, period):
        seasonal = "mul" if history.min() > 0 else "add"
    fit = ExponentialSmoothing(
        history,
        trend="add",
        damped_trend=True,
        seasonal=seasonal,
        seasonal_periods=period if seasonal else None,
        initialization_method="estimated",
    ).fit()
    paths = np.asarray(
        fit.simulate(
            horizon, anchor="end", repetitions=SIMULATIONS, error="add", random_state=seed
        )
    )
    lower, upper = np.quantile(paths, [0.025, 0.975], axis=1)
    return Projection(np.asarray(fit.forecast(horizon)), lower, upper)


def sarima(history: pd.Series, horizon: int, period: int, seed: int) -> Projection:
    """SARIMA with the order that has the lowest AIC among a few common ones."""
    recent = history.iloc[-SARIMA_MAX_POINTS:]
    seasonal_orders = [(0, 0, 0, 0)]
    if period <= SARIMA_MAX_PERIOD and _has_seasons(recent, period):
        seasonal_orders = [(*order, period) for order in SARIMA_SEASONAL_ORDERS]
    best = None
    for order, seasonal_order in product(SARIMA_ORDERS, seasonal_orders):
        try:
            fit = SARIMAX(
                recent,
                order=order,
                seasonal_order=seasonal_order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
        except (ValueError, np.linalg.LinAlgError):
            logger.debug("SARIMA%s%s could not be fitted", order, seasonal_order)
            continue
        if np.isfinite(fit.aic) and (best is None or fit.aic < best.aic):
            best = fit
    if best is None:
        raise MethodError("no SARIMA order could be fitted")
    projection = best.get_forecast(horizon)
    interval = np.asarray(projection.conf_int(alpha=0.05))
    return Projection(np.asarray(projection.predicted_mean), interval[:, 0], interval[:, 1])


METHODS: dict[str, Callable[[pd.Series, int, int, int], Projection]] = {
    ForecastMethod.HOLT_WINTERS.value: holt_winters,
    ForecastMethod.SARIMA.value: sarima,
    ForecastMethod.NAIVE.value: naive,
}


def project(method: str, history: pd.Series, horizon: int, period: int, seed: int) -> Projection:
    """Run one method and raise ``MethodError`` when its values are unusable."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            projection = METHODS[method](history, horizon, period, seed)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        raise MethodError(str(error)) from error
    if not np.isfinite(projection.mean).all():
        raise MethodError("the forecast contains values that are not numbers")
    return projection
