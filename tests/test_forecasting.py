"""Time-series preparation and forecasting."""

import numpy as np
import pandas as pd
import pytest

from apps.core.exceptions import UserFacingError
from apps.forecasting.methods import naive, project
from apps.forecasting.series import describe_frequency, prepare_series
from apps.forecasting.services import compute_forecast, forecast_csv, forecast_metrics


def test_prepare_monthly_series(sales):
    series = prepare_series(sales.sample(frac=1, random_state=1), "month", "sales")
    assert len(series.values) == 48
    assert (series.period, series.unit) == (12, "month")
    assert series.values.index.is_monotonic_increasing


def test_missing_month_is_interpolated(sales):
    series = prepare_series(sales.drop(index=10), "month", "sales")
    assert len(series.values) == 48
    expected = (sales.loc[9, "sales"] + sales.loc[11, "sales"]) / 2
    assert series.values.iloc[10] == pytest.approx(expected)
    assert "1 missing dates" in series.notes[0]


def test_duplicate_dates_are_summed(sales):
    series = prepare_series(pd.concat([sales, sales]), "month", "sales")
    assert series.values.iloc[0] == 2 * sales.loc[0, "sales"]


def test_short_and_irregular_series_are_rejected(sales):
    with pytest.raises(UserFacingError, match="At least 12"):
        prepare_series(sales.head(5), "month", "sales")
    dates = pd.date_range("2020-01-01", periods=15, freq="15D")
    irregular = pd.DataFrame({"month": dates.delete(3).append(dates[[3]] + pd.Timedelta("5D"))})
    irregular["sales"] = 1.0
    with pytest.raises(UserFacingError, match="no regular rhythm"):
        prepare_series(irregular, "month", "sales")


@pytest.mark.parametrize(
    ("frequency", "expected"),
    [
        ("MS", (12, "month")),
        ("ME", (12, "month")),
        ("QS-OCT", (4, "quarter")),
        ("W-SUN", (52, "week")),
        ("D", (7, "day")),
        ("B", (5, "business day")),
        ("h", (24, "hour")),
        ("YS-JAN", (1, "year")),
        ("6h", (4, "6 hours")),
    ],
)
def test_describe_frequency(frequency, expected):
    assert describe_frequency(frequency) == expected


def test_naive_repeats_the_last_season():
    history = pd.Series(np.tile([1.0, 2.0, 3.0], 3))
    projection = naive(history, 5, 3, seed=1)
    assert projection.mean.tolist() == [1, 2, 3, 1, 2]
    assert projection.lower.tolist() == projection.mean.tolist()


@pytest.mark.parametrize("method", ["holt_winters", "sarima"])
def test_methods_beat_the_baseline_on_sample_data(sales, method):
    values = prepare_series(sales, "month", "sales").values
    history, recent = values.iloc[:-12], values.iloc[-12:].to_numpy()
    projection = project(method, history, 12, 12, seed=42)
    baseline = project("naive", history, 12, 12, seed=42)
    assert (projection.lower < projection.mean).all()
    assert (projection.mean < projection.upper).all()
    assert (
        forecast_metrics(recent, projection.mean)["mae"]
        < forecast_metrics(recent, baseline.mean)["mae"]
    )


def test_forecast_metrics_ignore_zeros_in_mape():
    metrics = forecast_metrics(np.array([0.0, 10.0]), np.array([1.0, 12.0]))
    assert metrics == {"mae": pytest.approx(1.5), "mape": pytest.approx(0.2)}
    assert forecast_metrics(np.zeros(2), np.ones(2))["mape"] is None


def test_compute_forecast_picks_the_best_method(sales):
    result = compute_forecast(sales, date_column="month", value_column="sales", horizon=12)
    assert set(result["metrics"]) == {"holt_winters", "sarima", "naive"}
    best = min(result["metrics"], key=lambda name: result["metrics"][name]["mae"])
    assert result["best_method"] == result["method"] == best
    assert result["forecast"]["dates"][0] == "2025-01-01"
    assert result["forecast"]["dates"][-1] == "2025-12-01"
    assert len(result["holdout"]["dates"]) == 12


def test_horizon_cannot_exceed_history(sales):
    with pytest.raises(UserFacingError, match="at most 48"):
        compute_forecast(sales, date_column="month", value_column="sales", horizon=60)


def test_csv_has_one_row_per_period(sales_forecast):
    lines = forecast_csv(sales_forecast).splitlines()
    assert lines[0] == "month,forecast,lower_95,upper_95"
    assert len(lines) == 7
