"""Turning a date column and a value column into an evenly spaced series."""

import re
from dataclasses import dataclass, field

import pandas as pd

from apps.core.exceptions import UserFacingError
from apps.datasets.io import to_dates, to_numbers

MIN_POINTS = 12
MAX_POINTS = 1500
MAX_GAP_SHARE = 0.3

MONTHLY = {"MS", "ME", "M", "BMS", "BME", "BM", "WOM", "LWOM"}


@dataclass(frozen=True)
class RegularSeries:
    """Evenly spaced values with the length of one seasonal cycle."""

    values: pd.Series
    period: int
    unit: str
    notes: list[str] = field(default_factory=list)


def prepare_series(frame: pd.DataFrame, date_column: str, value_column: str) -> RegularSeries:
    """Sort, aggregate and space the values evenly.

    Raises ``UserFacingError`` when there is too little data or no regular rhythm.
    """
    series = pd.Series(
        to_numbers(frame[value_column]).to_numpy(dtype=float),
        index=pd.DatetimeIndex(to_dates(frame[date_column])),
    )
    series = series[series.index.notna() & series.notna().to_numpy()].sort_index()
    notes = []
    if series.index.has_duplicates:
        series = series.groupby(level=0).sum()
        notes.append("Rows with the same date were added together.")
    if len(series) < MIN_POINTS:
        raise UserFacingError(
            f"Only {len(series)} dates have a value. At least {MIN_POINTS} are needed to forecast."
        )

    frequency = pd.infer_freq(series.index)
    if frequency:
        series = series.asfreq(frequency)
    else:
        frequency = _approximate_frequency(series.index)
        series = series.resample(frequency).sum(min_count=1)
        gaps = int(series.isna().sum())
        if gaps > MAX_GAP_SHARE * len(series):
            raise UserFacingError("Too many dates are missing to forecast this column.")
        if gaps:
            series = series.interpolate()
            notes.append(f"{gaps} missing dates were filled in between their neighbours.")
    if len(series) < MIN_POINTS:
        raise UserFacingError(
            f"Only {len(series)} time periods have a value. At least {MIN_POINTS} are needed."
        )
    if len(series) > MAX_POINTS:
        notes.append(f"Only the latest {MAX_POINTS:,} of {len(series):,} periods were used.")
        series = series.iloc[-MAX_POINTS:]
    period, unit = describe_frequency(frequency)
    return RegularSeries(values=series, period=period, unit=unit, notes=notes)


def _approximate_frequency(index: pd.DatetimeIndex) -> str:
    """Pick the closest calendar frequency from the typical distance between dates."""
    days = index.to_series().diff().dt.total_seconds().median() / 86_400
    if days < 0.9:
        return "h"
    if days <= 1.5:
        return "D" if (index.dayofweek >= 5).any() else "B"
    if 5 <= days <= 9:
        weekday = index.day_name().to_series().mode().iloc[0]
        return f"W-{weekday[:3].upper()}"
    for low, high, frequency in ((25, 35, "MS"), (80, 100, "QS"), (350, 380, "YS")):
        if low <= days <= high:
            return frequency
    raise UserFacingError(
        "The dates have no regular rhythm. Daily, weekly, monthly, quarterly or yearly data "
        "can be forecast."
    )


def describe_frequency(frequency: str) -> tuple[int, str]:
    """Return the season length and the name of one step, e.g. ``(12, "month")``."""
    match = re.match(r"^(\d*)([A-Za-z]+)", frequency)
    if match is None:
        return 1, "period"
    multiple, code = int(match.group(1) or 1), match.group(2)
    if code in MONTHLY:
        period, unit = 12, "month"
    elif code.startswith(("Q", "BQ")):
        period, unit = 4, "quarter"
    elif code.startswith(("Y", "A", "BY", "BA")):
        period, unit = 1, "year"
    elif code == "W":
        period, unit = 52, "week"
    elif code == "B":
        period, unit = 5, "business day"
    elif code in {"D", "C"}:
        period, unit = 7, "day"
    elif code in {"h", "H"}:
        period, unit = 24, "hour"
    else:
        period, unit = 1, "period"
    if multiple > 1:
        return (period // multiple if period % multiple == 0 else 1), f"{multiple} {unit}s"
    return period, unit
