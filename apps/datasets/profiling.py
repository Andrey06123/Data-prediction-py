"""Column statistics and detection of identifier columns."""

import re
from dataclasses import dataclass

import pandas as pd
from pandas.api import types

from .io import column_kind

ID_NAME = re.compile(r"(?:^|[_\s-])(?:id|uuid|guid)$", re.IGNORECASE)
ID_CAMEL_CASE = re.compile(r"[a-z](?:ID|Id)$")
MIN_ROWS_FOR_ID = 20


@dataclass(frozen=True)
class ColumnStats:
    """Profile of one column."""

    name: str
    dtype: str
    null_count: int
    unique_count: int
    is_numeric: bool
    is_categorical: bool
    is_datetime: bool
    is_id_like: bool


def profile_frame(frame: pd.DataFrame) -> list[ColumnStats]:
    """Profile all columns of a cleaned frame."""
    return [profile_column(frame[name]) for name in frame.columns]


def profile_column(series: pd.Series) -> ColumnStats:
    """Profile one column of a cleaned frame."""
    kind = column_kind(series)
    return ColumnStats(
        name=str(series.name),
        dtype="text" if kind == "categorical" else str(series.dtype),
        null_count=int(series.isna().sum()),
        unique_count=int(series.nunique()),
        is_numeric=kind == "numeric",
        is_categorical=kind == "categorical",
        is_datetime=kind == "datetime",
        is_id_like=is_id_like(series),
    )


def is_id_like(series: pd.Series) -> bool:
    """Tell whether a column only identifies rows and cannot help a model.

    A column counts as an identifier when it is named like one and mostly
    unique, when it is a counter (1, 2, 3, ...), or when it is text with a
    different value on nearly every row. Measurements such as prices are often
    unique too, so uniqueness alone is not enough for numbers.
    """
    values = series.dropna()
    if len(values) < MIN_ROWS_FOR_ID:
        return False
    unique_share = values.nunique() / len(values)
    name = str(series.name)
    if unique_share > 0.5 and (ID_NAME.search(name) or ID_CAMEL_CASE.search(name)):
        return True
    kind = column_kind(series)
    if kind == "numeric" and types.is_integer_dtype(series):
        return bool((values.diff().iloc[1:] == 1).all())
    return kind == "categorical" and unique_share > 0.9
