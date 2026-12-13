"""Input schema of a model: built from training rows, checked before predicting."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import pandas as pd

from apps.core.exceptions import UserFacingError
from apps.core.serialization import json_safe
from apps.datasets.io import column_kind, to_dates, to_numbers, to_text

MAX_CHOICES = 200


@dataclass(frozen=True)
class ColumnCheck:
    """Difference between the columns of a file and those a model needs."""

    missing: list[str]
    extra: list[str]


def build_schema(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Describe the feature columns of the training rows."""
    return [json_safe(_describe(frame[name])) for name in frame.columns]


def _describe(series: pd.Series) -> dict[str, Any]:
    kind = column_kind(series)
    values = series.dropna()
    spec: dict[str, Any] = {
        "name": str(series.name),
        "kind": kind,
        "nullable": bool(series.isna().any()),
    }
    if kind == "numeric":
        spec["is_integer"] = bool((values % 1 == 0).all())
        if len(values):
            spec.update(minimum=values.min(), maximum=values.max(), typical=values.median())
    elif kind == "datetime" and len(values):
        spec.update(
            minimum=values.min().date(),
            maximum=values.max().date(),
            has_time=bool((values != values.dt.normalize()).any()),
        )
    elif kind == "categorical":
        counts = to_text(values).value_counts()
        spec["choices"] = sorted(counts.head(MAX_CHOICES).index)
        spec["has_more_choices"] = len(counts) > MAX_CHOICES
    return spec


def prepare_features(frame: pd.DataFrame, schema: list[dict[str, Any]]) -> pd.DataFrame:
    """Select the feature columns in training order and give them the trained types.

    The same stateless conversion runs before training and before predicting, so
    a value is always represented the same way. Nothing is learned here.
    """
    converters = {
        "numeric": lambda series: to_numbers(series).astype(float),
        "datetime": to_dates,
        "categorical": to_text,
    }
    return pd.DataFrame(
        {spec["name"]: converters[spec["kind"]](frame[spec["name"]]) for spec in schema},
        index=frame.index,
    )


def check_columns(columns: Iterable[str], schema: list[dict[str, Any]]) -> ColumnCheck:
    """Compare column names with the schema."""
    given = list(columns)
    expected = [spec["name"] for spec in schema]
    return ColumnCheck(
        missing=[name for name in expected if name not in given],
        extra=[name for name in given if name not in expected],
    )


def validate_frame(frame: pd.DataFrame, schema: list[dict[str, Any]]) -> None:
    """Raise ``UserFacingError`` when the rows cannot be used with the model."""
    missing = check_columns(frame.columns, schema).missing
    if missing:
        raise UserFacingError(f"These columns are missing: {', '.join(missing)}.")
    if frame.empty:
        raise UserFacingError("The file has no data rows below the column names.")
    prepared = prepare_features(frame, schema)
    problems = []
    for spec in schema:
        name = spec["name"]
        if spec["kind"] == "categorical":
            continue
        invalid = to_text(frame[name]).notna() & prepared[name].isna()
        if invalid.any():
            expected = "a number" if spec["kind"] == "numeric" else "a date"
            example = frame.loc[invalid, name].iloc[0]
            problems.append(
                f"“{name}” must be {expected}, but {int(invalid.sum())} rows are not "
                f"(for example “{str(example)[:50]}”)"
            )
    if problems:
        raise UserFacingError("; ".join(problems) + ".")
