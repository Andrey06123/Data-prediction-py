"""Input schema and its validation."""

import pandas as pd
import pytest

from apps.core.exceptions import UserFacingError
from apps.datasets.io import clean_frame
from apps.ml.schema import build_schema, check_columns, prepare_features, validate_frame


@pytest.fixture
def training_frame() -> pd.DataFrame:
    return clean_frame(
        pd.DataFrame(
            {
                "rooms": [2, 3, 4],
                "area": [50.5, 71.0, None],
                "city": ["Sofia", "Varna", "Sofia"],
                "listed": ["2024-01-01", "2024-02-01", "2024-03-01"],
            }
        )
    )


def test_build_schema_describes_each_kind(training_frame):
    rooms, area, city, listed = build_schema(training_frame)
    assert rooms["kind"] == "numeric"
    assert rooms["is_integer"] is True
    assert rooms["nullable"] is False
    assert (rooms["minimum"], rooms["typical"], rooms["maximum"]) == (2, 3, 4)
    assert area["nullable"] is True
    assert area["is_integer"] is False
    assert city["choices"] == ["Sofia", "Varna"]
    assert (listed["minimum"], listed["maximum"]) == ("2024-01-01", "2024-03-01")


def test_check_columns_reports_missing_and_extra(training_frame):
    check = check_columns(["rooms", "area", "colour"], build_schema(training_frame))
    assert check.missing == ["city", "listed"]
    assert check.extra == ["colour"]


def test_prepare_features_orders_columns_and_converts_types(training_frame):
    schema = build_schema(training_frame)
    raw = pd.DataFrame(
        {"listed": ["2025-05-05"], "city": [" Sofia "], "area": ["60"], "rooms": ["2"], "x": [1]}
    )
    prepared = prepare_features(raw, schema)
    assert list(prepared.columns) == ["rooms", "area", "city", "listed"]
    assert prepared.loc[0, "area"] == 60.0
    assert prepared.loc[0, "city"] == "Sofia"
    assert prepared.loc[0, "listed"] == pd.Timestamp("2025-05-05")


def test_validate_frame_rejects_missing_columns(training_frame):
    with pytest.raises(UserFacingError, match="city"):
        validate_frame(training_frame.drop(columns="city"), build_schema(training_frame))


def test_validate_frame_rejects_wrong_types(training_frame):
    broken = training_frame.astype({"rooms": object})
    broken.loc[1, "rooms"] = "many"
    with pytest.raises(UserFacingError, match="“rooms” must be a number"):
        validate_frame(broken, build_schema(training_frame))


def test_validate_frame_accepts_gaps_and_new_categories(training_frame):
    frame = training_frame.copy()
    frame.loc[0, "area"] = None
    frame.loc[0, "city"] = "Burgas"
    validate_frame(frame, build_schema(training_frame))
