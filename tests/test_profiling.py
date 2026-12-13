"""Column profiles and identifier detection."""

import pandas as pd
import pytest

from apps.datasets.io import clean_frame
from apps.datasets.profiling import is_id_like, profile_frame


def test_profiles_sample_data(houses):
    stats = {item.name: item for item in profile_frame(clean_frame(houses))}
    assert stats["price"].is_numeric
    assert stats["location"].is_categorical
    assert stats["listed_date"].is_datetime
    assert stats["year_built"].null_count == houses["year_built"].isna().sum()
    assert [name for name, item in stats.items() if item.is_id_like] == ["house_id"]


@pytest.mark.parametrize(
    ("name", "values", "expected"),
    [
        ("row", range(1, 41), True),
        ("customerID", range(1000, 5000, 100), True),
        ("email", [f"person{number}@example.com" for number in range(40)], True),
        ("price", [number * 7 + 3 for number in range(40)], False),
        ("store_id", [1, 2, 3, 4] * 10, False),
        ("paid", ["yes", "no"] * 20, False),
    ],
)
def test_identifier_detection(name, values, expected):
    assert is_id_like(pd.Series(list(values), name=name)) is expected
