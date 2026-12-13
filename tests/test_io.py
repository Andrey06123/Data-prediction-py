"""Reading and cleaning uploaded tables."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apps.core.exceptions import UserFacingError
from apps.datasets.io import clean_frame, column_kind, read_table, to_dates, to_text


def write(tmp_path: Path, content: bytes, name: str = "data.csv") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def test_reads_comma_separated_file(tmp_path):
    frame = read_table(write(tmp_path, b"a,b\n1,x\n2,y\n"))
    assert list(frame.columns) == ["a", "b"]
    assert frame["a"].tolist() == [1, 2]


def test_reads_semicolons_with_decimal_commas(tmp_path):
    frame = read_table(write(tmp_path, b"price;city\n12,5;Sofia\n7;Varna\n"))
    assert frame["price"].tolist() == [12.5, 7.0]
    assert frame["city"].tolist() == ["Sofia", "Varna"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_detects_encoding(tmp_path, encoding):
    frame = read_table(write(tmp_path, "naïve,b\ncafé,1\n".encode(encoding)))
    assert list(frame.columns) == ["naïve", "b"]
    assert frame.iloc[0, 0] == "café"


def test_reads_excel(tmp_path):
    path = tmp_path / "data.xlsx"
    pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}).to_excel(path, index=False)
    assert read_table(path)["b"].tolist() == ["x", "y"]


def test_column_names_become_unique_and_non_empty(tmp_path):
    frame = read_table(write(tmp_path, b" a ,a,\n1,2,3\n"))
    assert list(frame.columns) == ["a", "a_2", "column_3"]


def test_unreadable_file_gives_friendly_error(tmp_path):
    with pytest.raises(UserFacingError, match="could not be read"):
        read_table(write(tmp_path, b"not a workbook", "broken.xlsx"))


def test_clean_frame_assigns_kinds():
    frame = clean_frame(
        pd.DataFrame(
            {
                "number": [1.5, np.inf, 3.0],
                "flag": [True, False, True],
                "date": ["2024-01-31", "2024-02-29", None],
                "text": [" a ", "", None],
            }
        )
    )
    kinds = {name: column_kind(frame[name]) for name in frame.columns}
    assert kinds == {
        "number": "numeric",
        "flag": "categorical",
        "date": "datetime",
        "text": "categorical",
    }
    assert frame["number"].isna().tolist() == [False, True, False]
    assert frame["flag"].tolist() == ["True", "False", "True"]
    assert frame["text"].isna().tolist() == [False, True, True]
    assert frame["text"].iloc[0] == "a"


def test_day_first_dates_are_detected_from_the_whole_column():
    dates = to_dates(pd.Series(["03/04/2024", "25/12/2024"]))
    assert dates.dt.strftime("%Y-%m-%d").tolist() == ["2024-04-03", "2024-12-25"]


def test_iso_dates_are_never_read_day_first():
    dates = to_dates(pd.Series(["2024-03-04", "2024-12-25"]))
    assert dates.dt.strftime("%Y-%m-%d").tolist() == ["2024-03-04", "2024-12-25"]


def test_whole_floats_and_integers_share_one_text_form():
    assert to_text(pd.Series([1.0, 2.5])).tolist() == ["1", "2.5"]
    assert to_text(pd.Series([1])).tolist() == ["1"]
