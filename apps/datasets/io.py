"""Reading CSV and Excel files and normalising their columns.

After ``clean_frame`` every column has one of three kinds: numeric, datetime or
text. The rest of the project relies on that.
"""

import logging
from pathlib import Path
from typing import Any, Literal
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from pandas.api import types

from apps.core.exceptions import UserFacingError

logger = logging.getLogger(__name__)

Kind = Literal["numeric", "datetime", "categorical"]

DELIMITERS = (",", ";", "\t", "|")
MAX_COLUMN_NAME = 200
# Share of values that must parse before a text column is treated as dates.
DATE_SHARE = 0.9
DATE_PATTERN = (
    r"^(?:\d{4}[-/.]\d{1,2}(?:[-/.]\d{1,2})?|\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2}))"
    r"(?:[T ]\d{1,2}:\d{2}.*)?$"
)
DECIMAL_COMMA_PATTERN = r"^-?\d+(?:,\d+)?$"


def read_table(path: str | Path, *, header_only: bool = False) -> pd.DataFrame:
    """Read a ``.csv`` or ``.xlsx`` file into a frame with clean column names.

    Raises ``UserFacingError`` when the content does not match the extension.
    """
    path = Path(path)
    rows = 0 if header_only else None
    try:
        if path.suffix.lower() == ".xlsx":
            frame = pd.read_excel(path, engine="openpyxl", nrows=rows)
        else:
            frame = _read_csv(path, rows)
    except (ValueError, KeyError, BadZipFile) as error:
        logger.info("Unreadable file %s: %s", path.name, error)
        raise UserFacingError(
            "The file could not be read. Check that it is a valid CSV or Excel (.xlsx) table "
            "with column names in the first row."
        ) from error

    if not header_only:
        empty = [name for name in frame.columns if _is_unnamed(name) and frame[name].isna().all()]
        frame = frame.drop(columns=empty).dropna(how="all").reset_index(drop=True)
    frame.columns = _clean_names(frame.columns)
    return frame


def _read_csv(path: Path, rows: int | None) -> pd.DataFrame:
    """Read a CSV file, detecting its encoding and delimiter."""
    encoding = _detect_encoding(path)
    with path.open(encoding=encoding) as handle:
        header = handle.readline()
    delimiter = max(DELIMITERS, key=header.count)
    frame = pd.read_csv(
        path, sep=delimiter, encoding=encoding, nrows=rows, index_col=False, low_memory=False
    )
    if delimiter == ";":
        # Spreadsheets that separate with semicolons usually write 12,5 for 12.5.
        for name in frame.select_dtypes(include="object").columns:
            values = frame[name].dropna().astype(str)
            if len(values) and values.str.match(DECIMAL_COMMA_PATTERN).all():
                frame[name] = pd.to_numeric(frame[name].str.replace(",", ".", regex=False))
    return frame


def _detect_encoding(path: Path) -> str:
    """Return the first encoding that decodes the whole file."""
    with path.open("rb") as handle:
        if handle.read(2) in (b"\xff\xfe", b"\xfe\xff"):
            return "utf-16"
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=encoding) as handle:
                while handle.read(1 << 20):
                    pass
        except UnicodeDecodeError:
            continue
        return encoding
    return "latin-1"


def _is_unnamed(name: Any) -> bool:
    text = str(name).strip()
    return not text or text.startswith("Unnamed:")


def _clean_names(names: pd.Index) -> list[str]:
    """Return trimmed, non-empty and unique column names."""
    result: list[str] = []
    for position, raw in enumerate(names, start=1):
        base = f"column_{position}" if _is_unnamed(raw) else str(raw).strip()[:MAX_COLUMN_NAME]
        name, suffix = base, 2
        while name in result:
            name = f"{base[: MAX_COLUMN_NAME - 5]}_{suffix}"
            suffix += 1
        result.append(name)
    return result


def clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert every column to numeric, datetime or text with missing values as NaN."""
    return pd.DataFrame(
        {name: _clean_column(frame[name]) for name in frame.columns}, index=frame.index
    )


def _clean_column(series: pd.Series) -> pd.Series:
    if types.is_bool_dtype(series):
        return to_text(series)
    if types.is_datetime64_any_dtype(series):
        return to_dates(series)
    if types.is_numeric_dtype(series):
        return to_numbers(series)
    return to_dates(series) if _looks_like_dates(series) else to_text(series)


def column_kind(series: pd.Series) -> Kind:
    """Return the kind of a column produced by ``clean_frame``."""
    if types.is_datetime64_any_dtype(series):
        return "datetime"
    if types.is_numeric_dtype(series) and not types.is_bool_dtype(series):
        return "numeric"
    return "categorical"


def to_numbers(series: pd.Series) -> pd.Series:
    """Convert to numbers. Text and infinite values become missing."""
    return pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan)


def to_text(series: pd.Series) -> pd.Series:
    """Convert to trimmed strings. Blank values become NaN and ``1.0`` becomes ``"1"``."""
    return pd.Series([_as_text(value) for value in series], index=series.index, dtype=object)


def _as_text(value: Any) -> Any:
    if pd.isna(value):
        return np.nan
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        value = int(value)
    return str(value).strip() or np.nan


def to_dates(series: pd.Series) -> pd.Series:
    """Convert to timezone-free timestamps. Unparseable values become missing."""
    if types.is_datetime64_any_dtype(series):
        parsed = series
    else:
        text = series.astype("string").str.strip()
        parsed = pd.to_datetime(
            text, errors="coerce", format="mixed", dayfirst=_is_day_first(text), utc=True
        )
    if parsed.dt.tz is not None:
        parsed = parsed.dt.tz_convert("UTC").dt.tz_localize(None)
    return parsed.astype("datetime64[ns]")


def _looks_like_dates(series: pd.Series) -> bool:
    values = series.dropna().astype(str).str.strip()
    if values.empty or values.str.match(DATE_PATTERN).mean() < DATE_SHARE:
        return False
    return bool(to_dates(values).notna().mean() >= DATE_SHARE)


def _is_day_first(text: pd.Series) -> bool:
    """Decide between 31/12/2024 and 12/31/2024 by looking at the whole column."""
    parts = text.str.extract(r"^(\d{1,2})([-/.])(\d{1,2})[-/.]\d{2,4}").dropna()
    if parts.empty:
        return False
    if (parts[0].astype(int) > 12).any():
        return True
    if (parts[2].astype(int) > 12).any():
        return False
    # Ambiguous: dots are the usual European notation, slashes the American one.
    return bool((parts[1] == ".").all())
