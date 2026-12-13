"""Problem type detection."""

import pytest

from apps.ml.detection import detect_problem_type
from apps.ml.models import ProblemType


@pytest.mark.parametrize(
    ("is_numeric", "unique", "rows", "expected"),
    [
        (True, 700, 800, ProblemType.REGRESSION),
        (True, 21, 10_000, ProblemType.REGRESSION),
        (True, 15, 18, ProblemType.REGRESSION),
        (True, 2, 800, ProblemType.CLASSIFICATION),
        (True, 5, 800, ProblemType.CLASSIFICATION),
        (False, 3, 800, ProblemType.CLASSIFICATION),
        (False, 700, 800, ProblemType.CLASSIFICATION),
    ],
)
def test_detect_problem_type(is_numeric, unique, rows, expected):
    result = detect_problem_type(is_numeric=is_numeric, unique_count=unique, row_count=rows)
    assert result == expected
