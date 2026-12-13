"""Automatic choice between regression and classification."""

from .models import ProblemType

MAX_NUMERIC_CLASSES = 20


def detect_problem_type(*, is_numeric: bool, unique_count: int, row_count: int) -> ProblemType:
    """Guess the problem type from the profile of the target column.

    Numbers with many different values are regression targets. Numbers with a
    few repeated values, such as 0/1 or a 1-5 rating, are treated as classes.
    In a short table "many" is relative, so the share of distinct values counts too.
    """
    if not is_numeric:
        return ProblemType.CLASSIFICATION
    mostly_distinct = unique_count > 2 and unique_count > 0.5 * row_count
    if unique_count > MAX_NUMERIC_CLASSES or mostly_distinct:
        return ProblemType.REGRESSION
    return ProblemType.CLASSIFICATION
