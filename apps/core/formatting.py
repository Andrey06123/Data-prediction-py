"""Plain-text formatting of numbers."""

import math
from typing import Any


def format_number(value: Any) -> str:
    """Format ``value`` for people: ``12400.4`` -> ``12,400``, ``0.01234`` -> ``0.01234``."""
    if value is None or value == "":
        return "–"
    if isinstance(value, (bool, str)):
        return str(value)
    if not math.isfinite(value):
        return "–"
    if float(value).is_integer():
        return f"{int(value):,}"
    size = abs(value)
    if size >= 1000:
        return f"{value:,.0f}"
    if size >= 1:
        return f"{value:,.2f}"
    return f"{value:.4g}"
