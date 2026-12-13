"""Template filters used to display data values."""

import math
from typing import Any

from django import template

from apps.core.formatting import format_number

register = template.Library()

STATUS_COLOURS = {
    "pending": "secondary",
    "running": "info",
    "completed": "success",
    "failed": "danger",
}


@register.filter
def number(value: Any) -> str:
    """Format a number with thousands separators and sensible precision."""
    return format_number(value)


@register.filter
def percent(value: Any) -> str:
    """Format a fraction such as 0.934 as ``93.4%``."""
    if value is None or not math.isfinite(value):
        return "–"
    return f"{value * 100:.1f}%"


@register.filter
def lookup(mapping: dict[str, Any] | None, key: str) -> Any:
    """Return ``mapping[key]``, or ``None`` when it is missing."""
    return (mapping or {}).get(key)


@register.filter
def status_colour(status: str) -> str:
    """Return the Bootstrap colour name of a job status."""
    return STATUS_COLOURS.get(status, "secondary")
