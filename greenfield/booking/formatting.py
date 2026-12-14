"""
Pure text-formatting helpers (no I/O, no business rules).

Kept separate so availability, summaries and the API all format times,
durations and prices the same way.
"""

from __future__ import annotations

import re
from datetime import datetime


def format_time(moment: datetime) -> str:
    """datetime -> "1:00 PM" (12-hour clock, no leading zero)."""
    return moment.strftime("%I:%M %p").lstrip("0")


def format_duration(minutes: int) -> str:
    """105 -> "1 hour 45 min", 180 -> "3 hours", 0 -> "0 min"."""
    hours, mins = divmod(minutes, 60)
    parts = []
    if hours:
        parts.append(f"{hours} hour{'s' if hours > 1 else ''}")
    if mins:
        parts.append(f"{mins} min")
    return " ".join(parts) or "0 min"


def format_rupees(amount: int) -> str:
    """Indian digit grouping: 12500 -> '₹12,500', 123456 -> '₹1,23,456'."""
    text = str(amount)
    if len(text) > 3:
        # Indian grouping: the last 3 digits, then groups of 2 (1,23,456).
        head, tail = text[:-3], text[-3:]
        # Split `head` into groups of 2 digits counted from the right.
        head = ",".join(re.findall(r"\d{1,2}(?=(?:\d{2})*$)", head))
        text = f"{head},{tail}"
    return f"₹{text}"
