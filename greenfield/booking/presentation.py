"""
Everything the customer reads about a booking: formatting helpers and the summary.

Two parts:
  * Pure formatting helpers (no I/O, no business rules), so availability,
    summaries and the API all format times, durations and prices the same way.
  * The human-readable booking summary shown before the customer confirms.
    It is built from validated data only: the chat UI shows this exact text in
    the summary card, so the customer confirms what will really be saved (not
    the model's paraphrase of it).

Import note: availability.py imports the formatting helpers from here, and
format_summary needs availability, catalogue and storage. To avoid a circular
import, this module imports nothing from the booking package at the top; the
summary imports what it needs when it runs.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:   # type hints only, never imported at run time
    from greenfield.booking.draft import BookingDraft


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #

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


# --------------------------------------------------------------------------- #
# Booking summary
# --------------------------------------------------------------------------- #

def format_summary(draft: BookingDraft, reference: str | None = None) -> str:
    """Summary text; with a `reference` it becomes the confirmation text."""
    # Imported here, not at the top: availability imports this module (see the
    # module docstring).
    from greenfield.booking.availability import slot_start
    from greenfield.booking.catalogue import total_duration_minutes, total_price
    from greenfield.booking.storage import get_slot

    slot = get_slot(draft.slot_id) if draft.slot_id else None
    lines = ["Booking summary" if reference is None else "Booking confirmed"]
    if reference:
        lines.append(f"Reference: {reference}")
    lines += [
        f"Name: {draft.customer_name}",
        f"Phone: {draft.phone}",
        f"Vehicle: {draft.car_make} {draft.car_model}",
        f"Services: {', '.join(draft.services)}",
    ]
    if slot:
        start = slot_start(slot)
        end = start + timedelta(minutes=total_duration_minutes(draft.services))
        lines.append(f"Date: {slot['day']}, {start.strftime('%d %B %Y')}")
        lines.append(f"Time: {format_time(start)} (estimated finish {format_time(end)})")
    lines.append(f"Estimated price: {format_rupees(total_price(draft.services))} "
                 "(incl. taxes; replaced parts charged separately)")
    if draft.loaner_requested:
        lines.append("Loaner car: requested (subject to availability; valid driving licence required)")
    return "\n".join(lines)
