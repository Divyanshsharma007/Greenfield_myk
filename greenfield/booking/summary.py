"""
The human-readable booking summary shown to the customer before they confirm.

Built from validated data only: the chat UI shows this exact text in the
summary card, so the customer confirms what will really be saved (not the
model's paraphrase of it).
"""

from __future__ import annotations

from datetime import timedelta

from greenfield.booking.availability import slot_start
from greenfield.booking.catalogue import total_duration_minutes, total_price
from greenfield.booking.draft import BookingDraft
from greenfield.booking.formatting import format_rupees, format_time
from greenfield.booking.storage import get_slot


def format_summary(draft: BookingDraft, reference: str | None = None) -> str:
    """Summary text; with a `reference` it becomes the confirmation text."""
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
