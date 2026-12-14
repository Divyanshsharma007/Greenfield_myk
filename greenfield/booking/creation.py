"""
Creating a booking: the ONLY code that writes a booking to disk.

Single responsibility: turning a complete, confirmed draft into a saved
booking without ever double-booking a slot. Whether the customer really
confirmed is checked BEFORE this is called (greenfield/agent/guards.py).
"""

from __future__ import annotations

import secrets     # cryptographically random choice for booking references
from datetime import datetime
from typing import Any

from filelock import FileLock

from greenfield.booking import storage
from greenfield.booking.availability import slot_problem
from greenfield.booking.catalogue import normalize_services, total_duration_minutes, total_price
from greenfield.booking.draft import BookingDraft
from greenfield.booking.presentation import format_summary
from greenfield.booking.validation import validate_name, validate_phone, validate_vehicle_text

REFERENCE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"  # no 0/O or 1/I confusion


def generate_reference(existing: set[str], slot_date: str) -> str:
    """e.g. 'GM-20270114-7KQ3'. Re-rolls in the (unlikely) case of a clash."""
    while True:
        # 4 random characters from 32 options = about 1 million combinations per date.
        suffix = "".join(secrets.choice(REFERENCE_ALPHABET) for _ in range(4))
        reference = f"GM-{slot_date.replace('-', '')}-{suffix}"
        if reference not in existing:
            return reference


def create_booking(draft: BookingDraft, now: datetime | None = None) -> dict[str, Any]:
    """Persist a confirmed booking.

    Re-checks everything that can change between turns, inside a file lock,
    so two customers can never get the same slot:

        1. acquire lock
        2. reload the latest slots and bookings from disk
        3. check the slot is still free and fits the services
        4. validate all customer details again
        5. append the booking to bookings.json   (atomic write)
        6. mark the slot unavailable in slots.json (atomic write)
        7. release lock
    """
    now = now or datetime.now()
    if not draft.is_complete():
        return {"success": False, "reason": f"Missing details: {', '.join(draft.missing_fields())}."}

    storage.ensure_data_files()
    # step 1: only one booking at a time, across threads and processes.
    # timeout=10: if another booking holds the lock for >10 s, raise instead of hanging.
    with FileLock(str(storage.lock_file()), timeout=10):
        # step 2: read fresh copies INSIDE the lock. Data read earlier (e.g.
        # when the summary was shown) may be out of date by now.
        slots_doc = storage.read_json(storage.runtime_slots_file())
        bookings = storage.read_json(storage.bookings_file())
        taken_ids = storage.booked_slot_ids(bookings)

        slot = next((s for s in slots_doc["slots"] if s["id"] == draft.slot_id), None)
        if slot is None:
            return {"success": False, "reason": f"Slot {draft.slot_id} does not exist."}
        # step 3: this is the check that stops double booking. If another
        # customer booked this slot a moment ago, it now shows as taken.
        problem = slot_problem(slot, total_duration_minutes(draft.services), taken_ids, now)
        if problem:
            return {"success": False, "reason": f"Slot {draft.slot_id} can't be booked: {problem}."}

        # step 4: defence in depth. The draft was validated when collected, but
        # we never write unvalidated data to disk.
        try:
            validate_name(draft.customer_name or "")
            validate_phone(draft.phone or "")
            validate_vehicle_text(draft.car_make or "", "Car make")
            validate_vehicle_text(draft.car_model or "", "Car model")
        except ValueError as err:
            return {"success": False, "reason": str(err)}
        valid_services, unknown = normalize_services(draft.services)
        if unknown or not valid_services:
            return {"success": False, "reason": "Invalid services in booking."}

        # Build the record that is saved. Price and duration are computed from
        # the KB here, never taken from the model.
        reference = generate_reference({b["reference"] for b in bookings}, slot["date"])
        record = {
            "reference": reference,
            "status": "confirmed",
            "created_at": now.isoformat(timespec="seconds"),
            "customer_name": draft.customer_name,
            "phone": draft.phone,
            "car_make": draft.car_make,
            "car_model": draft.car_model,
            "services": valid_services,
            "total_duration_minutes": total_duration_minutes(valid_services),
            "estimated_price": total_price(valid_services),
            "loaner_requested": draft.loaner_requested,
            "slot_id": slot["id"],
            "date": slot["date"],
            "day": slot["day"],
            "time": slot["time"],
        }

        # Append (never overwrite) existing bookings. bookings.json is written
        # first because it is the source of truth; see storage.reconcile_storage().
        storage.write_json_atomic(storage.bookings_file(), bookings + [record])    # step 5
        slot["available"] = False
        storage.write_json_atomic(storage.runtime_slots_file(), slots_doc)         # step 6
    # step 7: leaving the `with` block releases the lock (even after an error).

    return {"success": True, "reference": reference, "booking": record,
            "summary": format_summary(draft, reference)}
