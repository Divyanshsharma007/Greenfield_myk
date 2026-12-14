"""
The booking draft: details collected over several chat turns, validated as they arrive.

Single responsibility: holding and updating ONE customer's unfinished booking.
Every value is validated before it is stored; invalid values are rejected
with a reason and the old value is kept.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from greenfield.booking.availability import check_slot_for_draft
from greenfield.booking.catalogue import get_services, loaner_allowed, normalize_services
from greenfield.booking.validation import validate_name, validate_phone, validate_vehicle_text

# The order in which the bot asks for missing details: service and personal
# details first, then the customer's PREFERRED date and time. The slot is last
# so the bot always asks for it instead of picking one itself.
REQUIRED_FIELDS = ["services", "customer_name", "phone", "car_make", "car_model", "slot_id"]

# The question the bot should ask for each missing field (sent to the model as
# "next_question"). Edit the wording here.
FIELD_QUESTIONS = {
    "services": "Which service(s) would you like?",
    "slot_id": "Which date and time would you prefer for your appointment?",
    "customer_name": "May I have your name?",
    "phone": "What is the best phone number to reach you?",
    "car_make": "What is the make of your car (e.g. Honda, Maruti)?",
    "car_model": "And the model of your car?",
}


@dataclass
class BookingDraft:
    """Details collected so far for one customer's booking.

    Every field starts empty and is filled in over several chat turns by
    apply_draft_updates(). Only validated values are ever stored here.
    """
    customer_name: str | None = None
    phone: str | None = None              # stored as 10 digits, e.g. "9876543210"
    car_make: str | None = None
    car_model: str | None = None
    services: list[str] = field(default_factory=list)   # official KB names
    slot_id: str | None = None            # e.g. "S08"; only set if the customer chose it
    loaner_requested: bool = False        # optional; not in REQUIRED_FIELDS

    def missing_fields(self) -> list[str]:
        """Required fields that are still empty, in the order we ask for them."""
        return [f for f in REQUIRED_FIELDS if not getattr(self, f)]

    def is_complete(self) -> bool:
        """True when every required field has a value."""
        return not self.missing_fields()

    def is_empty(self) -> bool:
        """True if nothing has been collected yet (equal to a brand-new draft)."""
        return self == BookingDraft()

    def fingerprint(self) -> str:
        """A string that changes whenever any detail changes.

        Stored when the summary is shown; booking is refused if the draft no
        longer matches what the customer actually saw and confirmed.
        """
        # sort_keys makes the string stable regardless of field order.
        return json.dumps(asdict(self), sort_keys=True)


def apply_draft_updates(
    draft: BookingDraft,
    updates: dict[str, Any],
    now: datetime | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Validate and apply new/corrected details to the draft.

    Only fields present in `updates` are touched, so changing the time keeps
    the name, phone, car and services.

    Returns (accepted_field_names, {rejected_field: reason}).
    """
    now = now or datetime.now()
    accepted: list[str] = []
    rejected: dict[str, str] = {}

    # --- simple text fields: each has its own validator ---------------------
    simple_validators = {
        "customer_name": validate_name,
        "phone": validate_phone,
        "car_make": lambda v: validate_vehicle_text(v, "Car make"),
        "car_model": lambda v: validate_vehicle_text(v, "Car model"),
    }
    for field_name, validator in simple_validators.items():
        if updates.get(field_name) is None:
            continue   # field not in this update: leave the current value alone
        try:
            # str() because the model may send e.g. a phone number as a number.
            setattr(draft, field_name, validator(str(updates[field_name])))
            accepted.append(field_name)
        except ValueError as err:
            rejected[field_name] = str(err)   # old value is kept

    # --- services -------------------------------------------------------------
    # Services before slot: the slot check needs the final list of services.
    if updates.get("services") is not None:
        valid, unknown = normalize_services(list(updates["services"]))
        if unknown:
            rejected["services"] = (f"We don't offer: {', '.join(unknown)}. "
                                    f"Offered services: {', '.join(get_services())}.")
        elif not valid:
            rejected["services"] = "At least one service is required."
        else:
            draft.services = valid   # replaces the whole list (not appended)
            accepted.append("services")

    # --- slot ---------------------------------------------------------------
    if updates.get("slot_id") is not None:
        new_slot = str(updates["slot_id"]).strip().upper()
        # The new slot must be free and long enough for the (possibly new) services.
        problem = check_slot_for_draft(new_slot, draft.services, now)
        if problem:
            rejected["slot_id"] = f"Slot {new_slot} can't be booked: {problem}."
        else:
            draft.slot_id = new_slot
            accepted.append("slot_id")
    elif draft.slot_id and "services" in accepted:
        # Services changed but the slot didn't: the old slot may now be too short.
        problem = check_slot_for_draft(draft.slot_id, draft.services, now)
        if problem:
            rejected["slot_id"] = (f"The chosen slot {draft.slot_id} no longer works: {problem}. "
                                   "Please pick another slot.")
            draft.slot_id = None   # clear it so the bot asks for a new slot

    # --- loaner car (optional) ---------------------------------------------
    if updates.get("loaner_requested") is not None:
        wants_loaner = bool(updates["loaner_requested"])
        if wants_loaner and not loaner_allowed(draft.services):
            rejected["loaner_requested"] = ("Free loaner cars are only available for services longer "
                                            "than 2 hours (per our policy).")
        else:
            draft.loaner_requested = wants_loaner
            accepted.append("loaner_requested")
    elif draft.loaner_requested and not loaner_allowed(draft.services):
        # The customer had a loaner, then changed to services that don't qualify.
        draft.loaner_requested = False
        rejected["loaner_requested"] = "Loaner request removed: the new services are not longer than 2 hours."

    return accepted, rejected
