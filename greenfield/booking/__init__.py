"""
Booking domain: every business rule of the service department, in plain Python.

This package has no AI code in it. The LLM can only *ask* for these functions
to run (through tools in greenfield/agent/tools.py), and every request is
validated here. That separation lets the rules be tested and explained
without any model involved.

Modules (one responsibility each):
    catalogue.py     services, prices, durations, opening hours (parsed from the KB)
    storage.py       data/ JSON files: atomic writes, file lock, crash repair
    availability.py  slot rules + "does the message mention this slot?"
    validation.py    name / phone / car validators
    draft.py         BookingDraft and apply_draft_updates
    summary.py       the summary text the customer confirms
    creation.py      create_booking (the only writer of bookings)
    formatting.py    time / duration / rupee formatting

This __init__ is a *facade*: it re-exports the public functions so callers can
simply write `from greenfield import booking` and `booking.get_slot(...)`
without knowing which sub-module each function lives in.
"""

from greenfield.booking.availability import (
    DAY_ABBREVIATIONS,
    TIME_IN_TEXT,
    check_requested_time,
    check_slot_for_draft,
    daypart_of,
    describe_slot,
    find_available_slots,
    mentions_slot_day,
    mentions_slot_time,
    parse_time_text,
    slot_problem,
    slot_start,
    times_in_text,
    weekdays_in_text,
)
from greenfield.booking.catalogue import (
    SERVICE_HINTS,
    WEEKDAYS,
    canonical_service,
    get_opening_hours,
    get_services,
    loaner_allowed,
    normalize_services,
    parse_duration_minutes,
    parse_price,
    services_mentioned,
    total_duration_minutes,
    total_price,
)
from greenfield.booking.creation import REFERENCE_ALPHABET, create_booking, generate_reference
from greenfield.booking.draft import FIELD_QUESTIONS, REQUIRED_FIELDS, BookingDraft, apply_draft_updates
from greenfield.booking.formatting import format_duration, format_rupees, format_time
from greenfield.booking.storage import (
    STARTER_SLOTS_FILE,
    booked_slot_ids,
    bookings_file,
    ensure_data_files,
    get_slot,
    load_bookings,
    load_slots,
    lock_file,
    read_json,
    reconcile_storage,
    runtime_slots_file,
    schedule_date_range,
    write_json_atomic,
)
from greenfield.booking.summary import format_summary
from greenfield.booking.validation import validate_name, validate_phone, validate_vehicle_text

# Everything above is part of the public API of the booking package.
__all__ = [
    "apply_draft_updates", "booked_slot_ids", "BookingDraft", "bookings_file",
    "canonical_service", "check_requested_time", "check_slot_for_draft", "create_booking",
    "DAY_ABBREVIATIONS", "daypart_of", "describe_slot", "ensure_data_files", "FIELD_QUESTIONS",
    "find_available_slots", "format_duration", "format_rupees", "format_summary",
    "format_time", "generate_reference", "get_opening_hours", "get_services", "get_slot",
    "load_bookings", "load_slots", "loaner_allowed", "lock_file", "mentions_slot_day",
    "mentions_slot_time", "normalize_services", "parse_duration_minutes", "parse_price",
    "parse_time_text", "read_json", "reconcile_storage", "REFERENCE_ALPHABET",
    "REQUIRED_FIELDS", "runtime_slots_file", "schedule_date_range", "SERVICE_HINTS",
    "services_mentioned", "slot_problem", "slot_start", "STARTER_SLOTS_FILE", "TIME_IN_TEXT",
    "times_in_text", "total_duration_minutes", "total_price", "validate_name",
    "validate_phone", "validate_vehicle_text", "WEEKDAYS", "weekdays_in_text",
    "write_json_atomic",
]
