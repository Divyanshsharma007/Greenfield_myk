"""Tests for availability, validation, drafts and persistence (greenfield/booking).

They use the real starter slots (copied into a temp folder by conftest.py),
so slot ids refer to starter_data/slots.json:
    free:  S01 Mon 09:00, S03 Mon 15:00, S04 Tue 10:00, S07 Wed 16:00,
           S08 Thu 13:00, S09 Thu 15:30, S10 Fri 08:30, S12 Sat 09:30, S13 Sat 12:30
    taken: S02 Mon 11:00, S05 Tue 14:00, S06 Wed 09:00, S11 Fri 12:00
"""

import json
from datetime import datetime

import pytest

from greenfield import booking
from conftest import NOW


def complete_draft(slot_id: str = "S08", services: list[str] | None = None) -> booking.BookingDraft:
    """Helper: a fully filled-in, valid draft (default: oil change, Thursday 1 PM = S08)."""
    return booking.BookingDraft(
        customer_name="Asha Rao", phone="9876543210", car_make="Honda", car_model="City",
        services=services or ["Oil change"], slot_id=slot_id,
    )


def slot_ids(result: dict) -> list[str]:
    """Helper: just the slot ids from a find_available_slots result."""
    return [s["slot_id"] for s in result["slots"]]


# --------------------------------------------------------------- availability

def test_unavailable_slots_are_never_offered():
    """Slots marked available=false in slots.json (S02, S05, S06, S11) are never listed."""
    result = booking.find_available_slots(now=NOW)
    assert slot_ids(result) == ["S01", "S03", "S04", "S07", "S08", "S09", "S10", "S12", "S13"]
    assert result["earliest"]["slot_id"] == "S01"


def test_filter_by_day_and_daypart():
    """'Thursday afternoon' returns only Thursday slots between 12:00 and 17:00."""
    result = booking.find_available_slots(day="Thursday", daypart="afternoon", services=["oil change"], now=NOW)
    assert slot_ids(result) == ["S08", "S09"]


def test_filter_by_date():
    """An exact date returns only that day's free slots."""
    assert slot_ids(booking.find_available_slots(date_text="2027-01-15", now=NOW)) == ["S10"]


def test_morning_filter():
    """'morning' means a start time before 12:00."""
    assert slot_ids(booking.find_available_slots(daypart="morning", now=NOW)) == ["S01", "S04", "S10", "S12"]


def test_general_service_excludes_slots_that_end_after_closing():
    """The slots.json rule: a 3-hour General service may not end after closing time."""
    result = booking.find_available_slots(services=["General service"], now=NOW)
    assert slot_ids(result) == ["S01", "S03", "S04", "S08", "S10", "S12"]
    excluded = {e["slot_id"]: e["reason"] for e in result["excluded"]}
    assert "after closing" in excluded["S07"]   # Wed 16:00 + 3h = 19:00
    assert "after closing" in excluded["S09"]   # Thu 15:30 + 3h = 18:30
    assert "after closing" in excluded["S13"]   # Sat 12:30 + 3h = 15:30 (closes 14:00)


def test_general_service_ending_exactly_at_closing_is_allowed():
    """Finishing exactly at closing time (18:00) is allowed."""
    # Mon 15:00 + 3h = 18:00, exactly closing time.
    assert "S03" in slot_ids(booking.find_available_slots(date_text="2027-01-11", services=["General service"], now=NOW))


def test_multiple_services_add_up_duration():
    """Several services: their durations are added before checking closing time."""
    # Oil (45) + AC (60) = 1h45. Sat 12:30 + 1h45 = 14:15 > 14:00.
    result = booking.find_available_slots(day="Saturday", services=["oil", "ac"], now=NOW)
    assert slot_ids(result) == ["S12"]
    assert result["total_duration"] == "1 hour 45 min"


def test_past_date_is_rejected():
    """A date before today is refused with a clear error."""
    result = booking.find_available_slots(date_text="2026-12-01", now=NOW)
    assert result["ok"] is False and "past" in result["error"]


def test_past_slots_are_not_offered():
    """Slots earlier than 'now' disappear from the list (uses a fake 'now')."""
    later = datetime(2027, 1, 13, 12, 0)  # pretend it is Wednesday noon
    assert slot_ids(booking.find_available_slots(now=later)) == ["S07", "S08", "S09", "S10", "S12", "S13"]


def test_date_outside_schedule_gives_reason():
    """A date with no published slots returns an explanation, not an empty silence."""
    result = booking.find_available_slots(date_text="2027-01-20", now=NOW)
    assert result["slots"] == [] and "No appointment slots are published" in result["reason"]


def test_sunday_has_no_slots():
    """The dealership is closed on Sunday, so no slots are offered."""
    result = booking.find_available_slots(day="Sunday", now=NOW)
    assert result["slots"] == []


def test_wrong_weekday_for_date_is_flagged():
    """'Friday the 14th' is flagged: 14 Jan 2027 is a Thursday."""
    result = booking.find_available_slots(date_text="2027-01-14", day="Friday", now=NOW)
    assert result["ok"] is False and "Thursday" in result["error"]


def test_invalid_date_and_service_are_rejected():
    """Impossible dates (30 Feb) and services we don't offer are rejected."""
    assert booking.find_available_slots(date_text="2027-02-30", now=NOW)["ok"] is False
    result = booking.find_available_slots(services=["paint job"], now=NOW)
    assert result["ok"] is False and "paint job" in result["error"]


def test_slot_before_opening_time_is_rejected(temp_data_dir):
    """A slot starting before opening time (Sat 08:00) is excluded with a reason."""
    doc = json.loads((temp_data_dir / "slots.json").read_text(encoding="utf-8"))
    doc["slots"].append({"id": "S99", "date": "2027-01-16", "day": "Saturday", "time": "08:00", "available": True})
    booking.write_json_atomic(temp_data_dir / "slots.json", doc)
    result = booking.find_available_slots(date_text="2027-01-16", now=NOW)
    reasons = {e["slot_id"]: e["reason"] for e in result["excluded"]}
    assert "before opening" in reasons["S99"]


def test_exact_preferred_time_available():
    """A preferred time that is free is reported as available, with its slot."""
    result = booking.find_available_slots(day="Thursday", time_text="1 PM", now=NOW)
    assert result["requested_time_available"] is True
    assert [s["slot_id"] for s in result["requested_slots"]] == ["S08"]


def test_exact_preferred_time_taken_or_missing_gives_reason_and_alternatives():
    """A taken or non-existent preferred time gives the reason plus the alternatives."""
    taken = booking.find_available_slots(day="Monday", time_text="11:00", now=NOW)
    assert taken["requested_time_available"] is False and taken["requested_time_reason"] == "already booked"
    assert slot_ids(taken) == ["S01", "S03"]
    missing = booking.find_available_slots(day="Thursday", time_text="2 PM", now=NOW)
    assert missing["requested_time_available"] is False
    assert "no appointment slot at that time" in missing["requested_time_reason"]
    assert booking.find_available_slots(time_text="25 o'clock", now=NOW)["ok"] is False


@pytest.mark.parametrize("message, expected", [
    ("the 1 PM one", {(13, 0)}), ("3:30 works", {(3, 30), (15, 30)}), ("9am", {(9, 0)}),
    ("noon", {(12, 0)}), ("my number is 9876543210", set()), ("14th January", set()),
    ("2027-01-14", set()), ("₹2,500", set()),
])
def test_times_in_text(message, expected):
    """Times are found in messages; phone numbers, dates and prices are NOT mistaken for times."""
    assert booking.times_in_text(message) == expected


@pytest.mark.parametrize("message", ["Thursday", "thurs at 1", "the 14th", "14 Jan", "January 14", "2027-01-14", "14/01"])
def test_mentions_slot_day(message):
    """The slot's day/date is recognised in many written forms."""
    assert booking.mentions_slot_day(message, booking.get_slot("S08")) is True


def test_mentions_slot_day_negative():
    """A different day/date does not count as mentioning the slot."""
    assert booking.mentions_slot_day("Friday 15th", booking.get_slot("S08")) is False


# ----------------------------------------------------------- detail validation

@pytest.mark.parametrize("raw, expected", [
    ("9876543210", "9876543210"), ("+91 98765 43210", "9876543210"), ("098765-43210", "9876543210"),
])
def test_valid_phone_numbers(raw, expected):
    """Common Indian phone formats are normalised to 10 digits."""
    assert booking.validate_phone(raw) == expected


@pytest.mark.parametrize("raw", ["12345", "abcdefghij", "0000000000", "98765432101234"])
def test_invalid_phone_numbers(raw):
    """Too short, letters, all-same digits and too long numbers are rejected."""
    with pytest.raises(ValueError):
        booking.validate_phone(raw)


def test_name_validation():
    """Names are tidied ('  asha   rao ' -> 'Asha Rao'); names with digits are rejected."""
    assert booking.validate_name("  asha   rao ") == "Asha Rao"
    with pytest.raises(ValueError):
        booking.validate_name("R2D2")


# --------------------------------------------------------------------- drafts

def test_draft_accepts_details_in_any_order_and_reports_missing():
    """Details can arrive in any order; missing fields are listed in asking order."""
    draft = booking.BookingDraft()
    accepted, rejected = booking.apply_draft_updates(draft, {"car_make": "Honda", "phone": "98765 43210"}, NOW)
    assert set(accepted) == {"car_make", "phone"} and rejected == {}
    # The slot is always asked for last (preferred date/time).
    assert draft.missing_fields() == ["services", "customer_name", "car_model", "slot_id"]


def test_updating_slot_keeps_other_details():
    """Changing only the slot keeps the name, phone, car and services."""
    draft = complete_draft("S08")
    accepted, rejected = booking.apply_draft_updates(draft, {"slot_id": "S09"}, NOW)
    assert accepted == ["slot_id"] and rejected == {}
    assert draft.slot_id == "S09" and draft.customer_name == "Asha Rao" and draft.services == ["Oil change"]


def test_draft_rejects_taken_slot_and_keeps_old_one():
    """Switching to a taken slot is rejected and the previous slot is kept."""
    draft = complete_draft("S08")
    _, rejected = booking.apply_draft_updates(draft, {"slot_id": "S02"}, NOW)
    assert "already booked" in rejected["slot_id"]
    assert draft.slot_id == "S08"


def test_draft_rejects_invalid_service():
    """An unknown service is rejected and nothing is stored."""
    draft = booking.BookingDraft()
    _, rejected = booking.apply_draft_updates(draft, {"services": ["unicorn polish"]}, NOW)
    assert "unicorn polish" in rejected["services"] and draft.services == []


def test_changing_services_revalidates_existing_slot():
    """Changing to a longer service clears a slot that no longer fits before closing."""
    draft = complete_draft("S09")  # Thu 15:30 is fine for an oil change
    _, rejected = booking.apply_draft_updates(draft, {"services": ["General service"]}, NOW)
    assert draft.slot_id is None and "no longer works" in rejected["slot_id"]


def test_loaner_only_for_services_longer_than_two_hours():
    """KB rule: a loaner can only be requested for services longer than 2 hours."""
    draft = complete_draft("S08", ["Oil change"])
    _, rejected = booking.apply_draft_updates(draft, {"loaner_requested": True}, NOW)
    assert "loaner_requested" in rejected and draft.loaner_requested is False

    draft = complete_draft("S08", ["General service"])
    accepted, _ = booking.apply_draft_updates(draft, {"loaner_requested": True}, NOW)
    assert "loaner_requested" in accepted and draft.loaner_requested is True


def test_fingerprint_changes_when_any_detail_changes():
    """The fingerprint changes when any detail changes (used to cancel old confirmations)."""
    draft = complete_draft()
    before = draft.fingerprint()
    booking.apply_draft_updates(draft, {"customer_name": "Asha R"}, NOW)
    assert draft.fingerprint() != before


def test_summary_contains_all_details():
    """The summary shows every detail, the date, start/finish time and price."""
    text = booking.format_summary(complete_draft("S08"))
    for expected in ["Asha Rao", "9876543210", "Honda City", "Oil change", "14 January 2027",
                     "1:00 PM", "1:45 PM", "₹2,500"]:
        assert expected in text


# ---------------------------------------------------------- creating bookings

def test_valid_booking_is_persisted_and_slot_marked_taken(temp_data_dir):
    """A booking is saved to bookings.json, the slot is marked taken and no longer offered."""
    result = booking.create_booking(complete_draft("S08"), NOW)
    assert result["success"] is True

    saved = json.loads((temp_data_dir / "bookings.json").read_text(encoding="utf-8"))
    assert len(saved) == 1 and saved[0]["reference"] == result["reference"]
    assert saved[0]["slot_id"] == "S08" and saved[0]["status"] == "confirmed"

    slot = booking.get_slot("S08")
    assert slot["available"] is False
    assert "S08" not in slot_ids(booking.find_available_slots(now=NOW))


def test_starter_slots_file_is_never_modified():
    """Booking changes data/slots.json only, never starter_data/slots.json."""
    original = booking.STARTER_SLOTS_FILE.read_text(encoding="utf-8")
    booking.create_booking(complete_draft("S08"), NOW)
    assert booking.STARTER_SLOTS_FILE.read_text(encoding="utf-8") == original


def test_reference_format_and_uniqueness():
    """References look like GM-YYYYMMDD-XXXX and are random enough to be unique."""
    ref = booking.generate_reference(set(), "2027-01-14")
    assert ref.startswith("GM-20270114-") and len(ref) == len("GM-20270114-ABCD")
    refs = {booking.generate_reference(set(), "2027-01-14") for _ in range(200)}
    assert len(refs) > 190  # random, effectively unique


def test_booking_an_unavailable_slot_fails(temp_data_dir):
    """A slot that is already taken can't be booked, and nothing is saved."""
    result = booking.create_booking(complete_draft("S02"), NOW)  # S02 is false in starter data
    assert result["success"] is False and "already booked" in result["reason"]
    assert json.loads((temp_data_dir / "bookings.json").read_text(encoding="utf-8")) == []


def test_double_booking_is_prevented(temp_data_dir):
    """Two customers booking the same slot: the first wins, the second is refused."""
    first = booking.create_booking(complete_draft("S10"), NOW)
    second_customer = complete_draft("S10")
    second_customer.customer_name = "Ravi Kumar"
    second = booking.create_booking(second_customer, NOW)
    assert first["success"] is True and second["success"] is False
    saved = json.loads((temp_data_dir / "bookings.json").read_text(encoding="utf-8"))
    assert [b["customer_name"] for b in saved] == ["Asha Rao"]


def test_existing_bookings_are_appended_not_overwritten(temp_data_dir):
    """New bookings are added to the file; earlier ones are kept."""
    booking.create_booking(complete_draft("S01"), NOW)
    booking.create_booking(complete_draft("S04"), NOW)
    saved = json.loads((temp_data_dir / "bookings.json").read_text(encoding="utf-8"))
    assert [b["slot_id"] for b in saved] == ["S01", "S04"]


def test_incomplete_draft_cannot_be_booked():
    """A draft with a missing detail (phone) can't be booked."""
    draft = complete_draft()
    draft.phone = None
    result = booking.create_booking(draft, NOW)
    assert result["success"] is False and "phone" in result["reason"]


def test_general_service_cannot_be_booked_past_closing():
    """The closing-time rule is enforced again at booking time, not just when listing."""
    result = booking.create_booking(complete_draft("S13", ["General service"]), NOW)
    assert result["success"] is False and "after closing" in result["reason"]


def test_reconcile_fixes_crash_between_the_two_writes(temp_data_dir):
    """Crash recovery: a saved booking whose slot still says 'available' is repaired."""
    # Simulate a crash: the booking was saved but slots.json was not updated.
    record = {"reference": "GM-20270111-TEST", "status": "confirmed", "slot_id": "S01"}
    booking.write_json_atomic(temp_data_dir / "bookings.json", [record])
    assert booking.get_slot("S01")["available"] is True

    # Even before repair, the slot is not offered (bookings.json is the truth).
    assert "S01" not in slot_ids(booking.find_available_slots(now=NOW))
    assert booking.reconcile_storage() == ["S01"]
    assert booking.get_slot("S01")["available"] is False
