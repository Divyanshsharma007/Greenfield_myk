"""
Slot availability: which appointment slots can be offered and booked, and why not.

Single responsibility: the scheduling rules. slot_problem() is the ONE place
that decides whether a slot is bookable; listing, drafting and booking all
call it, so they can never disagree.

Also here: recognising when a customer's message refers to a slot's day or
time, used to make sure a slot is chosen BY THE CUSTOMER, never by the model.
"""

from __future__ import annotations

import re
from datetime import datetime, time, timedelta
from typing import Any

from greenfield.booking.catalogue import (
    WEEKDAYS,
    get_opening_hours,
    get_services,
    normalize_services,
    total_duration_minutes,
)
from greenfield.booking.presentation import format_duration, format_time
from greenfield.booking.storage import booked_slot_ids, get_slot, load_bookings, load_slots


# ---------------------------------------------------------------------------
# Slot helpers
# ---------------------------------------------------------------------------

def slot_start(slot: dict[str, Any]) -> datetime:
    """The slot's start as a datetime: "2027-01-14" + "13:00" -> 2027-01-14 13:00."""
    return datetime.strptime(f"{slot['date']} {slot['time']}", "%Y-%m-%d %H:%M")


def daypart_of(slot: dict[str, Any]) -> str:
    """morning < 12:00 <= afternoon < 17:00 <= evening."""
    hour = slot_start(slot).hour
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"


def describe_slot(slot: dict[str, Any]) -> dict[str, Any]:
    """A bookable slot as sent to the model (adds a 12-hour time for display)."""
    start = slot_start(slot)
    return {"slot_id": slot["id"], "date": slot["date"], "day": slot["day"],
            "time": slot["time"], "time_12h": format_time(start), "available": True}


# ---------------------------------------------------------------------------
# The bookability rules
# ---------------------------------------------------------------------------

def slot_problem(
    slot: dict[str, Any],
    duration_minutes: int,
    taken_ids: set[str],
    now: datetime,
) -> str | None:
    """Return why a slot cannot be offered, or None if it is bookable."""
    start = slot_start(slot)
    # Rule 1: not already taken (flag in slots.json OR a booking in bookings.json).
    if not slot.get("available") or slot["id"] in taken_ids:
        return "already booked"
    # Rule 2: not in the past ("now" comes from the system clock, or the tests).
    if start <= now:
        return "in the past"

    # Rule 3: the dealership must be open that day (from the KB "Hours" section).
    weekday = WEEKDAYS[start.weekday()]
    hours = get_opening_hours().get(weekday)
    if hours is None:
        return f"the service department is closed on {weekday}"
    opens, closes = hours
    # Rule 4: the appointment can't start before opening time.
    if start.time() < opens:
        return f"starts before opening time ({opens.strftime('%I:%M %p').lstrip('0')})"

    # Rule 5: the WHOLE appointment (all services) must finish by closing time.
    # This is what enforces "a General service (3 hours) cannot end after closing".
    # Ending exactly at closing time is allowed (">" not ">=").
    end = start + timedelta(minutes=duration_minutes)
    closing = datetime.combine(start.date(), closes)
    if end > closing:
        return (
            f"an appointment of {format_duration(duration_minutes)} starting at "
            f"{format_time(start)} would end at {format_time(end)}, after closing "
            f"time ({format_time(closing)})"
        )
    return None   # all rules passed: the slot is bookable


def check_slot_for_draft(slot_id: str, services: list[str], now: datetime) -> str | None:
    """Why `slot_id` cannot be used for these services, or None if it can."""
    slot = get_slot(slot_id)
    if slot is None:
        return f"There is no slot with id {slot_id}."
    taken_ids = booked_slot_ids(load_bookings())
    # Same rules as listing and booking: see slot_problem().
    return slot_problem(slot, total_duration_minutes(services), taken_ids, now)


# ---------------------------------------------------------------------------
# Searching for slots
# ---------------------------------------------------------------------------

def parse_time_text(text: str) -> time:
    """'14:00', '2 PM', '2:30pm', '9am' -> time. Raises ValueError otherwise."""
    # "2:30 p.m." -> "2:30pm" so a few simple formats cover most spellings.
    cleaned = text.strip().lower().replace(".", "").replace(" ", "")
    for fmt in ("%H:%M", "%H:%M:%S", "%I%p", "%I:%M%p"):
        try:
            return datetime.strptime(cleaned, fmt).time()
        except ValueError:
            continue   # try the next format
    raise ValueError(f"'{text}' is not a valid time (use e.g. 14:00 or 2 PM).")


def find_available_slots(
    date_text: str | None = None,
    day: str | None = None,
    daypart: str | None = None,
    services: list[str] | None = None,
    time_text: str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Filter the schedule and explain the result.

    Returns available slots (earliest first), plus the matching slots that were
    excluded and why, so the bot can say *why* nothing fits instead of guessing.
    If `time_text` is given (the customer's preferred time), the result also says
    whether that EXACT slot is free; the other slots are returned as alternatives.
    """
    now = now or datetime.now()   # tests pass a fixed "now"; the app uses the real clock
    slots = load_slots()
    taken_ids = booked_slot_ids(load_bookings())
    schedule_dates = sorted({s["date"] for s in slots})   # every date that has slots

    # --- validate the filters -------------------------------------------
    # Every error is returned as data ({"ok": False, "error": ...}) instead of
    # raised, so the model can read it and explain it to the customer.
    valid_services, unknown_services = normalize_services(services or [])
    if unknown_services:
        return {"ok": False, "error": f"Unknown service(s): {', '.join(unknown_services)}.",
                "offered_services": list(get_services())}

    if date_text:
        # The date must be real (rejects e.g. "2027-02-30")...
        try:
            wanted_date = datetime.strptime(date_text, "%Y-%m-%d").date()
        except ValueError:
            return {"ok": False, "error": f"'{date_text}' is not a valid date (use YYYY-MM-DD)."}
        # ...not in the past...
        if wanted_date < now.date():
            return {"ok": False, "error": f"{date_text} is in the past. Today is {now.date().isoformat()}."}
        # ...consistent with the weekday, if one was given ("Friday the 14th")...
        real_day = WEEKDAYS[wanted_date.weekday()]
        if day and day.capitalize() != real_day:
            return {"ok": False, "error": f"{date_text} is a {real_day}, not a {day.capitalize()}. "
                                          "Ask the customer which they meant."}
        # ...and part of the published schedule.
        if date_text not in schedule_dates:
            return {"ok": True, "slots": [], "excluded": [],
                    "reason": f"No appointment slots are published for {date_text}. "
                              f"Published dates: {schedule_dates[0]} to {schedule_dates[-1]}."}

    if day and day.capitalize() not in WEEKDAYS:
        return {"ok": False, "error": f"'{day}' is not a day of the week."}
    if daypart and daypart.lower() not in {"morning", "afternoon", "evening"}:
        return {"ok": False, "error": "daypart must be morning, afternoon or evening."}
    # Normalise the preferred time to the slots.json format "HH:MM" (24-hour).
    wanted_time = None
    if time_text:
        try:
            wanted_time = parse_time_text(time_text).strftime("%H:%M")
        except ValueError as err:
            return {"ok": False, "error": str(err)}

    # --- filter ----------------------------------------------------------
    # With no services given, duration 0 means "just check the start time".
    duration = total_duration_minutes(valid_services) if valid_services else 0
    available: list[dict[str, Any]] = []   # slots the customer can book
    excluded: list[dict[str, Any]] = []    # matching slots that can't be booked, with the reason
    for slot in sorted(slots, key=slot_start):   # chronological, so [0] is the earliest
        # Skip slots that don't match the customer's filters at all.
        if date_text and slot["date"] != date_text:
            continue
        if day and slot["day"].lower() != day.lower():
            continue
        if daypart and daypart_of(slot) != daypart.lower():
            continue
        # The slot matches the filters: is it actually bookable?
        problem = slot_problem(slot, duration, taken_ids, now)
        if problem:
            excluded.append({"slot_id": slot["id"], "date": slot["date"], "day": slot["day"],
                             "time": slot["time"], "reason": problem})
        else:
            available.append(describe_slot(slot))

    result: dict[str, Any] = {
        "ok": True,
        "services_considered": valid_services,
        "total_duration": format_duration(duration) if duration else None,
        "slots": available,
        "earliest": available[0] if available else None,
        "excluded": excluded,
    }
    # If the schedule had several Thursdays, "Thursday" would be ambiguous.
    matched_dates = sorted({s["date"] for s in available})
    if day and len(matched_dates) > 1:
        result["note"] = f"{day.capitalize()} matches several dates ({', '.join(matched_dates)}). Ask which one."
    if not available:
        result["reason"] = (
            "No slot matches these filters." if not excluded
            else "Every matching slot is unsuitable (see 'excluded' for reasons)."
        )
    if wanted_time:
        # Add the yes/no answer for the customer's exact preferred time.
        result.update(check_requested_time(wanted_time, available, excluded))
    return result


def check_requested_time(wanted_time: str, available: list[dict], excluded: list[dict]) -> dict[str, Any]:
    """Is the customer's exact preferred time free? If not, say why."""
    exact = [s for s in available if s["time"] == wanted_time]
    if exact:
        return {"requested_time": wanted_time, "requested_time_available": True, "requested_slots": exact}
    # Not free: either a slot exists at that time but is excluded (taken, too
    # long, ...), or there is simply no slot at that time.
    blocked = [e for e in excluded if e["time"] == wanted_time]
    reason = blocked[0]["reason"] if blocked else "there is no appointment slot at that time"
    return {
        "requested_time": wanted_time,
        "requested_time_available": False,
        "requested_time_reason": reason,
        "instruction": "Tell the customer their preferred time is not available and why, then list "
                       "the slots in 'slots' as alternatives and let them choose. Do not pick one.",
    }


# ---------------------------------------------------------------------------
# Does the customer's message refer to a slot?
# ---------------------------------------------------------------------------

# A number counts as a time only with minutes ("3:30") or am/pm/o'clock ("3 pm"),
# so phone numbers, prices and dates are never mistaken for times.
#   group 1 = hour, group 2 = optional minutes, group 3 = optional am/pm/o'clock.
#   (?![\d:]) = the match must not be followed by another digit or colon, so we
#   don't match the first digits of a longer number.
TIME_IN_TEXT = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.|o'?clock)?(?![\d:])")
DAY_ABBREVIATIONS = {"Monday": ["mon"], "Tuesday": ["tue", "tues"], "Wednesday": ["wed"],
                     "Thursday": ["thu", "thur", "thurs"], "Friday": ["fri"],
                     "Saturday": ["sat"], "Sunday": ["sun"]}


def times_in_text(message: str) -> set[tuple[int, int]]:
    """All (hour, minute) times a message mentions, in 24-hour form.

    '1 PM' -> {(13, 0)}.  '3:30' (no am/pm) -> {(3, 30), (15, 30)}.  'noon' -> {(12, 0)}.
    """
    found: set[tuple[int, int]] = set()
    text = message.lower()
    if "noon" in text:
        found.add((12, 0))
    for hour_text, minute_text, suffix in TIME_IN_TEXT.findall(text):
        if not minute_text and not suffix:
            continue  # a bare number like "14" or "9876543210" is not a time
        hour, minute = int(hour_text), int(minute_text or 0)
        if hour > 23 or minute > 59:
            continue  # "25:00" or "9:75" is not a real time
        if suffix.startswith("a") and hour <= 12:
            found.add((hour % 12, minute))        # 12 AM -> 0, 9 AM -> 9
        elif suffix.startswith("p") and hour <= 12:
            found.add((hour % 12 + 12, minute))   # 12 PM -> 12, 1 PM -> 13
        else:  # "3:30" or "3 o'clock": could be morning or afternoon
            found.add((hour, minute))
            if hour < 12:
                found.add((hour + 12, minute))    # so "3:30" also matches 15:30
    return found


def weekdays_in_text(message: str) -> set[str]:
    """Weekday names (full or abbreviated) a message mentions: 'sat or sun?' -> {'Saturday', 'Sunday'}."""
    text = message.lower()
    found = set()
    for day in WEEKDAYS:
        words = [day.lower(), day.lower() + "s"] + DAY_ABBREVIATIONS.get(day, [])
        # "\b" = word boundary, so "sat" doesn't match inside "satisfied".
        if any(re.search(rf"\b{w}\b", text) for w in words):
            found.add(day)
    return found


def mentions_slot_time(message: str, slot: dict[str, Any]) -> bool:
    """True if the message mentions this slot's start time (e.g. "1 PM" for 13:00)."""
    start = slot_start(slot)
    return (start.hour, start.minute) in times_in_text(message)


def mentions_slot_day(message: str, slot: dict[str, Any]) -> bool:
    """True if the message names the slot's weekday or its date.

    'Thursday', 'thurs', '14th', '14 Jan', 'January 14', '2027-01-14', '14/01'.
    """
    text = message.lower()
    start = slot_start(slot)
    # Weekday name or abbreviation, as a whole word ("\b" = word boundary,
    # so "sat" doesn't match inside "satisfied").
    day_words = [slot["day"].lower()] + DAY_ABBREVIATIONS.get(slot["day"], [])
    if any(re.search(rf"\b{w}\b", text) for w in day_words):
        return True
    # Otherwise look for the date in common written forms.
    day_number, month_full = start.day, start.strftime("%B").lower()
    month = rf"(?:{month_full}|{month_full[:3]})"      # "january" or "jan"
    date_patterns = [
        rf"\b{day_number}(?:st|nd|rd|th)\b",           # "14th"
        rf"\b{day_number}\s*(?:of\s+)?{month}\b",      # "14 Jan", "14 of January"
        rf"\b{month}\s+{day_number}\b",                # "January 14"
        rf"\b0?{day_number}[/-]0?{start.month}\b",     # "14/01", "14-1"
        re.escape(slot["date"]),                       # "2027-01-14"
    ]
    return any(re.search(p, text) for p in date_patterns)
