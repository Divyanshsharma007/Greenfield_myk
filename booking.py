"""
Business logic for the Greenfield Motors service-booking chatbot.

Everything that must be *correct* lives here, in plain deterministic Python:
  * reading and searching the knowledge base (knowledge_base.md)
  * reading appointment slots and filtering availability (slots.json)
  * validating services, durations, opening hours and customer details
  * the booking draft that is filled in over several chat turns
  * creating bookings safely (file lock + atomic writes, no double booking)

The LLM never touches these files directly. It can only *ask* for these
functions to run (via tool calls in app.py), and every request is validated here.

This file does not import anything from app.py, LangChain or Gemini. That
separation is deliberate: the business rules can be tested (and explained)
without any AI involved.
"""

# Lets us write type hints like `str | None` and `list[str]` everywhere,
# and refer to classes before they are defined.
from __future__ import annotations

import json        # reading/writing slots.json and bookings.json
import os          # os.replace (atomic rename), os.fsync (flush to disk)
import re          # regular expressions for parsing text
import secrets     # cryptographically random choice for booking references
import shutil      # copying the starter slots file
import tempfile    # temporary files for atomic writes
from dataclasses import asdict, dataclass, field
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any

# filelock gives a lock that works across threads AND separate processes
# (e.g. two uvicorn workers), unlike threading.Lock.
from filelock import FileLock

# ---------------------------------------------------------------------------
# File locations
# ---------------------------------------------------------------------------
# These are module-level variables (not hardcoded inside functions) so the
# tests can point them at a temporary folder with monkeypatch.

# Folder that contains this file (the project root), whatever the current
# working directory is when the server is started.
BASE_DIR = Path(__file__).resolve().parent
STARTER_DIR = BASE_DIR / "starter_data"   # supplied data: read-only for us
DATA_DIR = BASE_DIR / "data"              # runtime data: created and modified by the app

KB_FILE = STARTER_DIR / "knowledge_base.md"
STARTER_SLOTS_FILE = STARTER_DIR / "slots.json"

# Index 0 = Monday, matching Python's datetime.weekday() numbering.
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# The three runtime paths are functions (not constants) so they always use the
# CURRENT value of DATA_DIR. If they were constants, monkeypatching DATA_DIR
# in the tests would not affect them.

def runtime_slots_file() -> Path:
    """Working copy of slots.json that we are allowed to modify.

    The supplied starter_data/slots.json is never written to. On first run it
    is copied here, and booked slots are marked unavailable in this copy.
    """
    return DATA_DIR / "slots.json"


def bookings_file() -> Path:
    """Where confirmed bookings are stored (a JSON list of booking records)."""
    return DATA_DIR / "bookings.json"


def lock_file() -> Path:
    """Empty marker file used by FileLock; whoever holds it may write bookings."""
    return DATA_DIR / ".booking.lock"


# ===========================================================================
# 1. KNOWLEDGE BASE
# ===========================================================================

@dataclass
class Section:
    """One '## Heading' section of knowledge_base.md."""
    title: str     # the heading text, e.g. "Loaner Cars"
    content: str   # everything under the heading until the next '## '


def load_kb_text() -> str:
    """Read the whole knowledge base file.

    Read on every call (no caching) so edits to knowledge_base.md take effect
    without restarting the server. The file is tiny, so this is cheap.
    """
    return KB_FILE.read_text(encoding="utf-8")


def parse_kb_sections(markdown: str) -> list[Section]:
    """Split the Markdown file into sections at every '## ' heading.

    The knowledge base is small and already organised by topic, so a heading
    is a natural, meaningful chunk. No embeddings needed.
    """
    sections: list[Section] = []
    current_title: str | None = None    # heading of the section being collected
    current_lines: list[str] = []       # its body lines so far

    for line in markdown.splitlines():
        if line.startswith("## "):
            # A new heading starts: save the previous section (if any) first.
            if current_title is not None:
                sections.append(Section(current_title, "\n".join(current_lines).strip()))
            current_title = line[3:].strip()   # drop the leading "## "
            current_lines = []
        elif current_title is not None:
            # Body line of the current section. Lines before the first '## '
            # (the '# Greenfield Motors' title) are ignored.
            current_lines.append(line)

    # The last section has no following heading, so save it after the loop.
    if current_title is not None:
        sections.append(Section(current_title, "\n".join(current_lines).strip()))
    return sections


def get_kb_sections() -> list[Section]:
    """Convenience wrapper: read the file and split it into sections."""
    return parse_kb_sections(load_kb_text())


# Extra words that point to a section even if they do not literally appear in
# it (e.g. a customer asks "when do you open?" but the section says "Hours").
# Keys are section titles in lowercase. Unknown titles are simply ignored, so
# adding a new KB section still works through plain word matching.
SECTION_SYNONYMS: dict[str, set[str]] = {
    "hours": {"open", "opening", "close", "closing", "closed", "timing", "timings", "time",
              "hour", "when", "weekend", "today", "tomorrow", "working", "holiday"},
    "services & pricing": {"price", "prices", "cost", "costs", "much", "charge", "charges",
                           "fee", "fees", "rate", "rates", "rupee", "rupees", "long", "duration",
                           "take", "takes", "offer", "offered", "service", "services",
                           "oil", "tyre", "tire", "brake", "brakes", "wash", "ac", "general"},
    "loaner cars": {"loaner", "loaners", "courtesy", "replacement", "rental", "substitute",
                    "borrow", "spare", "licence", "license"},
    "waiting area": {"wait", "waiting", "wifi", "wi-fi", "internet", "coffee", "tea",
                     "kids", "children", "lounge", "sit"},
    "cancellation policy": {"cancel", "cancellation", "cancelling", "canceling", "reschedule",
                            "noshow", "no-show", "penalty", "refund"},
    "pick-up & drop": {"pickup", "pick", "drop", "collect", "collection", "deliver",
                       "delivery", "home", "km", "distance"},
    "payment": {"pay", "payment", "payments", "upi", "card", "cards", "credit", "debit",
                "cash", "gpay", "paytm"},
    "contact": {"phone", "contact", "call", "number", "reach", "telephone", "email"},
}

# Words that carry no topic meaning. "car", "service" etc. are here because
# they appear almost everywhere in a car-service KB and would match everything.
STOPWORDS = {
    "a", "an", "the", "is", "are", "am", "do", "does", "did", "you", "your", "i", "me", "my",
    "we", "our", "to", "of", "for", "in", "on", "at", "and", "or", "can", "could", "will",
    "would", "should", "what", "which", "who", "how", "there", "any", "it", "this", "that",
    "be", "with", "have", "has", "get", "if", "about", "please", "tell", "know", "want",
    "need", "car", "cars", "vehicle", "greenfield", "motors", "dealership", "hi", "hello",
    "thanks", "much", "also", "up", "from", "by", "so", "as", "not", "no", "yes",
}


def tokenize(text: str) -> list[str]:
    """Lowercase words with a very light plural strip ('brakes' -> 'brake')."""
    # Words are runs of letters, digits or hyphens ("wi-fi", "no-show", "10").
    words = re.findall(r"[a-z0-9\-]+", text.lower())
    tokens = []
    for word in words:
        word = word.strip("-")   # "--" separators in tables become empty and are dropped
        # Crude singular form so "brakes" matches "brake". Words of 3 letters
        # or fewer ("bus", "gas") and words ending in "ss" ("glass") are kept.
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        if word:
            tokens.append(word)
    return tokens


def _strip_plural(words: set[str]) -> set[str]:
    """Apply the same singular rule to a set of synonyms, so both sides match."""
    return {tokenize(w)[0] for w in words if tokenize(w)}


def score_section(query_tokens: set[str], section: Section) -> int:
    """Keyword-overlap score between a question and one KB section.

    A match on the heading or a synonym counts more (3) than a match on the
    body text (1), because headings describe what the section is about.
    """
    body_tokens = set(tokenize(section.content))
    # "Title tokens" = words of the heading + that section's synonyms.
    title_tokens = set(tokenize(section.title)) | _strip_plural(
        SECTION_SYNONYMS.get(section.title.lower(), set())
    )
    score = 0
    for token in query_tokens:
        if token in title_tokens:
            score += 3     # strong signal: the question is ABOUT this topic
        elif token in body_tokens:
            score += 1     # weak signal: the word just appears in the text
    return score


def contact_phone() -> str:
    """Dealership phone number, read from the KB 'Contact' section."""
    for section in get_kb_sections():
        # Matches the KB's phone format, e.g. 080-1234-5678.
        match = re.search(r"\d{3}-\d{4}-\d{4}", section.content)
        if section.title.lower() == "contact" and match:
            return match.group(0)
    return "the dealership"  # only if the KB has no phone number at all


def fallback_message() -> str:
    """The exact sentence the bot uses when the KB does not have the answer.

    Change this one function to change the "I don't know" wording everywhere:
    the system prompt, the tool results and the tests all call it.
    """
    return (
        "I don't have that information in our dealership knowledge base. "
        f"Please contact Greenfield Motors at {contact_phone()} for confirmation."
    )


def search_knowledge_base(query: str, max_sections: int = 3) -> dict[str, Any]:
    """Return the KB sections most relevant to `query`.

    The result says explicitly when nothing relevant was found, so the model
    is pushed towards the fallback answer instead of guessing.
    """
    # 1. Turn the question into meaningful keywords.
    query_tokens = {t for t in tokenize(query) if t not in STOPWORDS}
    # 2. Score every section against those keywords.
    scored = [(score_section(query_tokens, s), s) for s in get_kb_sections()]
    # 3. Keep sections with any overlap, best first, at most `max_sections`.
    relevant = [(score, s) for score, s in scored if score > 0]
    relevant.sort(key=lambda pair: pair[0], reverse=True)
    top = relevant[:max_sections]

    if not top:
        # Nothing matched: tell the model plainly to use the fallback sentence.
        return {
            "found": False,
            "sections": [],
            "instruction": f"The knowledge base does not cover this. Reply with: {fallback_message()}",
        }
    # Something matched, but a loose keyword match may still not answer the
    # question, so the instruction repeats the "only these facts" rule.
    return {
        "found": True,
        "sections": [{"title": s.title, "content": s.content} for _, s in top],
        "instruction": (
            "Answer ONLY with facts written in these sections. If they do not "
            f"explicitly answer the question, reply with: {fallback_message()}"
        ),
    }


# ---------------------------------------------------------------------------
# Services and opening hours, both parsed from the KB (never hardcoded)
# ---------------------------------------------------------------------------

def parse_duration_minutes(text: str) -> int:
    """'45 min' -> 45, '1 hour' -> 60, '3 hours' -> 180."""
    # Group 1 = the number (decimals allowed, e.g. "1.5 hours"), group 2 = the unit.
    match = re.match(r"\s*(\d+(?:\.\d+)?)\s*(min|minute|minutes|hour|hours|hr|hrs)\b", text.lower())
    if not match:
        raise ValueError(f"Cannot parse duration: {text!r}")
    amount = float(match.group(1))
    # Hours are converted to minutes; minutes are used as they are.
    return int(amount * 60) if match.group(2).startswith(("hour", "hr")) else int(amount)


def parse_price(text: str) -> int:
    """'₹2,500' -> 2500."""
    digits = re.sub(r"[^\d]", "", text)   # remove ₹, commas, spaces: keep digits only
    if not digits:
        raise ValueError(f"Cannot parse price: {text!r}")
    return int(digits)


def get_services() -> dict[str, dict[str, int]]:
    """Read the 'Services & Pricing' table.

    Returns e.g. {"Oil change": {"price": 2500, "duration_minutes": 45}, ...}.
    To add a new service, add a row to the table in knowledge_base.md.
    """
    services: dict[str, dict[str, int]] = {}
    for section in get_kb_sections():
        if "pricing" not in section.title.lower():
            continue   # only the "Services & Pricing" section has the table
        for line in section.content.splitlines():
            # "| Oil change | ₹2,500 | 45 min |" -> ["Oil change", "₹2,500", "45 min"]
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            # Skip the header row and the '|----|' separator row.
            if len(cells) != 3 or cells[0].lower() == "service" or set(cells[0]) <= {"-", " "}:
                continue
            name, price, duration = cells
            services[name] = {"price": parse_price(price), "duration_minutes": parse_duration_minutes(duration)}
    return services


def _parse_clock(text: str) -> time:
    """'8:00 AM' -> time(8, 0). Used for the opening-hours lines."""
    return datetime.strptime(text.strip(), "%I:%M %p").time()


def get_opening_hours() -> dict[str, tuple[time, time] | None]:
    """Read the 'Hours' section into {weekday: (open, close)} or None if closed.

    Handles lines like '- Monday–Friday: 8:00 AM – 6:00 PM' and '- Sunday: Closed'.
    """
    hours: dict[str, tuple[time, time] | None] = {}
    for section in get_kb_sections():
        if section.title.lower() != "hours":
            continue
        for line in section.content.splitlines():
            # Group 1 = first day, group 2 = optional last day of a range
            # (separated by an en dash "–" or a hyphen), group 3 = the times.
            match = re.match(r"-\s*(\w+)(?:\s*[–-]\s*(\w+))?:\s*(.+)", line.strip())
            if not match:
                continue
            first_day, last_day, value = match.groups()
            start = WEEKDAYS.index(first_day)
            end = WEEKDAYS.index(last_day) if last_day else start   # single day -> range of one
            if value.strip().lower() == "closed":
                times = None
            else:
                # "8:00 AM – 6:00 PM" -> ("8:00 AM", "6:00 PM")
                open_text, close_text = re.split(r"\s*[–-]\s*", value.strip())
                times = (_parse_clock(open_text), _parse_clock(close_text))
            # Give every day in the range (e.g. Monday..Friday) the same hours.
            for day in WEEKDAYS[start:end + 1]:
                hours[day] = times
    return hours


# Common ways customers refer to a service -> a word that appears in the
# official KB service name. Matching is done against the live KB names, so if
# the KB renames a service these hints simply stop matching (no wrong data).
SERVICE_HINTS: dict[str, str] = {
    "oil": "oil change",
    "tyre": "tyre rotation", "tire": "tyre rotation", "rotation": "tyre rotation",
    "brake": "brake inspection", "brakes": "brake inspection",
    "wash": "full car wash", "car wash": "full car wash", "cleaning": "full car wash",
    "general": "general service", "full service": "general service", "servicing": "general service",
    "ac": "ac check & refill", "a/c": "ac check & refill", "air conditioning": "ac check & refill",
    "ac service": "ac check & refill", "ac check": "ac check & refill", "ac refill": "ac check & refill",
}


def _normalize_service_text(text: str) -> str:
    """Lowercase, US 'tire' -> KB 'tyre', 'and' -> '&', collapse spaces."""
    text = text.lower().replace("tire", "tyre").replace(" and ", " & ")
    return re.sub(r"\s+", " ", text).strip()


def canonical_service(name: str) -> str | None:
    """Map a customer's wording to the official KB service name, or None.

    'oil change', 'Oil Change', 'oil' -> 'Oil change'.  'Paint job' -> None.
    """
    # {"oil change": "Oil change", ...}: lowercase lookup -> official spelling.
    official = {n.lower(): n for n in get_services()}
    text = _normalize_service_text(name)
    # 1. Exact match (ignoring case).
    if text in official:
        return official[text]
    # 2. A known nickname, e.g. "oil" or "brakes".
    hint = SERVICE_HINTS.get(text)
    if hint and hint in official:
        return official[hint]
    # 3. Allow small variations such as "oil change service" or "general service package".
    for lower_name, real_name in official.items():
        if lower_name in text:
            return real_name
    # 4. Not a service we offer. The caller reports it; we never guess.
    return None


def normalize_services(names: list[str]) -> tuple[list[str], list[str]]:
    """Split requested services into (valid official names, unknown names)."""
    valid: list[str] = []
    unknown: list[str] = []
    for name in names:
        official = canonical_service(name)
        if official is None:
            unknown.append(name)
        elif official not in valid:  # ignore duplicates like ["oil", "oil change"]
            valid.append(official)
    return valid, unknown


def total_duration_minutes(services: list[str]) -> int:
    """Sum of the KB durations, e.g. Oil change (45) + AC (60) = 105 minutes.

    Expects official names (from normalize_services); a slot is long enough
    only if this whole duration fits before closing time.
    """
    catalogue = get_services()
    return sum(catalogue[s]["duration_minutes"] for s in services)


def total_price(services: list[str]) -> int:
    """Sum of the KB prices (in rupees) for the given official service names."""
    catalogue = get_services()
    return sum(catalogue[s]["price"] for s in services)


# ===========================================================================
# 2. JSON STORAGE (slots + bookings)
# ===========================================================================

def _read_json(path: Path) -> Any:
    """Read and parse one JSON file."""
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON so the file is never left half-written.

    We write to a temporary file in the same folder, flush it to disk, then
    os.replace() it over the real file. os.replace is atomic: readers see
    either the old file or the new one, never a partial one.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # The temp file must be in the SAME folder: os.replace is only atomic
    # within one file system.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            # ensure_ascii=False keeps "₹" readable instead of "₹".
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()              # Python buffer -> operating system
            os.fsync(f.fileno())   # operating system -> physical disk
        os.replace(tmp_name, path)  # the atomic swap
    except BaseException:
        # Something failed (even Ctrl+C): delete the temp file, keep the old
        # real file untouched, and re-raise the error.
        if os.path.exists(tmp_name):
            os.remove(tmp_name)
        raise


def ensure_data_files() -> None:
    """Create data/slots.json (copy of starter data) and data/bookings.json if missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not runtime_slots_file().exists():
        # First run (or after deleting data/): start from the supplied schedule.
        shutil.copyfile(STARTER_SLOTS_FILE, runtime_slots_file())
    if not bookings_file().exists():
        write_json_atomic(bookings_file(), [])   # no bookings yet


def load_slots() -> list[dict[str, Any]]:
    """All slots from the working copy, e.g. {"id": "S01", "date": ..., "available": true}."""
    ensure_data_files()
    return _read_json(runtime_slots_file())["slots"]


def load_bookings() -> list[dict[str, Any]]:
    """All booking records saved so far."""
    ensure_data_files()
    return _read_json(bookings_file())


def booked_slot_ids(bookings: list[dict[str, Any]]) -> set[str]:
    """Slot ids that already have a confirmed booking.

    Used as a second, independent "is it taken?" check next to the
    'available' flag in slots.json (see reconcile_storage for why).
    """
    return {b["slot_id"] for b in bookings if b.get("status") == "confirmed"}


def reconcile_storage() -> list[str]:
    """Repair slots.json if a crash happened between the two writes.

    A booking writes bookings.json FIRST and slots.json SECOND. If the
    process dies in between, a confirmed booking exists but its slot still
    says available. bookings.json is the source of truth, so we mark those
    slots unavailable again. Returns the slot ids that were fixed.

    Even before this runs, availability checks treat booked slot ids as taken,
    so an inconsistent file can never lead to a double booking.
    """
    ensure_data_files()
    # Same lock as create_booking, so we never repair while a booking is half-done.
    with FileLock(str(lock_file()), timeout=10):
        slots_doc = _read_json(runtime_slots_file())
        taken = booked_slot_ids(_read_json(bookings_file()))
        fixed = []
        for slot in slots_doc["slots"]:
            if slot["id"] in taken and slot["available"]:
                slot["available"] = False
                fixed.append(slot["id"])
        if fixed:   # only rewrite the file if something actually changed
            write_json_atomic(runtime_slots_file(), slots_doc)
    return fixed


# ===========================================================================
# 3. AVAILABILITY
# ===========================================================================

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


def slot_problem(
    slot: dict[str, Any],
    duration_minutes: int,
    taken_ids: set[str],
    now: datetime,
) -> str | None:
    """Return why a slot cannot be offered, or None if it is bookable.

    This one function is used both when *listing* slots and when *booking*,
    so the two can never disagree.
    """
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
            return {"ok": False, "error": f"{date_text} is a {real_day}, not a {day.capitalize()}. Ask the customer which they meant."}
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


def describe_slot(slot: dict[str, Any]) -> dict[str, Any]:
    """A bookable slot as sent to the model (adds a 12-hour time for display)."""
    start = slot_start(slot)
    return {"slot_id": slot["id"], "date": slot["date"], "day": slot["day"],
            "time": slot["time"], "time_12h": format_time(start), "available": True}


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


# ---------------------------------------------------------------------------
# Does the customer's message refer to a slot? Used to make sure a slot is
# only ever chosen BY THE CUSTOMER, never picked by the model on its own.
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


def get_slot(slot_id: str) -> dict[str, Any] | None:
    """Find a slot by id (case-insensitive, e.g. 's08' -> S08), or None."""
    for slot in load_slots():
        if slot["id"].upper() == slot_id.strip().upper():
            return slot
    return None


# ===========================================================================
# 4. CUSTOMER DETAIL VALIDATION
# ===========================================================================
# Each validator returns a cleaned value or raises ValueError with a message
# that is safe to show to the customer (the model passes it on).

def validate_name(name: str) -> str:
    """Return a cleaned name or raise ValueError."""
    cleaned = re.sub(r"\s+", " ", name).strip()   # "  asha   rao " -> "asha rao"
    if not 2 <= len(cleaned) <= 60:
        raise ValueError("Name should be between 2 and 60 characters.")
    # Must start with a letter; then letters, spaces, . ' - only (rejects "R2D2").
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'\-]*", cleaned):
        raise ValueError("Name should contain only letters, spaces, dots, hyphens or apostrophes.")
    # Capitalise all-lowercase input ("asha rao" -> "Asha Rao"); otherwise keep
    # the customer's own capitalisation (e.g. "McDonald").
    return cleaned.title() if cleaned.islower() else cleaned


def validate_phone(phone: str) -> str:
    """Return a 10-digit Indian phone number or raise ValueError.

    Accepts '+91 98765 43210', '098765-43210', '9876543210', etc.
    """
    digits = re.sub(r"\D", "", phone)   # keep digits only ("\D" = any non-digit)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]             # drop the +91 country code
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]             # drop the leading trunk 0
    if len(digits) != 10:
        raise ValueError("Phone number should have 10 digits (e.g. 98765 43210).")
    if len(set(digits)) == 1:
        raise ValueError("That doesn't look like a real phone number.")   # e.g. 0000000000
    return digits


def validate_vehicle_text(value: str, label: str) -> str:
    """Car make or model: short free text (we don't keep a list of car brands)."""
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not 1 <= len(cleaned) <= 40:
        raise ValueError(f"{label} should be between 1 and 40 characters.")
    # Letters, digits, spaces, dots and hyphens ("i20", "Grand i10 Nios", "C-Class").
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .\-]*", cleaned):
        raise ValueError(f"{label} contains unexpected characters.")
    return cleaned


# ===========================================================================
# 5. BOOKING DRAFT
# ===========================================================================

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


def loaner_allowed(services: list[str]) -> bool:
    """KB: free loaners only for services longer than 2 hours."""
    catalogue = get_services()
    # At least one booked service must individually be longer than 120 minutes
    # (in the current KB that means General service).
    return any(catalogue[s]["duration_minutes"] > 120 for s in services)


def check_slot_for_draft(slot_id: str, services: list[str], now: datetime) -> str | None:
    """Why `slot_id` cannot be used for these services, or None if it can."""
    slot = get_slot(slot_id)
    if slot is None:
        return f"There is no slot with id {slot_id}."
    taken_ids = booked_slot_ids(load_bookings())
    # Same rules as listing and booking: see slot_problem().
    return slot_problem(slot, total_duration_minutes(services), taken_ids, now)


def apply_draft_updates(
    draft: BookingDraft,
    updates: dict[str, Any],
    now: datetime | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Validate and apply new/corrected details to the draft.

    Only fields present in `updates` are touched, so changing the time keeps
    the name, phone, car and services. Invalid values are rejected with a
    reason and the old value is kept.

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
            rejected["slot_id"] = f"The chosen slot {draft.slot_id} no longer works: {problem}. Please pick another slot."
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


# ===========================================================================
# 6. FORMATTING
# ===========================================================================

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
    """Indian digit grouping: 12500 -> '₹12,500'."""
    text = str(amount)
    if len(text) > 3:
        # Indian grouping: the last 3 digits, then groups of 2 (1,23,456).
        head, tail = text[:-3], text[-3:]
        # Split `head` into groups of 2 digits counted from the right.
        head = ",".join(re.findall(r"\d{1,2}(?=(?:\d{2})*$)", head))
        text = f"{head},{tail}"
    return f"₹{text}"


def format_summary(draft: BookingDraft, reference: str | None = None) -> str:
    """Human-readable booking summary built from validated data only.

    The chat UI shows this text in the summary card, so the customer confirms
    exactly what will be saved (not the model's paraphrase of it).
    """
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


# ===========================================================================
# 7. CREATING A BOOKING
# ===========================================================================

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
    """Persist a confirmed booking. The ONLY function that writes bookings.

    Callers (app.py) must already have checked that the customer confirmed.
    This function re-checks everything that can change between turns, inside
    a file lock, so two customers can never get the same slot:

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

    ensure_data_files()
    # step 1: only one booking at a time, across threads and processes.
    # timeout=10: if another booking holds the lock for >10 s, raise instead of hanging.
    with FileLock(str(lock_file()), timeout=10):
        # step 2: read fresh copies INSIDE the lock. Data read earlier (e.g.
        # when the summary was shown) may be out of date by now.
        slots_doc = _read_json(runtime_slots_file())
        bookings = _read_json(bookings_file())
        taken_ids = booked_slot_ids(bookings)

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
        # first because it is the source of truth; see reconcile_storage().
        write_json_atomic(bookings_file(), bookings + [record])    # step 5
        slot["available"] = False
        write_json_atomic(runtime_slots_file(), slots_doc)         # step 6
    # step 7: leaving the `with` block releases the lock (even after an error).

    return {"success": True, "reference": reference, "booking": record,
            "summary": format_summary(draft, reference)}


def schedule_date_range() -> tuple[str, str]:
    """First and last dates in the published schedule (for the system prompt)."""
    dates = sorted({s["date"] for s in load_slots()})
    return dates[0], dates[-1]
