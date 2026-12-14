"""
The service catalogue and opening hours, parsed from the knowledge base.

Single responsibility: turning KB text into STRUCTURED facts the booking
rules can calculate with (prices in rupees, durations in minutes, opening
times). Nothing here is hardcoded: edit knowledge_base.md and these follow.

Why not ask the RAG pipeline for prices? Retrieval is for answering free-form
questions; calculations (does a 3-hour service end before closing?) need exact,
deterministic numbers, so they are parsed directly from the same file.
"""

from __future__ import annotations

import re
from datetime import datetime, time

from greenfield.rag.loader import get_kb_sections, section_title

# Index 0 = Monday, matching Python's datetime.weekday() numbering.
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# Parsing helpers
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


def _parse_clock(text: str) -> time:
    """'8:00 AM' -> time(8, 0). Used for the opening-hours lines."""
    return datetime.strptime(text.strip(), "%I:%M %p").time()


# ---------------------------------------------------------------------------
# Services and opening hours
# ---------------------------------------------------------------------------

def get_services() -> dict[str, dict[str, int]]:
    """Read the 'Services & Pricing' table.

    Returns e.g. {"Oil change": {"price": 2500, "duration_minutes": 45}, ...}.
    To add a new service, add a row to the table in knowledge_base.md.
    """
    services: dict[str, dict[str, int]] = {}
    for section in get_kb_sections():
        if "pricing" not in section_title(section).lower():
            continue   # only the "Services & Pricing" section has the table
        for line in section.page_content.splitlines():
            # "| Oil change | ₹2,500 | 45 min |" -> ["Oil change", "₹2,500", "45 min"]
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            # Skip the header row and the '|----|' separator row.
            if len(cells) != 3 or cells[0].lower() == "service" or set(cells[0]) <= {"-", " "}:
                continue
            name, price, duration = cells
            services[name] = {"price": parse_price(price), "duration_minutes": parse_duration_minutes(duration)}
    return services


def get_opening_hours() -> dict[str, tuple[time, time] | None]:
    """Read the 'Hours' section into {weekday: (open, close)} or None if closed.

    Handles lines like '- Monday–Friday: 8:00 AM – 6:00 PM' and '- Sunday: Closed'.
    """
    hours: dict[str, tuple[time, time] | None] = {}
    for section in get_kb_sections():
        if section_title(section).lower() != "hours":
            continue
        for line in section.page_content.splitlines():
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


# ---------------------------------------------------------------------------
# Matching the customer's wording to official service names
# ---------------------------------------------------------------------------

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


def services_mentioned(text: str) -> set[str]:
    """Official service names a free-text sentence refers to.

    'How much is an oil change and a tyre rotation?' -> {'Oil change', 'Tyre rotation'}.
    Used by the FAQ cache, so a cached answer about one service is never
    reused for a question about another.
    """
    normalized = _normalize_service_text(text)
    found = set()
    # Check every official name and every nickname as a whole word/phrase.
    candidates = {n.lower(): n for n in get_services()}
    for phrase in [*candidates, *SERVICE_HINTS]:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}(?![a-z])", normalized):
            official = canonical_service(phrase)
            if official:
                found.add(official)
    return found


# ---------------------------------------------------------------------------
# Totals and policy rules that depend on the catalogue
# ---------------------------------------------------------------------------

def total_duration_minutes(services: list[str]) -> int:
    """Sum of the KB durations, e.g. Oil change (45) + AC (60) = 105 minutes."""
    catalogue = get_services()
    return sum(catalogue[s]["duration_minutes"] for s in services)


def total_price(services: list[str]) -> int:
    """Sum of the KB prices (in rupees) for the given official service names."""
    catalogue = get_services()
    return sum(catalogue[s]["price"] for s in services)


def loaner_allowed(services: list[str]) -> bool:
    """KB: free loaners only for services longer than 2 hours."""
    catalogue = get_services()
    # At least one booked service must individually be longer than 120 minutes
    # (in the current KB that means General service).
    return any(catalogue[s]["duration_minutes"] > 120 for s in services)
