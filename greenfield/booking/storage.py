"""
JSON storage for slots and bookings: safe file writes and crash recovery.

Single responsibility: everything that touches data/slots.json and
data/bookings.json on disk. The rules about WHICH slot may be booked live in
availability.py; this module only reads and writes.

Safety measures:
  * the supplied starter_data/slots.json is never modified (we work on a copy)
  * every write is atomic (temp file + os.replace), so files are never half-written
  * a FileLock serialises bookings across threads AND processes
"""

from __future__ import annotations

import shutil      # copying the starter slots file
from pathlib import Path
from typing import Any

# filelock gives a lock that works across threads AND separate processes
# (e.g. two uvicorn workers), unlike threading.Lock.
from filelock import FileLock

from greenfield import config
# Atomic file helpers (shared with the vector index); re-exported from here
# because they are part of how booking data is stored.
from greenfield.common.files import read_json, write_json_atomic

# Runtime data folder. A module variable (not a constant inside functions) so
# the tests can point it at a temporary folder with monkeypatch.
DATA_DIR: Path = config.DEFAULT_DATA_DIR

# Re-exported so callers (and tests) can find the supplied file in one place.
STARTER_SLOTS_FILE = config.STARTER_SLOTS_FILE


# The runtime paths are functions (not constants) so they always use the
# CURRENT value of DATA_DIR, also after a test has monkeypatched it.

def runtime_slots_file() -> Path:
    """Working copy of slots.json that we are allowed to modify."""
    return DATA_DIR / "slots.json"


def bookings_file() -> Path:
    """Where confirmed bookings are stored (a JSON list of booking records)."""
    return DATA_DIR / "bookings.json"


def lock_file() -> Path:
    """Empty marker file used by FileLock; whoever holds it may write bookings."""
    return DATA_DIR / ".booking.lock"


def vector_index_dir() -> Path:
    """Folder where the FAISS index of the knowledge base is saved (rebuildable cache)."""
    return DATA_DIR / "vector_index"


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
    return read_json(runtime_slots_file())["slots"]


def load_bookings() -> list[dict[str, Any]]:
    """All booking records saved so far."""
    ensure_data_files()
    return read_json(bookings_file())


def booked_slot_ids(bookings: list[dict[str, Any]]) -> set[str]:
    """Slot ids that already have a confirmed booking.

    Used as a second, independent "is it taken?" check next to the
    'available' flag in slots.json (see reconcile_storage for why).
    """
    return {b["slot_id"] for b in bookings if b.get("status") == "confirmed"}


def get_slot(slot_id: str) -> dict[str, Any] | None:
    """Find a slot by id (case-insensitive, e.g. 's08' -> S08), or None."""
    for slot in load_slots():
        if slot["id"].upper() == slot_id.strip().upper():
            return slot
    return None


def schedule_date_range() -> tuple[str, str]:
    """First and last dates in the published schedule (for the system prompt)."""
    dates = sorted({s["date"] for s in load_slots()})
    return dates[0], dates[-1]


def reconcile_storage() -> list[str]:
    """Repair slots.json if a crash happened between the two booking writes.

    A booking writes bookings.json FIRST and slots.json SECOND. If the
    process dies in between, a confirmed booking exists but its slot still
    says available. bookings.json is the source of truth, so we mark those
    slots unavailable again. Returns the slot ids that were fixed.
    """
    ensure_data_files()
    # Same lock as create_booking, so we never repair while a booking is half-done.
    with FileLock(str(lock_file()), timeout=10):
        slots_doc = read_json(runtime_slots_file())
        taken = booked_slot_ids(read_json(bookings_file()))
        fixed = []
        for slot in slots_doc["slots"]:
            if slot["id"] in taken and slot["available"]:
                slot["available"] = False
                fixed.append(slot["id"])
        if fixed:   # only rewrite the file if something actually changed
            write_json_atomic(runtime_slots_file(), slots_doc)
    return fixed
