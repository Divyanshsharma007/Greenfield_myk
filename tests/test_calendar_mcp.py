"""
Calendar sync over MCP: the event arguments, a real stdio round-trip with a
fake MCP server, failure handling, and the hook in the chat service.
"""

import json
import re
import sys
from pathlib import Path

from greenfield.config import Settings
from greenfield.container import build_calendar_sync, build_chat_service
from greenfield.integrations import CalendarSync, event_for_booking, event_id_for
from greenfield.integrations.calendar_mcp import server_environment
from test_agent import ALL_DETAILS, FakeGemini, call, saved_bookings, session_with_summary, text, turn

FAKE_SERVER = Path(__file__).with_name("fake_calendar_mcp.py")

RECORD = {
    "reference": "GM-20270114-7KQ3", "status": "confirmed", "created_at": "2027-01-10T10:00:00",
    "customer_name": "Asha Rao", "phone": "9876543210", "car_make": "Honda", "car_model": "City",
    "services": ["Oil Change", "Wheel Alignment"], "total_duration_minutes": 105,
    "estimated_price": 4300, "loaner_requested": False, "slot_id": "S08",
    "date": "2027-01-14", "day": "Thursday", "time": "13:00",
}


def fake_sync(tmp_path, **kwargs) -> tuple[CalendarSync, Path]:
    """A CalendarSync that talks to tests/fake_calendar_mcp.py over real stdio."""
    out = tmp_path / "events.jsonl"
    env = server_environment({"FAKE_CALENDAR_OUT": str(out)})
    return CalendarSync(sys.executable, [str(FAKE_SERVER)], env=env, timeout=30, **kwargs), out


def events(out: Path) -> list[dict]:
    return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []


# ------------------------------------------------------------ event arguments

def test_event_matches_the_booking():
    event = event_for_booking(RECORD, "primary", "Asia/Kolkata")
    assert event["calendarId"] == "primary" and event["timeZone"] == "Asia/Kolkata"
    assert event["start"] == "2027-01-14T13:00:00"
    assert event["end"] == "2027-01-14T14:45:00"           # 105 minutes later
    assert "GM-20270114-7KQ3" in event["summary"] and "Oil Change" in event["summary"]
    assert "Asha Rao" in event["description"] and "Honda City" in event["description"]


def test_event_leaves_out_the_phone_number():
    assert "9876543210" not in json.dumps(event_for_booking(RECORD, "primary", "Asia/Kolkata"))


def test_event_id_is_stable_and_valid_for_google():
    event_id = event_id_for("GM-20270114-7KQ3")
    assert event_id == event_id_for("GM-20270114-7KQ3") != event_id_for("GM-20270114-7KQ4")
    assert re.fullmatch(r"[a-v0-9]{5,1024}", event_id)     # Google's base32hex rule


def test_child_process_never_gets_the_gemini_key(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setenv("GOOGLE_OAUTH_CREDENTIALS", "C:/keys/oauth.json")
    env = server_environment()
    assert "GEMINI_API_KEY" not in env and "secret-key" not in env.values()
    assert env["GOOGLE_OAUTH_CREDENTIALS"] == "C:/keys/oauth.json"


# ------------------------------------------------------------ real MCP round-trip

def test_booking_is_sent_to_the_mcp_server(tmp_path):
    sync, out = fake_sync(tmp_path)
    assert sync.sync(RECORD) is True
    [event] = events(out)
    assert event == event_for_booking(RECORD, "primary", "Asia/Kolkata")


def test_tool_error_is_reported_not_raised(tmp_path):
    sync, out = fake_sync(tmp_path)
    assert sync.sync({**RECORD, "services": ["FAIL"]}) is False
    assert events(out) == []


def test_missing_server_command_is_reported_not_raised(tmp_path):
    sync = CalendarSync(str(tmp_path / "no-such-server"), [], timeout=10)
    assert sync.sync(RECORD) is False


def test_notify_runs_in_the_background(tmp_path):
    sync, out = fake_sync(tmp_path)
    thread = sync.notify(RECORD)
    thread.join(timeout=60)
    assert not thread.is_alive() and len(events(out)) == 1


# ------------------------------------------------------------ chat service hook

def test_confirmed_booking_triggers_the_hook_once():
    fake = FakeGemini()
    sent = []
    fake.service.on_booking = sent.append
    session = session_with_summary(fake)
    r = turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("Booked!"))
    assert r["booking"] is not None
    assert sent == [saved_bookings()[0]]


def test_no_hook_without_a_booking():
    fake = FakeGemini()
    sent = []
    fake.service.on_booking = sent.append
    session = session_with_summary(fake)                       # summary only, no "yes"
    turn(fake, session, "maybe later", call("create_booking", **ALL_DETAILS), text("OK."))
    assert sent == []


def test_failing_hook_does_not_break_the_booking():
    fake = FakeGemini()

    def broken(_booking):
        raise RuntimeError("calendar down")

    fake.service.on_booking = broken
    session = session_with_summary(fake)
    r = turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("Booked!"))
    assert r["booking"] is not None and r["reply"] == "Booked!"
    assert len(saved_bookings()) == 1


# ------------------------------------------------------------ wiring

def test_calendar_sync_is_off_by_default():
    assert build_calendar_sync(Settings()) is None
    service = build_chat_service(Settings(embedding_provider="hashing", moderation_mode="off"))
    assert service.describe()["calendar_sync"] == "off"


def test_calendar_sync_from_settings():
    settings = Settings(embedding_provider="hashing", moderation_mode="off",
                        calendar_mcp_command="npx @cocal/google-calendar-mcp", calendar_id="team@example.com")
    sync = build_calendar_sync(settings)
    assert sync.server.command == "npx" and sync.server.args == ["@cocal/google-calendar-mcp"]
    assert sync.calendar_id == "team@example.com" and sync.tool == "create-event"
    assert build_chat_service(settings).describe()["calendar_sync"] == "on"

