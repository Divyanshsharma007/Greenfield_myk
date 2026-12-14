"""
Calendar sync over MCP: after a booking is confirmed, add it to a calendar.

The chatbot is an MCP *client*. It starts a calendar MCP server as a child
process (stdio transport) and calls one tool on it. By default that is the
Google Calendar server `@cocal/google-calendar-mcp` and its `create-event`
tool, but any MCP server with a compatible tool works (see .env.example).

    booking saved (bookings.json)
        -> ChatService calls on_booking(record)
        -> CalendarSync.notify(record)            background thread, returns at once
        -> stdio_client(npx @cocal/google-calendar-mcp)
        -> ClientSession.call_tool("create-event", {...})

Design rules:
  * The booking is already saved before the calendar is touched, and a
    calendar failure only logs a warning: the calendar is a copy, never the
    source of truth, and the customer's reply is never delayed or broken.
  * Minimal personal data: the event holds the reference, services, vehicle
    and the customer's name, but not the phone number (look it up by reference).
  * The event id is derived from the booking reference, so sending the same
    booking twice cannot create two events.
  * The child process gets only the MCP SDK's safe default environment plus
    the calendar server's own variables: GEMINI_API_KEY is never passed on.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import shlex
import threading
from datetime import timedelta
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client

from greenfield.booking.availability import slot_start

log = logging.getLogger("greenfield.calendar")

DEFAULT_TOOL = "create-event"            # tool name in @cocal/google-calendar-mcp
CALL_TIMEOUT_SECONDS = 60                # the first npx run downloads the package

# Environment variables the Google Calendar MCP server reads (its OAuth client
# file and where it stores the token). Only these are passed to the child.
PASS_THROUGH_ENV = ("GOOGLE_OAUTH_CREDENTIALS", "GOOGLE_CALENDAR_MCP_TOKEN_PATH")


def event_id_for(reference: str) -> str:
    """GM-20270114-7KQ3 -> a stable Google event id (base32hex, lowercase a-v and 0-9)."""
    return base64.b32hexencode(reference.encode("utf-8")).decode("ascii").rstrip("=").lower()


def event_for_booking(booking: dict[str, Any], calendar_id: str, time_zone: str) -> dict[str, Any]:
    """The `create-event` arguments for one saved booking record (pure, no I/O)."""
    start = slot_start(booking)
    end = start + timedelta(minutes=int(booking["total_duration_minutes"]))
    services = ", ".join(booking["services"])
    lines = [
        f"Reference: {booking['reference']}",
        f"Customer: {booking['customer_name']}",
        f"Vehicle: {booking['car_make']} {booking['car_model']}",
        f"Services: {services}",
        f"Estimated price: Rs {booking['estimated_price']}",
    ]
    if booking.get("loaner_requested"):
        lines.append("Loaner car requested")
    return {
        "calendarId": calendar_id,
        "eventId": event_id_for(booking["reference"]),
        "summary": f"Service: {services} ({booking['reference']})",
        "description": "\n".join(lines),
        # Timezone-naive ISO times; `timeZone` says which zone they are in.
        "start": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "end": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "timeZone": time_zone,
        "location": "Greenfield Motors",
    }


def server_environment(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Safe default environment + the calendar server's own variables (no API keys)."""
    env = dict(get_default_environment())
    for name in PASS_THROUGH_ENV:
        if os.getenv(name):
            env[name] = os.environ[name]
    env.update(extra or {})
    return env


class CalendarSync:
    """Adds confirmed bookings to a calendar through an MCP server (stdio)."""

    def __init__(self, command: str, args: list[str], calendar_id: str = "primary",
                 time_zone: str = "Asia/Kolkata", tool: str = DEFAULT_TOOL,
                 env: dict[str, str] | None = None, timeout: float = CALL_TIMEOUT_SECONDS):
        self.server = StdioServerParameters(command=command, args=args, env=env or server_environment())
        self.calendar_id = calendar_id
        self.time_zone = time_zone
        self.tool = tool
        self.timeout = timeout

    @classmethod
    def from_command_line(cls, command_line: str, **kwargs) -> "CalendarSync":
        """"npx @cocal/google-calendar-mcp" -> command "npx", args ["@cocal/google-calendar-mcp"]."""
        parts = shlex.split(command_line, posix=os.name != "nt")
        return cls(parts[0], parts[1:], **kwargs)

    async def add_booking(self, booking: dict[str, Any]) -> str:
        """Start the server, call the tool once, return its text. Raises on failure."""
        arguments = event_for_booking(booking, self.calendar_id, self.time_zone)
        async with stdio_client(self.server) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(self.tool, arguments, read_timeout_seconds=self.timeout)
        text = " ".join(getattr(block, "text", "") for block in getattr(result, "content", []) or [])
        if getattr(result, "is_error", False):
            raise RuntimeError(f"{self.tool} failed: {text or 'no details'}")
        return text

    def sync(self, booking: dict[str, Any]) -> bool:
        """Blocking version for scripts and tests: True on success, never raises."""
        reference = booking.get("reference", "?")
        try:
            asyncio.run(asyncio.wait_for(self.add_booking(booking), self.timeout))
        except BaseException as err:   # incl. ExceptionGroup from the MCP task group
            log.warning("Calendar sync failed for %s (%s: %s)", reference, type(err).__name__, err)
            return False
        log.info("Calendar event created for %s", reference)
        return True

    def notify(self, booking: dict[str, Any]) -> threading.Thread:
        """Fire and forget: sync in a background thread so the chat reply isn't delayed."""
        thread = threading.Thread(target=self.sync, args=(dict(booking),),
                                  name=f"calendar-{booking.get('reference', '')}", daemon=True)
        thread.start()
        return thread
