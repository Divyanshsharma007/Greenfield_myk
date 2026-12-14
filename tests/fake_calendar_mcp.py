"""
A tiny real MCP server (stdio) that stands in for the Google Calendar server in tests.

It exposes a `create-event` tool with the same required arguments as
@cocal/google-calendar-mcp and appends every call to the JSON-lines file named
by FAKE_CALENDAR_OUT, so a test can check what the chatbot sent. A summary
containing "FAIL" makes the tool raise, which MCP reports as a tool error.

Run by the tests as:  python tests/fake_calendar_mcp.py
"""

import json
import os

from mcp.server.mcpserver import MCPServer

server = MCPServer("fake-calendar")


@server.tool(name="create-event")
def create_event(calendarId: str, summary: str, start: str, end: str, eventId: str = "",
                 description: str = "", timeZone: str = "", location: str = "") -> str:
    """Record the event instead of creating it."""
    if "FAIL" in summary:
        raise ValueError("calendar refused the event")
    event = {"calendarId": calendarId, "eventId": eventId, "summary": summary, "description": description,
             "start": start, "end": end, "timeZone": timeZone, "location": location}
    with open(os.environ["FAKE_CALENDAR_OUT"], "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
    return f"Event created: {summary}"


if __name__ == "__main__":
    server.run("stdio")
