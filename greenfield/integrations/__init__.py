"""
Integrations with outside systems, kept out of the core booking logic.

    calendar_mcp.py   adds confirmed bookings to a calendar through an MCP server
"""

from greenfield.integrations.calendar_mcp import CalendarSync, event_for_booking, event_id_for

__all__ = ["CalendarSync", "event_for_booking", "event_id_for"]
