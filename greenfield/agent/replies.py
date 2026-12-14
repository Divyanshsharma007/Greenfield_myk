"""
Deterministic replies and the final safety net on the model's text.

Used when the model gives no usable answer, and to make sure the customer is
never shown a booking reference that was not really created.
"""

from __future__ import annotations

import logging
import re

from greenfield.agent.session import TurnContext

log = logging.getLogger("greenfield")

# Shape of a real booking reference, e.g. GM-20270114-7KQ3 (used to catch invented ones).
REFERENCE_PATTERN = re.compile(r"GM-\d{8}-[A-Z0-9]{4}")


def fallback_reply(ctx: TurnContext) -> str:
    """Deterministic text used when Gemini gives no usable answer."""
    if ctx.booking_result:
        # A booking was really created: always tell the customer the reference.
        return f"Your appointment is confirmed. Your booking reference is {ctx.booking_result['reference']}."
    if ctx.summary_to_show:
        return "Please review the booking summary below and reply \"yes\" to confirm."
    return "Sorry, I didn't quite get that. Could you rephrase?"


def remove_invented_references(reply: str, ctx: TurnContext) -> str:
    """If the model mentions a booking reference that was never created, don't show it."""
    # The only real reference is the one create_booking returned THIS turn.
    real = {ctx.booking_result["reference"]} if ctx.booking_result else set()
    if any(ref not in real for ref in REFERENCE_PATTERN.findall(reply)):
        log.warning("Model mentioned an unknown booking reference; reply replaced.")
        return "Sorry, I haven't completed a booking yet. " + fallback_reply(ctx)
    return reply
