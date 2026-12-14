"""
HTTP request and response bodies (validated by FastAPI with Pydantic).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Body of POST /api/chat. FastAPI rejects anything else with HTTP 422."""
    # Letters, digits and hyphens only (a UUID from the browser), 8-64 characters.
    session_id: str = Field(pattern=r"^[A-Za-z0-9\-]{8,64}$")
    message: str = Field(min_length=1, max_length=1000)


class ChatResponse(BaseModel):
    """What the browser receives after each message."""
    reply: str                              # the bot's text
    state: str                              # current BookingState
    summary: str | None = None              # summary card text, when one should be shown
    booking: dict[str, Any] | None = None   # the saved booking, when one was just created
    cached: bool = False                    # True if answered from the semantic FAQ cache
    guardrail: str | None = None            # which guardrail acted, e.g. "input:prompt_injection"
