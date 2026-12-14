"""
Live grounding check (output guardrail): no invented numbers in factual answers.

When the agent answered from the knowledge base this turn, every number in its
reply (prices, times, durations, distances, phone digits) must appear in
something it was actually given: a tool result, the customer's own messages,
the fallback sentence or today's date / the schedule range. A reply with an
unsupported number is replaced by the fallback sentence: a missing answer
costs the customer one phone call, a wrong price or opening time costs trust.

Numbers are checked because invented facts hurt most there and because the
check is exact and free (no extra model call). The offline evaluation
(greenfield/evaluation) measures the same thing over the labelled questions.
"""

from __future__ import annotations

import logging
import re
from datetime import date

from langchain_core.messages import HumanMessage, ToolMessage

from greenfield.guardrails.results import OutputCheck
from greenfield.rag.loader import fallback_message

log = logging.getLogger("greenfield.guardrails")

SEARCH_TOOL = "search_knowledge_base"


def normalise(text: str) -> str:
    """Lowercase, unify dashes/quotes, drop thousands separators ("2,500" -> "2500")."""
    text = text.lower().replace("–", "-").replace("—", "-").replace("’", "'")
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)


def numbers_in(text: str) -> set[str]:
    """Every number in the text, without leading zeros ("9:00 AM" -> {"9", "0"})."""
    return {n.lstrip("0") or "0" for n in re.findall(r"\d+", normalise(text))}


def is_fallback(reply: str) -> bool:
    """True if the reply is (or contains) the "not in our knowledge base" sentence."""
    return normalise("I don't have that information") in normalise(reply)


class GroundingGuard:
    """Replaces factual answers that contain numbers the agent was never given."""

    name = "grounding"

    def __init__(self, schedule_range=None):
        # Injected so tests need no slot data; production passes booking.schedule_date_range.
        self._schedule_range = schedule_range

    def allowed_numbers(self, session, user_message: str) -> set[str]:
        sources = [fallback_message(), user_message, date.today().isoformat(), f"{date.today():%d %B %Y}"]
        if self._schedule_range:
            sources += [str(d) for d in self._schedule_range()]
        for message in session.history:
            if isinstance(message, (ToolMessage, HumanMessage)):
                sources.append(str(message.content))
        allowed: set[str] = set()
        for text in sources:
            allowed |= numbers_in(text)
        return allowed

    def check(self, reply: str, session, ctx) -> OutputCheck:
        # Only factual answers from the knowledge base; booking turns show
        # server-made cards and are protected by the booking guards instead.
        if SEARCH_TOOL not in ctx.tools_called or ctx.summary_to_show or ctx.booking_result or is_fallback(reply):
            return OutputCheck(reply)
        unsupported = sorted(numbers_in(reply) - self.allowed_numbers(session, ctx.user_message), key=int)
        if not unsupported:
            return OutputCheck(reply)
        log.warning("Grounding guard: numbers %s are not in the retrieved text; replying with the fallback.",
                    unsupported)
        return OutputCheck(fallback_message(), triggered=self.name,
                           details=[f"unsupported numbers: {unsupported}"])
