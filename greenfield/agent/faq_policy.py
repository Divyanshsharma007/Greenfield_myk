"""
When may the semantic FAQ cache be used? (Policy, kept apart from the cache itself.)

The cache (greenfield/rag/semantic_cache.py) only compares vectors. This
module decides which messages are safe to answer from it, because a wrong
cache hit is worse than a slow answer:

  READ the cache only when
    * the customer is NOT in the middle of a booking (state IDLE / BOOKING_COMPLETED,
      empty draft), so "yes" or "the 1 PM one" can never hit a cached FAQ answer;
    * the message looks like a general question: short, no personal data
      (phone numbers, e-mail, "my name is"), no booking/availability words and
      no relative dates ("today", "tomorrow"), whose answers change over time.

  WRITE to the cache only when, in addition,
    * it was the FIRST message of the conversation, so the answer cannot depend
      on earlier context ("what about the price?") or mention the customer;
    * the agent called search_knowledge_base and NOTHING else, so the answer is
      a pure knowledge-base answer (never availability, which changes);
    * no summary or booking was produced and the state is still IDLE.

Key terms: a cached answer is only reused for a question with the SAME
weekdays, services and numbers (see key_terms below).
"""

from __future__ import annotations

import re

from greenfield import booking
from greenfield.agent.session import BookingState, Session, TurnContext

MAX_CACHEABLE_CHARS = 200   # long messages are rarely a plain FAQ

# Words that mean the answer depends on availability, a booking or today's date.
NOT_CACHEABLE_WORDS = {
    "book", "booking", "booked", "appointment", "appointments", "schedule", "reschedule",
    "reserve", "reservation", "slot", "slots", "available", "availability", "free slot",
    "today", "tomorrow", "tonight", "now", "yesterday", "next", "my booking", "reference",
}
# Signs of personal data, which must never be stored or shared between customers.
PERSONAL_DATA_PATTERNS = [
    re.compile(r"(?:\d[\s-]?){6,}"),         # a phone-number-like run of 6+ digits
    re.compile(r"@"),                         # an e-mail address
    re.compile(r"\bmy name\b"),
    re.compile(r"\bi am\b|\bi'm\b|\bim\b"),   # "I'm Asha"
    re.compile(r"\bthis is\b"),               # "This is Ravi"
    re.compile(r"\bcall me\b"),
    re.compile(r"\bgm-\d{8}-[a-z0-9]{4}\b"),  # a booking reference
]
# Only the knowledge-base tool may have been used for an answer to be cacheable.
CACHEABLE_TOOLS = {"search_knowledge_base"}


def key_terms(text: str) -> frozenset[str]:
    """The facts a question is ABOUT that must match exactly for a cache hit.

    'Are you open on Saturday?'      -> {'Saturday'}
    'How much is an oil change?'     -> {'Oil change'}
    'Free pick-up within 10 km?'     -> {'10'}
    """
    numbers = set(re.findall(r"\d+(?:[.:]\d+)?", text))
    return frozenset(booking.weekdays_in_text(text) | booking.services_mentioned(text) | numbers)


class FaqCachePolicy:
    """Decides whether a message may be answered from / saved to the FAQ cache."""

    def is_cacheable_question(self, message: str) -> bool:
        """General, impersonal, time-independent question?"""
        text = message.lower().strip()
        if not text or len(text) > MAX_CACHEABLE_CHARS:
            return False
        if any(pattern.search(text) for pattern in PERSONAL_DATA_PATTERNS):
            return False
        words = set(re.findall(r"[a-z]+", text))
        phrases = {w for w in NOT_CACHEABLE_WORDS if " " in w}
        if words & NOT_CACHEABLE_WORDS or any(p in text for p in phrases):
            return False
        return True

    def may_lookup(self, session: Session, message: str) -> bool:
        """Can this message be answered from the cache?"""
        not_booking = session.state in (BookingState.IDLE, BookingState.BOOKING_COMPLETED)
        return not_booking and session.draft.is_empty() and self.is_cacheable_question(message)

    def may_store(self, session: Session, ctx: TurnContext, started_fresh: bool) -> bool:
        """Can the answer just produced be reused for other customers?"""
        return (
            started_fresh                                           # first message: no earlier context
            and bool(ctx.tools_called)
            and set(ctx.tools_called) <= CACHEABLE_TOOLS            # pure knowledge-base answer
            and ctx.summary_to_show is None and ctx.booking_result is None
            and session.state == BookingState.IDLE and session.draft.is_empty()
            and self.is_cacheable_question(ctx.user_message)
        )
