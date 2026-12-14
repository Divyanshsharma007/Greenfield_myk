"""
PII output guardrail: a reply may only contain THIS customer's personal data.

Sessions are separate, so another customer's details should never reach a
reply. This guard makes sure of it, independently of the model:

  * phone numbers (10+ digits) and e-mail addresses in the reply must have been
    written by this customer (in this conversation), belong to this customer's
    draft/booking, or be the dealership's own number;
  * names of OTHER customers saved in bookings.json must not appear.

Anything else is replaced by "[details removed]". The redacted reply is also
what is stored in the conversation history, so the data can't resurface later.
Dates ("2027-01-14": 8 digits) and booking references ("GM-20270114-ABCD")
are not mistaken for phone numbers.
"""

from __future__ import annotations

import logging
import re
from typing import Callable

from langchain_core.messages import HumanMessage

from greenfield.guardrails.results import OutputCheck
from greenfield.rag.loader import contact_phone

log = logging.getLogger("greenfield.guardrails")

REDACTED = "[details removed]"
PHONE = re.compile(r"\+?\d[\d\s\-().]{8,}\d")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _phone_key(text: str) -> str | None:
    """Last 10 digits of a phone-like string (None if it has fewer than 10 digits)."""
    digits = _digits(text)
    return digits[-10:] if len(digits) >= 10 else None


class PiiGuard:
    """Removes personal data that doesn't belong to the current customer."""

    name = "pii"

    def __init__(self, load_bookings: Callable[[], list[dict]]):
        # Injected (booking.load_bookings in production) so tests can pass their own data.
        self._load_bookings = load_bookings

    def check(self, reply: str, session, ctx) -> OutputCheck:
        customer_text = " ".join([ctx.user_message] + [str(m.content) for m in session.history
                                                       if isinstance(m, HumanMessage)])
        own_details = [session.draft.phone or "", session.draft.customer_name or ""]
        if ctx.booking_result:
            booked = ctx.booking_result.get("booking", {})
            own_details += [booked.get("phone") or "", booked.get("customer_name") or ""]

        allowed_phones = {key for key in [_phone_key(contact_phone())]
                          + [_phone_key(m.group()) for m in PHONE.finditer(customer_text)]
                          + [_phone_key(d) for d in own_details] if key}
        allowed_text = (customer_text + " " + " ".join(own_details)).lower()

        removed: list[str] = []

        def redact_phone(match: re.Match) -> str:
            key = _phone_key(match.group())
            if key is None or key in allowed_phones:
                return match.group()
            removed.append("phone")
            return REDACTED

        def redact_email(match: re.Match) -> str:
            if match.group().lower() in allowed_text:
                return match.group()
            removed.append("email")
            return REDACTED

        checked = PHONE.sub(redact_phone, reply)
        checked = EMAIL.sub(redact_email, checked)

        # Other customers' names from saved bookings.
        try:
            saved_names = {b.get("customer_name", "").strip() for b in self._load_bookings()}
        except Exception:   # unreadable bookings file: phone/e-mail checks still applied
            saved_names = set()
        for name in sorted(saved_names, key=len, reverse=True):
            if len(name) < 3 or name.lower() in allowed_text:
                continue
            pattern = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
            if pattern.search(checked):
                checked = pattern.sub(REDACTED, checked)
                removed.append("name")

        if not removed:
            return OutputCheck(reply)
        log.warning("PII guard removed %s from a reply.", sorted(set(removed)))
        return OutputCheck(checked, triggered=self.name, details=sorted(set(removed)))
