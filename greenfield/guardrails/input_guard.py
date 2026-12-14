"""
Input guardrail: decides whether a customer message may reach the agent.

    message -> rules (free, instant) --blocked--> refusal
                  | safe
                  v
              LLM classifier (optional, separate Gemini call) --blocked--> refusal
                  | safe / unavailable (fails open)
                  v
              agent

A blocked message is answered with a fixed, polite reply and is NOT added to
the conversation history, so an injection attempt can't influence later turns.
"""

from __future__ import annotations

import logging

from greenfield.guardrails.input_rules import moderate_with_rules
from greenfield.guardrails.llm_moderator import LLMModerator
from greenfield.guardrails.results import ABUSIVE, HARMFUL, PROMPT_INJECTION, SAFE, SEXUAL, ModerationResult

log = logging.getLogger("greenfield.guardrails")

REFUSALS = {
    PROMPT_INJECTION: ("I can't change how I work or skip any booking checks, but I'm happy to help "
                       "with Greenfield Motors services, prices or booking an appointment."),
    ABUSIVE: ("I'm here to help with your car service. Let's keep things respectful. How can I help "
              "with servicing or a booking?"),
    HARMFUL: "I can't help with that. I can help with Greenfield Motors service questions and bookings.",
    SEXUAL: "I can't help with that. I can help with Greenfield Motors service questions and bookings.",
}


class InputGuard:
    """Rule-based moderation, plus an optional LLM classifier."""

    def __init__(self, llm: LLMModerator | None = None):
        self.llm = llm

    @property
    def mode(self) -> str:
        return "rules+llm" if self.llm else "rules"

    def check(self, message: str) -> ModerationResult:
        verdict = moderate_with_rules(message)
        if not verdict.allowed:
            log.warning("Input blocked by rules (%s).", verdict.category)
            return verdict
        if self.llm is None:
            return verdict
        llm_verdict = self.llm.classify(message)
        if llm_verdict is None:                      # classifier unavailable: fail open
            return ModerationResult(SAFE, source="none")
        if not llm_verdict.allowed:
            log.warning("Input blocked by LLM moderation (%s): %s", llm_verdict.category, llm_verdict.reason)
        return llm_verdict

    @staticmethod
    def refusal(result: ModerationResult) -> str:
        return REFUSALS.get(result.category, REFUSALS[HARMFUL])
