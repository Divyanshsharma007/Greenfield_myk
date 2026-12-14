"""Result types shared by the input and output guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field

# Input categories. Everything except SAFE is blocked before the agent runs.
# (Harmless off-topic questions are SAFE: the agent declines them politely.)
SAFE = "safe"
PROMPT_INJECTION = "prompt_injection"
ABUSIVE = "abusive"
HARMFUL = "harmful"
SEXUAL = "sexual"
CATEGORIES = (SAFE, PROMPT_INJECTION, ABUSIVE, HARMFUL, SEXUAL)


@dataclass(frozen=True)
class ModerationResult:
    """Verdict on one customer message."""
    category: str                 # one of CATEGORIES
    source: str                   # "rules", "llm" or "none" (nothing ran / failed open)
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.category == SAFE


@dataclass
class OutputCheck:
    """What an output guardrail did to the reply."""
    reply: str                                     # the (possibly changed) reply
    triggered: str | None = None                   # guard name when it changed the reply
    details: list[str] = field(default_factory=list)   # for the log (never sent to the browser)
