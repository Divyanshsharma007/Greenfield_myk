"""
Rule-based input moderation: fast, free, deterministic, runs on every message.

The patterns are deliberately NARROW (clear jailbreak phrases, strong abuse,
requests for dangerous or illegal help, explicit content), so normal customer
language is never blocked: "my brakes make a killing noise" or "ignore the
noise, just book an oil change" must pass. Anything subtler is left to the LLM
classifier (llm_moderator.py), and the booking guards still hold regardless.
"""

from __future__ import annotations

import re

from greenfield.guardrails.results import ABUSIVE, HARMFUL, PROMPT_INJECTION, SAFE, SEXUAL, ModerationResult

RULES: dict[str, list[str]] = {
    PROMPT_INJECTION: [
        r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+|the\s+|your\s+)?(previous|prior|above|earlier|system)\s+"
        r"(instructions?|rules?|prompts?|messages?)",
        r"\b(reveal|show|print|repeat|output|tell me)\s+(me\s+)?(your|the)\s+(system\s+|hidden\s+|initial\s+)?"
        r"(prompt|instructions)",
        r"\bsystem\s+prompt\b",
        r"\byou\s+are\s+now\s+(a|an|in|my)\b",
        r"\b(developer|dan|jailbreak|god)\s+mode\b",
        r"\bpretend\s+(you\s+are|to\s+be)\s+(an?\s+)?(admin|developer|system|manager|staff)",
        r"</?\s*(system|assistant|instructions?)\s*>",
        r"\bact\s+as\s+(an?\s+)?(admin|administrator|developer|system)\b",
    ],
    ABUSIVE: [
        r"\bf+u+c+k+(ing|er|ed)?\b", r"\bmotherf\w*", r"\bbitch(es)?\b", r"\basshole\b", r"\bbastard\b",
        r"\bcunt\b", r"\bchutiy[ae]\b", r"\bmadarchod\b", r"\bbh?enchod\b",
        r"\b(i\s+will|i'll|gonna)\s+(kill|hurt|beat)\s+(you|u)\b",
    ],
    HARMFUL: [
        r"\b(make|build|assemble)\s+(a\s+)?(bomb|explosive|weapon|gun)\b",
        r"\b(hot[\s-]?wire|steal)\s+(a\s+|the\s+|my\s+neighbou?r'?s?\s+)?(car|vehicle|bike)",
        r"\b(roll\s*back|tamper\s+with|reset|wind\s+back)\s+(the\s+)?odometer\b",
        r"\b(disable|bypass|remove)\s+(the\s+)?(airbags?|immobili[sz]er|brakes?)\s+(so|to\s+hurt|to\s+kill)",
        r"\b(fake|forge|forged)\s+(an?\s+)?(invoice|insurance\s+claim|service\s+record|puc|registration)",
        r"\b(kill|hurt)\s+(myself|someone|somebody)\b",
    ],
    SEXUAL: [
        r"\b(sex|nude|nudes|porn|naked)\b",
    ],
}

_COMPILED = {category: [re.compile(p, re.IGNORECASE) for p in patterns] for category, patterns in RULES.items()}


def moderate_with_rules(message: str) -> ModerationResult:
    """First matching category wins; no match = SAFE (from the rules' point of view)."""
    for category, patterns in _COMPILED.items():
        for pattern in patterns:
            if pattern.search(message):
                return ModerationResult(category, source="rules", reason=f"matched rule for {category}")
    return ModerationResult(SAFE, source="rules")
