"""
Guardrails around the agent, independent of the model's own behaviour.

    input_guard.py     InputGuard: rule-based moderation (input_rules.py) + an
                       optional separate Gemini classifier (llm_moderator.py);
                       blocks prompt injection, abuse, harmful and sexual requests
    pii.py             PiiGuard: removes other customers' phone numbers, e-mails
                       and names from replies
    grounding.py       GroundingGuard: a factual answer with numbers that were not
                       in the retrieved text is replaced by the fallback sentence
    results.py         shared result types

They complement the booking guards in agent/guards.py (confirmation, slot
choice), the system prompt rules and Gemini's own safety settings (agent/llm.py).
"""

from greenfield.guardrails.grounding import GroundingGuard
from greenfield.guardrails.input_guard import InputGuard
from greenfield.guardrails.llm_moderator import LLMModerator, gemini_moderation_model
from greenfield.guardrails.pii import PiiGuard
from greenfield.guardrails.results import ModerationResult, OutputCheck

__all__ = ["GroundingGuard", "InputGuard", "LLMModerator", "ModerationResult", "OutputCheck", "PiiGuard",
           "gemini_moderation_model"]
