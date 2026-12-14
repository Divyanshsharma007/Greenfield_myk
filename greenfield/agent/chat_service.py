"""
The chat service: handles ONE customer message from start to finish.

    message
      -> 0. input guardrail      (prompt injection, abuse, harmful requests -> polite refusal)
      -> 1. semantic FAQ cache   (instant answer for a question asked before)
      -> 2. LangGraph agent      (Gemini + tools: RAG search, availability, booking)
      -> 3. output guardrails    (no invented booking references, no other customer's
                                  personal data, no numbers missing from the retrieved text)
      -> 4. store in FAQ cache   (if the policy allows and no guardrail changed the reply)
      -> response for the browser

The service receives every collaborator in its constructor (Dependency
Inversion): the compiled graph, the session store, the FAQ cache and its
policy. It never creates them itself, so tests can pass fakes, and the
production wiring lives in one place (greenfield/container.py).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

from langchain_core.messages import AIMessage, HumanMessage, trim_messages

from greenfield.agent.faq_policy import FaqCachePolicy
from greenfield.agent.graph import ask_agent
from greenfield.agent.llm import MODEL_ERRORS, describe_gemini_error
from greenfield.agent.replies import fallback_reply, remove_invented_references
from greenfield.agent.session import Session, SessionStore, TurnContext
from greenfield.guardrails import InputGuard
from greenfield.rag.semantic_cache import SemanticCache

log = logging.getLogger("greenfield")

MAX_HISTORY_MESSAGES = 40    # keep the prompt (and free-tier token use) bounded


class ChatService:
    """One conversation turn: cache -> agent -> safety net -> cache."""

    def __init__(
        self,
        graph,
        sessions: SessionStore,
        model_name: str,
        retrieval_name: str = "unknown",
        faq_cache: SemanticCache | None = None,
        faq_policy: FaqCachePolicy | None = None,
        warm_up: Callable[[], None] | None = None,
        input_guard: InputGuard | None = None,
        output_guards: Sequence = (),
        on_booking: Callable[[dict], Any] | None = None,
    ):
        self.graph = graph                    # the compiled LangGraph agent
        self.sessions = sessions
        self.model_name = model_name          # for logs / health only
        self.retrieval_name = retrieval_name  # e.g. "faiss+mmr (fallback: keyword)"
        self.faq_cache = faq_cache            # None = cache disabled
        self.faq_policy = faq_policy or FaqCachePolicy()
        self._warm_up = warm_up               # e.g. build/load the FAISS index at start-up
        self.input_guard = input_guard        # None = no input moderation
        self.output_guards = list(output_guards)   # each: .name, .check(reply, session, ctx) -> OutputCheck
        self.on_booking = on_booking          # e.g. CalendarSync.notify; called after a booking is saved

    # --- lifecycle -------------------------------------------------------------

    def warm_up(self) -> None:
        """Prepare slow resources at start-up; failures only log (the app still runs)."""
        if self._warm_up is None:
            return
        try:
            self._warm_up()
        except Exception as err:   # e.g. no network: the first question will try again
            log.warning("Warm-up failed (%s: %s); will retry on first use.", type(err).__name__, err)

    def describe(self) -> dict[str, Any]:
        """Non-secret facts for /api/health."""
        return {
            "model": self.model_name,
            "retrieval": self.retrieval_name,
            "faq_cache": "disabled" if self.faq_cache is None else f"{len(self.faq_cache)} entries",
            "guardrails": {
                "input": self.input_guard.mode if self.input_guard else "off",
                "output": [g.name for g in self.output_guards] + ["invented-references"],
            },
            "calendar_sync": "on" if self.on_booking is not None else "off",
        }

    # --- one message -------------------------------------------------------------

    def handle(self, session_id: str, message: str) -> dict[str, Any]:
        """Entry point for the API: find the session and run one turn."""
        session = self.sessions.get(session_id)
        # One message at a time per session, so two quick clicks can't interleave tool calls.
        with session.lock:
            return self.run_turn(session, message)

    def run_turn(self, session: Session, message: str) -> dict[str, Any]:
        """Handle one customer message and return the data for the chat UI."""
        # --- 0. input guardrail ------------------------------------------------------
        if self.input_guard is not None:
            verdict = self.input_guard.check(message)
            if not verdict.allowed:
                # Not added to the history and no turn counted: the blocked text
                # can't influence any later answer.
                reply = self.input_guard.refusal(verdict)
                return self._response(session, TurnContext(user_message=message), reply, cached=False,
                                      guardrail=f"input:{verdict.category}")

        session.turn += 1   # the guards compare turn numbers ("shown in the previous turn")
        ctx = TurnContext(user_message=message)
        user_message = HumanMessage(content=message)
        started_fresh = not session.history   # first message of this conversation?

        # --- 1. semantic FAQ cache ------------------------------------------------
        cache_vector = None
        if self.faq_cache is not None and self.faq_policy.may_lookup(session, message):
            cache_vector = self._embed_for_cache(message)
            hit = self.faq_cache.lookup(message, cache_vector) if cache_vector is not None else None
            if hit is not None:
                log.info("FAQ cache hit (similarity %.3f): %r ~ %r", hit.similarity, message, hit.question)
                session.history += [user_message, AIMessage(content=hit.answer)]
                self._trim_history(session)
                return self._response(session, ctx, hit.answer, cached=True)

        # --- 2. the agent ------------------------------------------------------------
        try:
            reply = ask_agent(self.graph, session, ctx, user_message)
            if ctx.offered_slot_ids is not None:
                # The reply that lists these slots reached the customer.
                session.offered_slot_ids = ctx.offered_slot_ids
                session.proposed_slot_id = ctx.proposed_slot_id
                session.offered_turn = session.turn
        except MODEL_ERRORS as err:
            log.error("Gemini call failed: %s", err)
            # session.history is only replaced when the graph finishes, so a failed
            # turn leaves no half-finished tool calls behind.
            if not (ctx.booking_result or ctx.summary_to_show):
                # Nothing happened this turn: undo the turn and report the error.
                session.turn -= 1
                raise describe_gemini_error(err, self.model_name) from err
            # Something important already happened (a booking or a summary):
            # tell the customer deterministically instead of failing.
            reply = fallback_reply(ctx)
            session.history += [user_message, AIMessage(content=reply)]
            cache_vector = None   # never cache a fallback

        # --- 2b. after a booking: tell other systems (e.g. the calendar over MCP) ----
        if ctx.booking_result and self.on_booking is not None:
            try:
                self.on_booking(ctx.booking_result["booking"])
            except Exception as err:   # the booking is saved; a side effect must never break the reply
                log.warning("on_booking hook failed (%s: %s)", type(err).__name__, err)

        # --- 3. output guardrails ---------------------------------------------------
        checked = remove_invented_references(reply, ctx)
        triggered = []
        for guard in self.output_guards:
            outcome = guard.check(checked, session, ctx)
            if outcome.triggered:
                triggered.append(outcome.triggered)
                checked = outcome.reply
        if checked != reply and session.history and isinstance(session.history[-1], AIMessage):
            # Store what the customer actually saw, so removed data can't resurface later.
            session.history[-1] = AIMessage(content=checked)

        # --- 4. remember a pure knowledge-base answer for next time ----------------
        if (cache_vector is not None and checked == reply
                and self.faq_policy.may_store(session, ctx, started_fresh)):
            self.faq_cache.store(message, cache_vector, reply)
            log.info("FAQ cache: stored answer for %r", message)

        self._trim_history(session)
        return self._response(session, ctx, checked, cached=False,
                              guardrail=",".join(f"output:{t}" for t in triggered) or None)

    # --- helpers -----------------------------------------------------------------

    def _embed_for_cache(self, message: str):
        """Embed the message for the cache; on any error just skip the cache."""
        try:
            return self.faq_cache.embed(message)
        except Exception as err:   # quota/network: the agent still answers normally
            log.warning("FAQ cache skipped (embedding failed: %s)", type(err).__name__)
            return None

    @staticmethod
    def _response(session: Session, ctx: TurnContext, reply: str, cached: bool,
                  guardrail: str | None = None) -> dict[str, Any]:
        """The data sent to the browser.

        summary and booking come from Python (not the model's text), so the cards
        in the UI always show the real, validated data.
        """
        return {
            "reply": reply,
            "state": session.state.value,
            "summary": ctx.summary_to_show,
            "booking": ctx.booking_result["booking"] if ctx.booking_result else None,
            "cached": cached,
            "guardrail": guardrail,     # e.g. "input:prompt_injection", "output:pii"
        }

    @staticmethod
    def _trim_history(session: Session) -> None:
        """Keep only the most recent messages, using LangChain's trim_messages.

        token_counter=len counts MESSAGES (not tokens): keep the last
        MAX_HISTORY_MESSAGES. start_on="human" then drops messages from the
        front until the history starts with a customer message, so a tool call
        is never separated from its tool result (Gemini rejects that).
        """
        if len(session.history) > MAX_HISTORY_MESSAGES:
            session.history = trim_messages(session.history, max_tokens=MAX_HISTORY_MESSAGES,
                                            token_counter=len, strategy="last", start_on="human")
