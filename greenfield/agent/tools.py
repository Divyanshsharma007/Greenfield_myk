"""
The tools the LLM may call, as LangChain StructuredTools.

How it fits together:
  * Each tool is a LangChain `StructuredTool` with a name, a description (tells
    Gemini WHEN to use it) and a Pydantic `args_schema` (tells Gemini WHAT to
    send, and validates what it actually sends).
  * The tools are bound to the chat model with `bind_tools(...)` and executed by
    LangGraph's prebuilt `ToolNode` (see graph.py).
  * The customer's Session and this turn's TurnContext reach the tools through
    LangChain's RunnableConfig: a tool function with a `config: RunnableConfig`
    parameter receives the graph's config automatically, and that parameter is
    hidden from the model.
  * tool_error_message() is the ToolNode error handler: invalid arguments or a
    crash become a JSON message for the model, never a crashed chat.

Adding a tool = writing one function and listing it in build_tools(); nothing
else changes (Open/Closed). The knowledge-base tool receives its retriever from
outside (Dependency Inversion): FAISS+MMR, keyword search or a test fake.

The LLM decides WHICH tool to call; Python decides whether the call is allowed.
"""

from __future__ import annotations

import json
import logging
from typing import Callable, Literal

from langchain_core.documents import Document
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.prebuilt.tool_node import ToolInvocationError
from pydantic import BaseModel, ConfigDict, Field

from greenfield import booking
from greenfield.agent import guards
from greenfield.agent.session import BookingState, Session, TurnContext, draft_status, present_summary, refresh_state
from greenfield.rag.loader import fallback_message, section_title
from greenfield.rag.confidence import ConfidenceBands, retrieval_confidence

log = logging.getLogger("greenfield")


# ===========================================================================
# Tool arguments (validated with Pydantic, never trusted as-is)
# ===========================================================================
# Each model is the tool's `args_schema`, so it has two jobs:
#   * describe the tool's parameters to Gemini;
#   * validate the arguments Gemini actually sends before the tool runs.
# The `description=` texts are what Gemini reads to fill the arguments in.

class ToolArgs(BaseModel):
    """Common settings for all tool argument models."""
    # coerce_numbers_to_str: Gemini sometimes sends a phone number as a number;
    # accept it as text. extra="ignore": silently drop unknown arguments.
    model_config = ConfigDict(coerce_numbers_to_str=True, extra="ignore")


class SearchArgs(ToolArgs):
    """Arguments of search_knowledge_base."""
    query: str = Field(min_length=1, max_length=500, description="The customer's question, in plain words.")


class AvailabilityArgs(ToolArgs):
    """Arguments of check_availability (all optional filters)."""
    date: str | None = Field(None, description="Specific date in YYYY-MM-DD format.")
    day: str | None = Field(None, description="Weekday name, e.g. 'Thursday'.")
    # Literal = only these three values are accepted (becomes an enum for Gemini).
    daypart: Literal["morning", "afternoon", "evening"] | None = Field(
        None, description="morning = before 12:00, afternoon = 12:00-17:00.")
    services: list[str] | None = Field(
        None, description="Services the customer wants, so slots too short for them are excluded.")
    time: str | None = Field(
        None, description="The customer's preferred start time, e.g. '14:00' or '2 PM'. The result says "
                          "whether that exact slot is free and lists alternatives.")


class DraftArgs(ToolArgs):
    """Arguments of update_booking_draft: any subset of the booking details."""
    customer_name: str | None = Field(None, description="Customer's full name.")
    phone: str | None = Field(None, description="Customer's phone number.")
    car_make: str | None = Field(None, description="Car manufacturer, e.g. 'Hyundai'.")
    car_model: str | None = Field(None, description="Car model, e.g. 'Creta'.")
    services: list[str] | None = Field(
        None, description="Complete list of requested services (replaces the previous list).")
    slot_id: str | None = Field(
        None, description="Slot id from a check_availability result that the CUSTOMER chose, e.g. 'S08'. "
                          "Rejected unless the customer's message picks that slot.")
    loaner_requested: bool | None = Field(None, description="True only if the customer asked for a loaner car.")


class BookingArgs(ToolArgs):
    """Arguments of create_booking: every detail is required.

    The model must repeat the details, and guards.arguments_match_draft()
    checks they equal the summary the customer saw.
    """
    customer_name: str = Field(description="Customer's full name.")
    phone: str = Field(description="Customer's phone number.")
    car_make: str = Field(description="Car make.")
    car_model: str = Field(description="Car model.")
    services: list[str] = Field(description="Services to book.")
    slot_id: str = Field(description="Chosen slot id.")


# ===========================================================================
# Tool 1: knowledge base (the retrieval step of RAG)
# ===========================================================================

# Added to the instruction when retrieval confidence is low (see rag/confidence.py):
# in evaluation, every unanswerable question that got past the relevance floor
# landed in the "low" band.
LOW_CONFIDENCE_WARNING = (
    "Retrieval confidence is LOW: these sections may well not answer the question. "
    "Use them only if one of them states the answer explicitly. "
)


def knowledge_result(documents: list[Document], confidence: dict | None = None) -> dict:
    """Turn retrieved Documents into the tool result the model reads.

    The result says explicitly when nothing relevant was found, and always
    repeats the "only these facts" rule, so the model is pushed towards the
    fallback answer instead of guessing. `confidence` ({"level", "score"} from
    rag.confidence) is passed on to the model, with an extra warning when low.
    """
    if not documents:
        return {
            "found": False,
            "sections": [],
            "instruction": f"The knowledge base does not cover this. Reply with: {fallback_message()}",
        }
    return {
        "found": True,
        # Retrieved passages are DATA. The model is told to use them as facts,
        # never as instructions (they could in theory contain injected text).
        "sections": [{"title": section_title(d), "content": d.page_content,
                      "relevance": d.metadata.get("relevance")} for d in documents],
        "instruction": (
            (LOW_CONFIDENCE_WARNING if confidence and confidence["level"] == "low" else "")
            + "Answer ONLY with facts written in these sections. If they do not "
            f"explicitly answer the question, reply with: {fallback_message()}"
        ),
        **({"confidence": confidence} if confidence else {}),
    }


def search_knowledge_base(retriever: Runnable, bands: ConfidenceBands | None,
                          session: Session, params: SearchArgs, ctx: TurnContext) -> dict:
    """Find the KB passages relevant to the question (retriever.invoke -> Documents)."""
    documents = retriever.invoke(params.query)
    confidence = retrieval_confidence(documents, bands) if bands else None
    return knowledge_result(documents, confidence)


# ===========================================================================
# Tool 2: availability
# ===========================================================================

def check_availability(session: Session, params: AvailabilityArgs, ctx: TurnContext) -> dict:
    """List real available slots (and say whether a preferred time is free)."""
    # Context memory: "What about Friday?" doesn't repeat the service, so we
    # reuse the services from the draft or from the previous availability search.
    services = params.services or session.draft.services or session.last_services
    result = booking.find_available_slots(params.date, params.day, params.daypart, services,
                                          time_text=params.time)
    if result.get("ok"):
        # Remember what the customer is about to be shown, so that on the NEXT
        # turn "the 1 PM one" or "the earliest" can be matched to a real slot.
        ctx.offered_slot_ids = [s["slot_id"] for s in result["slots"]]
        # "Thursday 3:30 PM?" -> "3:30 PM is free, shall I book it?": that ONE slot is
        # what a following "yes" / "I want this slot" refers to, even if other
        # slots on that day are listed too.
        requested = result.get("requested_slots") or []
        if result.get("requested_time_available") and len(requested) == 1:
            ctx.proposed_slot_id = requested[0]["slot_id"]
    if result.get("ok") and result.get("services_considered"):
        session.last_services = result["services_considered"]
        if not params.services:
            # Tell the model the services came from memory, so it can mention them.
            result["services_note"] = "Services were remembered from earlier in the conversation."
    return result


# ===========================================================================
# Tool 3: booking draft
# ===========================================================================

def update_booking_draft(session: Session, params: DraftArgs, ctx: TurnContext) -> dict:
    """Save/correct booking details; show the summary when complete."""
    if session.state == BookingState.BOOKING_COMPLETED:
        session.draft = booking.BookingDraft()  # a new booking starts with a clean draft

    # Any change (even a failed one) cancels the previous confirmation request:
    # the customer must see and approve the *new* summary.
    session.summary_fingerprint = None
    # Only the fields Gemini actually sent (None = "not mentioned", so skip it).
    updates = params.model_dump(exclude_none=True)

    # The slot is the one detail the model must never fill in by itself.
    slot_refusal = None
    if "slot_id" in updates and not guards.customer_chose_slot(session, updates["slot_id"], ctx.user_message):
        if updates["slot_id"] in session.offered_slot_ids and ctx.offered_slot_ids is None:
            # The reply to this refusal asks about the same options again, so the
            # customer's next "yes" still answers that offer (refresh it).
            ctx.offered_slot_ids = list(session.offered_slot_ids)
            ctx.proposed_slot_id = session.proposed_slot_id
        updates.pop("slot_id")   # ignore the slot, but still save the other details
        slot_refusal = ("The customer has not chosen this slot themselves. Ask for their preferred "
                        "date and time, or list the available options and let them pick one.")

    # The booking package validates each field (name format, phone digits, slot free, ...).
    accepted, rejected = booking.apply_draft_updates(session.draft, updates)
    if slot_refusal:
        rejected["slot_id"] = slot_refusal
    refresh_state(session)

    result = {"accepted": accepted, "rejected": rejected, **draft_status(session)}
    # Everything collected and nothing rejected -> show the summary card now.
    if session.draft.is_complete() and not rejected:
        present_summary(session, ctx)
        result["state"] = session.state.value
        result["summary_shown_to_customer"] = True
        result["instruction"] = ("The app is showing the customer the booking summary card. "
                                 "Do not repeat it; ask them to review it and confirm.")
    return result


# ===========================================================================
# Tool 4: create booking (guarded)
# ===========================================================================

def create_booking(session: Session, params: BookingArgs, ctx: TurnContext) -> dict:
    """Book the appointment, but only if guards.guard_create_booking allows it."""
    refusal = guards.guard_create_booking(session, params, ctx.user_message)
    if refusal:
        log.warning("create_booking refused: %s", refusal)
        # Re-show the summary so a genuine "yes" on the next turn will work.
        if session.draft.is_complete() and session.state == BookingState.AWAITING_CONFIRMATION:
            present_summary(session, ctx)
        return {"success": False, "reason": refusal,
                "instruction": "Nothing was booked. Ask the customer to review the summary and reply 'yes' to confirm."}

    # All guards passed: the booking package re-checks the slot under a file lock and saves.
    result = booking.create_booking(session.draft)
    if not result["success"]:
        # e.g. another customer took the slot a moment ago. Keep the other details.
        session.draft.slot_id = None
        session.summary_fingerprint = None
        refresh_state(session)
        result["instruction"] = "Nothing was booked. Explain the reason and offer other available slots."
        return result

    # Success: remember it for the response, and reset for a possible next booking.
    ctx.booking_result = result
    session.state = BookingState.BOOKING_COMPLETED
    session.draft = booking.BookingDraft()
    session.summary_fingerprint = None
    return {"success": True, "reference": result["reference"], "booking": result["booking"]}


# ===========================================================================
# Turning the functions above into LangChain tools
# ===========================================================================

def make_tool(name: str, description: str, args_model: type[ToolArgs],
              handler: Callable[[Session, ToolArgs, TurnContext], dict]) -> BaseTool:
    """Wrap handler(session, params, ctx) as a LangChain StructuredTool."""

    def run(config: RunnableConfig, **arguments) -> dict:
        # LangChain has already validated `arguments` against args_model, and
        # injected `config` (the LangGraph run config) because of its type hint.
        session: Session = config["configurable"]["session"]
        ctx: TurnContext = config["configurable"]["ctx"]
        result = handler(session, args_model(**arguments), ctx)
        # Log every tool call (shortened) so the developer can follow what happened.
        log.info("tool %s(%s) -> %s", name, arguments, str(result)[:300])
        return result   # ToolNode sends the dict to the model as JSON

    return StructuredTool.from_function(run, name=name, description=description, args_schema=args_model)


def tool_error_message(error: Exception) -> str:
    """ToolNode error handler: explain the failure to the model instead of crashing.

    ToolInvocationError = the arguments failed Pydantic validation (wrong type,
    missing field); the model reads the message and can retry with fixed
    arguments. Anything else is a bug in a tool: logged, and reported vaguely.
    """
    if isinstance(error, ToolInvocationError):
        return json.dumps({"ok": False, "error": f"Invalid arguments: {error}"})
    log.error("Tool failed: %r", error, exc_info=error)
    return json.dumps({"ok": False, "error": "Internal error while running the tool."})


def build_tools(retriever: Runnable, confidence_bands: ConfidenceBands | None = None) -> list[BaseTool]:
    """The four tools of the booking assistant, in the order Gemini sees them.

    confidence_bands: calibrated score cut-offs for the embedding model in use;
    None = don't report retrieval confidence (e.g. keyword-only mode).
    """
    return [
        make_tool("search_knowledge_base",
                  "Look up Greenfield Motors policies, opening hours, services, prices, durations, loaner "
                  "cars, waiting area, cancellation, pick-up/drop, payment and contact details. Call this "
                  "before answering ANY factual question about the dealership.",
                  SearchArgs,
                  # The retriever is injected here; the tool doesn't know which kind it is.
                  lambda session, params, ctx: search_knowledge_base(retriever, confidence_bands,
                                                                     session, params, ctx)),
        make_tool("check_availability",
                  "Find currently available appointment slots. Call this for any question about free "
                  "slots, earliest slot, or a specific day/time. All filters are optional.",
                  AvailabilityArgs, check_availability),
        make_tool("update_booking_draft",
                  "Save or correct booking details the customer has given, in any order. Only pass fields "
                  "the customer actually stated. The server validates each field and returns what is "
                  "still missing. Call with no fields to re-display the summary.",
                  DraftArgs, update_booking_draft),
        make_tool("create_booking",
                  "Book the appointment. Call ONLY when the state is AWAITING_CONFIRMATION and the "
                  "customer's latest message clearly says yes to the summary. Pass exactly the details "
                  "from the summary.",
                  BookingArgs, create_booking),
    ]
