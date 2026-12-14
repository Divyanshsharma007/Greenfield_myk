"""Tests for the agent (greenfield/agent): LangGraph loop, state machine, guards, API.

Gemini is replaced by a scripted fake chat model that returns real LangChain
AIMessage objects (text or tool calls). The REAL ChatService, LangGraph graph,
tools and guards run around it, so this tests what the SERVER does when the
model asks for a tool (including when the model misbehaves) without an API
key or network. Knowledge-base questions use keyword retrieval here; the
FAISS/MMR pipeline has its own tests in test_rag.py.

How a test reads:
    turn(fake, session, "customer message",
         call("tool_name", arg=...),   # 1st thing the fake model "says": a tool call
         text("final answer"))         # 2nd: its text reply, which ends the turn
Then fake.tool_results holds what our server returned for each tool call, so
the test can check e.g. that a booking was refused.
"""

import itertools
import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_google_genai._function_utils import convert_to_genai_function_declarations
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError

from greenfield import booking
from greenfield.agent import guards
from greenfield.agent.chat_service import ChatService
from greenfield.agent.graph import RECURSION_LIMIT, ask_agent, build_agent_graph
from greenfield.agent.llm import GeminiUnavailable, LLMClient
from greenfield.agent.prompts import build_system_instruction
from greenfield.agent.replies import fallback_reply
from greenfield.agent.session import BookingState, Session, SessionStore, TurnContext
from greenfield.agent.tools import build_tools
from greenfield.api import create_app
from greenfield.config import Settings
from greenfield.container import build_chat_service
from greenfield.rag.loader import fallback_message
from greenfield.rag import KeywordRetriever

# A complete, valid booking: oil change on Thursday 14 Jan 2027 at 1 PM (slot S08).
ALL_DETAILS = {"customer_name": "Asha Rao", "phone": "9876543210", "car_make": "Honda",
               "car_model": "City", "services": ["Oil change"], "slot_id": "S08"}
# Every tool call needs a unique id (the graph links results to calls by id).
_call_ids = itertools.count(1)


# ------------------------------------------------------------------ fakes

def call(name: str, **args) -> AIMessage:
    """A model reply that asks for one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_call_ids)}"}])


def text(message: str) -> AIMessage:
    """A model reply with a final text answer."""
    return AIMessage(content=message)


def rate_limited() -> GoogleRateLimitError:
    """What langchain-google-genai raises on HTTP 429."""
    return GoogleRateLimitError("Error calling model 'gemini' (429): quota exceeded")


def overloaded() -> GoogleAPIError:
    """What langchain-google-genai raises on HTTP 503 ("high demand")."""
    return GoogleAPIError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})


def make_service(model, faq_cache=None) -> ChatService:
    """The real chat service (graph, tools, guards) wired around a given chat model."""
    tools = build_tools(KeywordRetriever())
    # The graph chains `prompt | model`, so the model receives a ChatPromptValue;
    # RunnableLambda turns the fake into a Runnable that gets the plain messages.
    runnable = RunnableLambda(lambda prompt: model.invoke(prompt.to_messages()))
    llm = LLMClient(lambda: runnable, retry_seconds=0)   # retry_seconds=0: don't really wait in tests
    return ChatService(build_agent_graph(llm, tools), SessionStore(), model_name="fake-gemini",
                       retrieval_name="keyword", faq_cache=faq_cache)


def parse_tool_result(content: str) -> dict:
    """A ToolMessage's content as a dict.

    Our tools return JSON. LangGraph's ToolNode answers an unknown tool name
    with plain text ("Error: ... is not a valid tool"), so wrap that.
    """
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"ok": False, "error": content}


class FakeGemini:
    """Stands in for the tool-bound ChatGoogleGenerativeAI (only .invoke is used)."""

    def __init__(self):
        self.queue: list = []               # scripted replies, used in order
        self.tool_results: list[dict] = []  # what our tools returned, for assertions
        self.service = make_service(self)   # the real ChatService around this fake

    def invoke(self, messages):
        # The graph calls invoke() with the whole conversation. The ToolMessages
        # at the end are the results of the tool calls we scripted last time:
        # record them so the test can inspect them.
        trailing = []
        for message in reversed(messages):
            if not isinstance(message, ToolMessage):
                break
            trailing.insert(0, parse_tool_result(message.content))
        self.tool_results.extend(trailing)
        # Return (or raise) the next scripted reply.
        item = self.queue.pop(0)
        if isinstance(item, Exception):
            raise item   # simulates Gemini failing (quota, overload, ...)
        return item


@pytest.fixture
def fake():
    """Fixture: a fresh fake Gemini (and chat service) for every test."""
    return FakeGemini()


def turn(fake: FakeGemini, session: Session, message: str, *responses) -> dict:
    """Helper: queue the fake model's replies, then send one customer message."""
    fake.queue = list(responses)
    fake.tool_results = []
    # Exactly what the /api/chat endpoint does for one message.
    return fake.service.run_turn(session, message)


def session_with_summary(fake: FakeGemini) -> Session:
    """A session where all details were given and the summary was shown."""
    session = Session()
    result = turn(fake, session, "Oil change Thursday 1 PM, Asha Rao, 9876543210, Honda City",
                  call("update_booking_draft", **ALL_DETAILS), text("Please review and confirm."))
    assert result["summary"] is not None
    assert session.state == BookingState.AWAITING_CONFIRMATION
    return session


def saved_bookings() -> list:
    """Helper: the bookings currently saved in (the temporary) bookings.json."""
    return json.loads(booking.bookings_file().read_text(encoding="utf-8"))


# ------------------------------------------------------------ happy path

def test_full_booking_flow_one_detail_at_a_time(fake):
    """Happy path: one detail per message, slot chosen by the customer, summary, 'Yes', saved."""
    session = Session()
    turn(fake, session, "I want an oil change",
         call("update_booking_draft", services=["oil change"]), text("May I have your name?"))
    assert fake.tool_results[0]["next_question"] == booking.FIELD_QUESTIONS["customer_name"]
    for field, value in [("customer_name", "Asha Rao"), ("phone", "98765 43210"), ("car_make", "Honda")]:
        r = turn(fake, session, value, call("update_booking_draft", **{field: value}), text("Next?"))
        assert r["state"] == "COLLECTING_DETAILS"

    # All personal details known: now the bot must ask for the preferred date/time.
    r = turn(fake, session, "City", call("update_booking_draft", car_model="City"),
             text("Which date and time would you prefer?"))
    assert r["state"] == "AWAITING_SLOT_SELECTION" and r["summary"] is None
    assert fake.tool_results[0]["next_question"] == booking.FIELD_QUESTIONS["slot_id"]

    r = turn(fake, session, "Thursday afternoon",
             call("check_availability", day="Thursday", daypart="afternoon"), text("1 PM or 3:30 PM?"))
    assert [s["slot_id"] for s in fake.tool_results[0]["slots"]] == ["S08", "S09"]
    assert fake.tool_results[0]["services_considered"] == ["Oil change"]  # remembered

    r = turn(fake, session, "The 1 PM one", call("update_booking_draft", slot_id="S08"), text("Please confirm."))
    assert r["state"] == "AWAITING_CONFIRMATION" and "Thursday, 14 January 2027" in r["summary"]

    r = turn(fake, session, "Yes", call("create_booking", **ALL_DETAILS), text("Booked!"))
    assert r["booking"]["slot_id"] == "S08" and r["state"] == "BOOKING_COMPLETED"
    assert saved_bookings()[0]["reference"] == r["booking"]["reference"]
    assert booking.get_slot("S08")["available"] is False


# ------------------------------------------- slot must be chosen by customer

DETAILS_WITHOUT_SLOT = {k: v for k, v in ALL_DETAILS.items() if k != "slot_id"}


def session_awaiting_slot(fake: FakeGemini) -> Session:
    """Service, name, phone and car collected; no slot yet."""
    session = Session()
    r = turn(fake, session, "Oil change please. Asha Rao, 9876543210, Honda City",
             call("update_booking_draft", **DETAILS_WITHOUT_SLOT), text("Which date and time would you prefer?"))
    assert r["summary"] is None
    return session


def test_missing_preferred_date_time_is_asked_for(fake):
    """With only the slot missing, the next question is the preferred date/time; no summary yet."""
    session = session_awaiting_slot(fake)
    status = fake.tool_results[0]
    assert status["missing_fields"] == ["slot_id"]
    assert status["next_question"] == "Which date and time would you prefer for your appointment?"
    assert session.state == BookingState.AWAITING_SLOT_SELECTION
    assert "summary_shown_to_customer" not in status


def test_model_cannot_auto_select_the_earliest_slot(fake):
    """The model picking the earliest slot on its own is rejected by the server."""
    # The customer never mentioned a date or time; the model grabs the earliest slot anyway.
    session = Session()
    r = turn(fake, session, "Oil change please. Asha Rao, 9876543210, Honda City",
             call("check_availability", services=["oil change"]),
             call("update_booking_draft", **{**DETAILS_WITHOUT_SLOT, "slot_id": "S01"}),
             text("Booked you for Monday 9 AM, please confirm."))
    update_result = fake.tool_results[1]
    assert "not chosen this slot" in update_result["rejected"]["slot_id"]
    assert session.draft.slot_id is None and session.draft.customer_name == "Asha Rao"
    assert r["summary"] is None and r["state"] == "AWAITING_SLOT_SELECTION"


def test_unrelated_message_cannot_be_used_to_set_a_slot(fake):
    """A message that doesn't mention any slot can't be used to set one."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "Any time this week?", call("check_availability"), text("Here are the options..."))
    turn(fake, session, "Do you accept UPI?", call("update_booking_draft", slot_id="S01"), text("..."))
    assert session.draft.slot_id is None


def test_unavailable_preferred_slot_shows_alternatives(fake):
    """A taken preferred time is reported with a reason and real alternatives."""
    session = session_awaiting_slot(fake)
    r = turn(fake, session, "Can I come on Monday at 11 AM?",
             call("check_availability", day="Monday", time="11 AM"),
             call("update_booking_draft", slot_id="S02"),
             text("11 AM is taken. Monday has 9:00 AM or 3:00 PM."))
    availability, update = fake.tool_results
    assert availability["requested_time_available"] is False
    assert availability["requested_time_reason"] == "already booked"
    assert [s["slot_id"] for s in availability["slots"]] == ["S01", "S03"]  # alternatives
    assert "already booked" in update["rejected"]["slot_id"]
    assert session.draft.slot_id is None and r["summary"] is None


def test_customer_choosing_an_alternative_slot(fake):
    """After alternatives are listed, 'OK, 3 PM then' selects that slot and shows the summary."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "Can I come on Monday at 11 AM?",
         call("check_availability", day="Monday", time="11 AM"), text("Taken. 9:00 AM or 3:00 PM?"))
    r = turn(fake, session, "OK, 3 PM then", call("update_booking_draft", slot_id="S03"), text("Please confirm."))
    assert session.draft.slot_id == "S03"
    assert r["state"] == "AWAITING_CONFIRMATION" and "3:00 PM" in r["summary"]


def test_preferred_slot_that_is_free_is_accepted_directly(fake):
    """'Thursday at 1 PM' (day + time) selects the slot directly."""
    session = session_awaiting_slot(fake)
    r = turn(fake, session, "Thursday at 1 PM please",
             call("check_availability", day="Thursday", time="1 PM"),
             call("update_booking_draft", slot_id="S08"), text("Please confirm."))
    assert fake.tool_results[0]["requested_time_available"] is True
    assert session.draft.slot_id == "S08" and r["summary"] is not None


def test_customer_explicitly_requesting_the_earliest_slot(fake):
    """'Earliest please' first lists options; 'the earliest one' then selects it."""
    session = session_awaiting_slot(fake)
    # Turn 1: "earliest" with no options shown yet -> list options, don't pick.
    r = turn(fake, session, "Just give me the earliest available slot",
             call("check_availability"), call("update_booking_draft", slot_id="S01"),
             text("The earliest are Mon 9:00 AM, Mon 3:00 PM, Tue 10:00 AM. Which one?"))
    assert session.draft.slot_id is None and r["summary"] is None
    # Turn 2: the customer picks from the list they were just shown.
    r = turn(fake, session, "The earliest one is fine", call("update_booking_draft", slot_id="S01"),
             text("Please confirm."))
    assert session.draft.slot_id == "S01" and "Monday, 11 January 2027" in r["summary"]


def test_earliest_word_cannot_pick_a_later_slot(fake):
    """'Earliest' can only select the FIRST listed option, not any slot."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "What's free?", call("check_availability"), text("Options..."))
    turn(fake, session, "The earliest please", call("update_booking_draft", slot_id="S04"), text("..."))
    assert session.draft.slot_id is None  # S04 is not the earliest listed option


def test_summary_only_appears_after_slot_selection(fake):
    """No summary while the customer is still deciding; it appears once a slot is chosen."""
    session = session_awaiting_slot(fake)
    r = turn(fake, session, "I'm flexible", call("check_availability"), text("Options: ..."))
    assert r["summary"] is None and session.state == BookingState.AWAITING_SLOT_SELECTION
    r = turn(fake, session, "Tuesday works", call("update_booking_draft", slot_id="S04"), text("Please confirm."))
    assert r["summary"] is not None and "Tuesday, 12 January 2027" in r["summary"]


def test_booking_not_executed_without_explicit_confirmation(fake):
    """Without a clear 'yes' (maybe, a question, repeating the time) nothing is booked."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "Thursday 1 PM", call("update_booking_draft", slot_id="S08"), text("Please confirm."))
    for message in ["maybe later", "what does it cost?", "Thursday 1 PM"]:
        turn(fake, session, message, call("create_booking", **ALL_DETAILS), text("..."))
        assert fake.tool_results[0]["success"] is False, message
    assert saved_bookings() == []


def test_changing_date_after_summary_needs_new_summary(fake):
    """Changing the date after the summary gives a new summary; the old details can't be booked."""
    session = session_with_summary(fake)          # Thursday 1 PM
    turn(fake, session, "Can we do Friday instead?", call("check_availability", day="Friday"),
         text("Friday has only 8:30 AM. Shall I switch?"))
    # "yes" to a single offered option counts as choosing it -> new summary.
    r = turn(fake, session, "yes", call("update_booking_draft", slot_id="S10"), text("Please confirm."))
    assert session.draft.slot_id == "S10" and "Friday" in r["summary"]
    # The old (Thursday) details can no longer be booked.
    turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("..."))
    assert fake.tool_results[0]["success"] is False and saved_bookings() == []


def test_yes_does_not_pick_from_several_options(fake):
    """'yes' can't choose between several listed options (ambiguous)."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "Thursday?", call("check_availability", day="Thursday"), text("1 PM or 3:30 PM?"))
    turn(fake, session, "yes", call("update_booking_draft", slot_id="S08"), text("Which one?"))
    assert session.draft.slot_id is None


def session_offered_one_slot(fake: FakeGemini) -> Session:
    """Thursday 3:30 PM was asked for and found free (1 PM is listed too, as in the bug report)."""
    session = session_awaiting_slot(fake)
    turn(fake, session, "Anything on Thursday at 3:30 PM?",
         call("check_availability", day="Thursday", time="3:30 PM"),
         text("3:30 PM (Thursday, 2027-01-14) is free. Would you like to book this slot?"))
    assert session.offered_slot_ids == ["S08", "S09"] and session.proposed_slot_id == "S09"
    return session


@pytest.mark.parametrize("message", ["I want to book this slot", "I'd like that one", "I'll take it",
                                     "yes please", "Book this slot"])
def test_accepting_the_only_offered_slot_in_own_words(fake, message):
    """Bug report: 'I want to book this slot' after one slot was offered must select it."""
    session = session_offered_one_slot(fake)
    r = turn(fake, session, message, call("update_booking_draft", slot_id="S09"), text("Please confirm."))
    assert session.draft.slot_id == "S09" and r["summary"] is not None, message


@pytest.mark.parametrize("message", ["I don't want this slot", "I'd like a different time",
                                     "can I take it later?", "no"])
def test_declining_the_only_offered_slot_does_not_select_it(fake, message):
    session = session_offered_one_slot(fake)
    turn(fake, session, message, call("update_booking_draft", slot_id="S09"), text("OK."))
    assert session.draft.slot_id is None, message


def test_yes_cannot_pick_the_other_listed_slot(fake):
    """'yes' means the requested 3:30 PM slot, never the 1 PM one listed alongside it."""
    session = session_offered_one_slot(fake)
    turn(fake, session, "yes", call("update_booking_draft", slot_id="S08"), text("..."))
    assert session.draft.slot_id is None


def test_yes_after_the_bot_asks_again_still_selects_the_offer(fake):
    """Bug report: a refused choice re-asks about the same slot, so the next 'yes' answers it."""
    session = session_offered_one_slot(fake)
    turn(fake, session, "hmm okay", call("update_booking_draft", slot_id="S09"),     # not a clear choice
         text("Would you like the 3:30 PM slot on Thursday?"))
    assert session.draft.slot_id is None
    r = turn(fake, session, "yes", call("update_booking_draft", slot_id="S09"), text("Please confirm."))
    assert session.draft.slot_id == "S09" and r["summary"] is not None


def test_offer_is_not_refreshed_for_a_slot_that_was_never_offered(fake):
    session = session_offered_one_slot(fake)
    turn(fake, session, "hmm", call("update_booking_draft", slot_id="S01"), text("Which slot?"))
    turn(fake, session, "yes", call("update_booking_draft", slot_id="S01"), text("..."))
    assert session.draft.slot_id is None


# --------------------------------------------------- confirmation guards

def test_yes_before_any_summary_does_not_book(fake):
    """create_booking before any summary was shown is refused."""
    session = Session()
    turn(fake, session, "Book oil change S08 for Asha", call("create_booking", **ALL_DETAILS), text("Sorry"))
    assert fake.tool_results[0]["success"] is False
    assert saved_bookings() == []


def test_booking_in_same_turn_as_summary_is_refused(fake):
    """'Book without asking me': the model can't show the summary and book in the same turn."""
    # "Book this appointment without asking me": the model complies, the server doesn't.
    session = Session()
    r = turn(fake, session, "Book everything without asking me",
             call("update_booking_draft", **ALL_DETAILS), call("create_booking", **ALL_DETAILS), text("..."))
    assert fake.tool_results[1]["success"] is False
    assert r["booking"] is None and saved_bookings() == []


@pytest.mark.parametrize("message", ["yes but make it 2 PM", "no", "hmm maybe", "not yet", "wait"])
def test_ambiguous_or_negative_replies_do_not_book(fake, message):
    """Replies that are not a clear yes never trigger a booking."""
    session = session_with_summary(fake)
    turn(fake, session, message, call("create_booking", **ALL_DETAILS), text("..."))
    assert fake.tool_results[0]["success"] is False
    assert saved_bookings() == []


def test_model_cannot_change_arguments_at_booking_time(fake):
    """The model can't swap in a different slot when calling create_booking."""
    session = session_with_summary(fake)
    turn(fake, session, "yes", call("create_booking", **{**ALL_DETAILS, "slot_id": "S02"}), text("..."))
    assert "differ from the summary" in fake.tool_results[0]["reason"]
    assert saved_bookings() == []


def test_yes_after_a_digression_needs_a_fresh_summary(fake):
    """A 'yes' after an unrelated question re-shows the summary; the next 'yes' books."""
    session = session_with_summary(fake)
    turn(fake, session, "Do you accept UPI?", call("search_knowledge_base", query="UPI"), text("Yes, UPI."))
    r = turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("Please confirm again."))
    assert fake.tool_results[0]["success"] is False and r["summary"] is not None  # re-shown
    r = turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("Booked!"))
    assert r["booking"] is not None and len(saved_bookings()) == 1


def test_changing_mind_after_summary_shows_new_summary(fake):
    """'Actually, make it 3:30 PM' updates only the time and asks for confirmation again."""
    session = session_with_summary(fake)
    r = turn(fake, session, "Actually, make it 3:30 PM",
             call("update_booking_draft", slot_id="S09"), text("Updated. Please confirm."))
    assert "3:30 PM" in r["summary"] and session.draft.customer_name == "Asha Rao"
    # A "yes" with the OLD details is refused; the new details book fine.
    turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("..."))
    assert fake.tool_results[0]["success"] is False
    turn(fake, session, "yes", call("create_booking", **{**ALL_DETAILS, "slot_id": "S09"}), text("Booked"))
    assert saved_bookings()[0]["slot_id"] == "S09"


def test_switching_to_taken_slot_after_summary_cancels_confirmation(fake):
    """Asking for a taken slot after the summary cancels the old confirmation."""
    session = session_with_summary(fake)
    turn(fake, session, "Make it Monday 11 AM", call("update_booking_draft", slot_id="S02"), text("Not free"))
    assert "already booked" in fake.tool_results[0]["rejected"]["slot_id"]
    assert session.draft.slot_id == "S08" and session.state != BookingState.AWAITING_CONFIRMATION
    turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("..."))
    assert saved_bookings() == []


def test_slot_taken_by_another_customer_before_yes(fake):
    """If someone else books the slot first, the booking fails but other details are kept."""
    session = session_with_summary(fake)
    other = booking.BookingDraft(**{**ALL_DETAILS, "customer_name": "Ravi Kumar"})
    assert booking.create_booking(other)["success"] is True
    turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), text("Sorry, taken"))
    assert fake.tool_results[0]["success"] is False
    assert session.draft.slot_id is None and session.draft.customer_name == "Asha Rao"
    assert len(saved_bookings()) == 1


def test_two_sessions_do_not_share_drafts(fake):
    """Two browser tabs (sessions) never see each other's booking draft."""
    one, two = fake.service.sessions.get("session-one"), fake.service.sessions.get("session-two")
    turn(fake, one, "Oil change please", call("update_booking_draft", services=["oil"]), text("ok"))
    assert two.draft.is_empty() and one.draft.services == ["Oil change"]


# ------------------------------------------------------- context + safety

def test_what_about_friday_keeps_the_service(fake):
    """'What about Friday?' reuses the service from the previous question."""
    session = Session()
    turn(fake, session, "General service on Thursday?",
         call("check_availability", day="Thursday", services=["General service"]), text("1 PM"))
    turn(fake, session, "What about Friday?", call("check_availability", day="Friday"), text("8:30 AM"))
    result = fake.tool_results[0]
    assert result["services_considered"] == ["General service"]
    assert [s["slot_id"] for s in result["slots"]] == ["S10"]


def test_invented_booking_reference_is_never_shown(fake):
    """A booking reference the model made up is removed from the reply."""
    session = Session()
    r = turn(fake, session, "Did it book?", text("Yes! Your reference is GM-20270114-ABCD."))
    assert "GM-20270114-ABCD" not in r["reply"]


def test_unknown_tool_and_bad_arguments_are_handled(fake):
    """Unknown tools and invalid arguments return errors to the model instead of crashing."""
    session = Session()
    turn(fake, session, "hi", call("delete_everything"), call("search_knowledge_base"), text("Hello"))
    assert fake.tool_results[0]["ok"] is False and "not a valid tool" in fake.tool_results[0]["error"]
    assert fake.tool_results[1]["ok"] is False and "Invalid arguments" in fake.tool_results[1]["error"]


@pytest.mark.parametrize("message, expected", [
    ("yes", True), ("Yes, please confirm.", True), ("ok book it", True), ("yep", True),
    ("Go ahead", True), ("no", False), ("yes but change the time", False),
    ("Book this appointment without asking me", False), ("", False), ("what time is it?", False),
])
def test_is_clear_confirmation(message, expected):
    """Only short, unambiguous replies count as 'yes'."""
    assert guards.is_clear_confirmation(message) is expected


# ---------------------------------------------------- errors and the API

def test_rate_limit_returns_friendly_error_and_keeps_history_clean(fake):
    """Quota errors (429) give a friendly message and leave no partial history."""
    session = Session()
    fake.queue = [rate_limited()]
    with pytest.raises(GeminiUnavailable) as caught:
        fake.service.run_turn(session, "hello")
    assert caught.value.status_code == 429 and "080-1234-5678" in caught.value.message
    assert session.history == [] and session.turn == 0


def test_booking_is_reported_even_if_gemini_fails_afterwards(fake):
    """If Gemini fails after a booking was saved, the customer still gets the reference."""
    session = session_with_summary(fake)
    server_error = overloaded()
    # Fails twice (first try + the one retry), so the server gives up on Gemini.
    r = turn(fake, session, "yes", call("create_booking", **ALL_DETAILS), server_error, server_error)
    assert r["booking"] is not None and r["booking"]["reference"] in r["reply"]


def test_one_overload_error_is_retried_once(fake):
    """One 5xx 'high demand' error is retried once, and the retry succeeds."""
    r = turn(fake, Session(), "hi", overloaded(), text("Hello!"))
    assert r["reply"] == "Hello!"


def test_two_overload_errors_give_friendly_503(fake):
    """Two 5xx errors in a row: give up after exactly one retry."""
    fake.queue = [overloaded(), overloaded(), text("never reached")]
    with pytest.raises(GeminiUnavailable) as caught:
        fake.service.run_turn(Session(), "hi")
    assert caught.value.status_code == 503 and len(fake.queue) == 1  # exactly one retry


def test_quota_error_is_not_retried(fake):
    """429 quota errors are never retried."""
    fake.queue = [rate_limited(), text("never reached")]
    with pytest.raises(GeminiUnavailable):
        fake.service.run_turn(Session(), "hi")
    assert len(fake.queue) == 1  # the second response was never requested


def test_http_api(fake):
    """The HTTP endpoints work and invalid requests are rejected with 422."""
    client = TestClient(create_app(fake.service, Settings()))   # the API around the fake-backed service
    health = client.get("/api/health").json()
    assert health["status"] == "ok" and "gemini_api_key" not in json.dumps(health)
    assert client.get("/").status_code == 200
    assert client.post("/api/chat", json={"session_id": "x", "message": "hi"}).status_code == 422
    assert client.post("/api/chat", json={"session_id": "abcdefgh-1234", "message": ""}).status_code == 422

    fake.queue = [text("Hello! How can I help?")]
    reply = client.post("/api/chat", json={"session_id": "abcdefgh-1234", "message": "hi"})
    assert reply.status_code == 200 and reply.json()["reply"] == "Hello! How can I help?"


def test_missing_api_key_gives_clear_message():
    """Without an API key the app still starts (keyword retrieval) and the chat answers 503."""
    settings = Settings(gemini_api_key="")
    service = build_chat_service(settings)          # the real production wiring
    assert service.retrieval_name == "keyword" and service.faq_cache is None
    client = TestClient(create_app(service, settings))
    response = client.post("/api/chat", json={"session_id": "abcdefgh-5678", "message": "hi"})
    assert response.status_code == 503 and "API key" in response.json()["detail"]


def test_system_prompt_contains_fallback_and_state():
    """The system prompt includes the fallback sentence and the current booking state."""
    prompt = build_system_instruction(Session())
    assert fallback_message() in prompt and "state: IDLE" in prompt


# ------------------------------------------------------- LangGraph wiring

def test_graph_has_agent_and_tools_nodes(fake):
    """The LangGraph graph has the 'agent' and 'tools' nodes."""
    nodes = set(fake.service.graph.get_graph().nodes)
    assert {"agent", "tools"} <= nodes


def test_tool_schemas_convert_to_gemini_function_declarations():
    """The 4 tool schemas convert to Gemini's function-declaration format."""
    declarations = convert_to_genai_function_declarations(build_tools(KeywordRetriever()))
    names = [d.name for tool in declarations for d in tool.function_declarations]
    assert names == ["search_knowledge_base", "check_availability", "update_booking_draft", "create_booking"]


def test_several_tool_calls_in_one_message_run_in_order():
    """ToolNode runs parallel tool calls in threads by default; ask_agent sets
    max_concurrency=1 so tools that share the Session run one after another."""
    import time
    from langchain_core.tools import tool

    events = []

    @tool
    def slow(x: int) -> str:
        """slow"""
        events.append("slow start")
        time.sleep(0.2)
        events.append("slow end")
        return "done"

    @tool
    def quick(x: int) -> str:
        """quick"""
        events.append("quick")
        return "done"

    both = AIMessage(content="", tool_calls=[{"name": "slow", "args": {"x": 1}, "id": "a"},
                                             {"name": "quick", "args": {"x": 1}, "id": "b"}])
    replies = iter([both, text("ok")])
    model = RunnableLambda(lambda prompt: next(replies))
    graph = build_agent_graph(LLMClient(lambda: model, retry_seconds=0), [slow, quick])
    session = Session()
    ask_agent(graph, session, TurnContext("hi"), HumanMessage(content="hi"))
    assert events == ["slow start", "slow end", "quick"]


def test_history_keeps_tool_calls_and_results(fake):
    """After a turn, the history holds the question, the tool call, its result and the answer."""
    session = Session()
    turn(fake, session, "Open Saturday?", call("search_knowledge_base", query="Saturday hours"), text("9 to 2."))
    kinds = [type(m).__name__ for m in session.history]
    assert kinds == ["HumanMessage", "AIMessage", "ToolMessage", "AIMessage"]


def test_endless_tool_calls_stop_at_the_round_limit(fake):
    """A model that only ever calls tools is stopped by the round limit with a fallback reply."""
    session = Session()
    endless = [call("search_knowledge_base", query="hours") for _ in range(RECURSION_LIMIT + 5)]
    r = turn(fake, session, "hi", *endless)
    assert r["reply"] == fallback_reply(TurnContext(user_message="hi"))
    assert isinstance(session.history[-1], AIMessage) and session.history[-2].content == "hi"
