"""Tests for the semantic FAQ cache (greenfield/rag/semantic_cache.py) and its policy
(greenfield/agent/faq_policy.py), including end-to-end behaviour in the chat service.

Offline HashingEmbeddings are used, so "similar" here means "same content
words". The threshold/key-term logic is the same code that runs with Gemini.
"""

import pytest

from greenfield.agent.faq_policy import FaqCachePolicy, key_terms
from greenfield.agent.session import BookingState, Session, TurnContext
from greenfield.rag import HashingEmbeddings, SemanticCache
from test_agent import ALL_DETAILS, FakeGemini, call, make_service, text

SATURDAY = "What time do you open on Saturday?"
SATURDAY_ANSWER = "On Saturdays we're open from 9:00 AM to 2:00 PM."


class FakeClock:
    """A clock the test can move forward."""

    def __init__(self):
        self.now = 1_000.0

    def __call__(self):
        return self.now


def make_cache(**overrides) -> SemanticCache:
    """Helper: a cache with offline embeddings and the production key-term rule."""
    settings = {"threshold": 0.9, "max_entries": 10, "ttl_seconds": 3600, **overrides}
    return SemanticCache(HashingEmbeddings(), key_terms=key_terms, **settings)


def remember(cache: SemanticCache, question: str, answer: str) -> None:
    """Helper: store one answer the way the chat service does."""
    cache.store(question, cache.embed(question), answer)


def ask(cache: SemanticCache, question: str):
    """Helper: look a question up the way the chat service does."""
    return cache.lookup(question, cache.embed(question))


# ------------------------------------------------------------- the cache itself

def test_same_question_reworded_is_a_hit():
    """Different case/punctuation/filler words -> same meaning -> cached answer."""
    cache = make_cache()
    remember(cache, SATURDAY, SATURDAY_ANSWER)
    hit = ask(cache, "what time do you open on saturday")
    assert hit is not None and hit.answer == SATURDAY_ANSWER and hit.similarity > 0.99


def test_different_weekday_is_never_a_hit_even_with_a_low_threshold():
    """'Sunday' must not reuse Saturday's answer: key terms must match exactly."""
    cache = make_cache(threshold=0.0)   # even if every vector counted as similar...
    remember(cache, SATURDAY, SATURDAY_ANSWER)
    assert ask(cache, "What time do you open on Sunday?") is None   # ...the key terms differ


def test_different_service_is_never_a_hit():
    """A price answer for one service is never reused for another service."""
    cache = make_cache(threshold=0.0)
    remember(cache, "How much is an oil change?", "An oil change costs ₹2,500.")
    assert ask(cache, "How much is a tyre rotation?") is None
    assert ask(cache, "How much is an oil change?") is not None


def test_unrelated_question_is_a_miss():
    """A question about something else stays below the similarity threshold."""
    cache = make_cache()
    remember(cache, SATURDAY, SATURDAY_ANSWER)
    assert ask(cache, "Do you accept UPI?") is None


def test_entries_expire_after_the_ttl():
    """Old answers are dropped after their time-to-live."""
    clock = FakeClock()
    cache = make_cache(ttl_seconds=60, clock=clock)
    remember(cache, SATURDAY, SATURDAY_ANSWER)
    clock.now += 61
    assert ask(cache, SATURDAY) is None and len(cache) == 0


def test_knowledge_base_change_empties_the_cache():
    """When the KB fingerprint changes, every cached answer may be outdated."""
    version = {"value": "kb-v1"}
    cache = make_cache(version=lambda: version["value"])
    remember(cache, SATURDAY, SATURDAY_ANSWER)
    version["value"] = "kb-v2"
    assert ask(cache, SATURDAY) is None


def test_least_recently_used_entry_is_evicted():
    """With max_entries reached, the least recently USED entry goes first."""
    cache = make_cache(max_entries=2)
    remember(cache, "Do you accept UPI?", "Yes, UPI is accepted.")
    remember(cache, "Is there free Wi-Fi?", "Yes, free Wi-Fi.")
    ask(cache, "Do you accept UPI?")                     # UPI is now recently used
    remember(cache, "Do you have a kids play area?", "Yes.")
    assert ask(cache, "Do you accept UPI?") is not None
    assert ask(cache, "Is there free Wi-Fi?") is None   # evicted


def test_rewording_replaces_instead_of_duplicating():
    """Storing a near-identical question replaces the older entry."""
    cache = make_cache()
    remember(cache, SATURDAY, "old answer")
    remember(cache, "what time do you open on saturday?", SATURDAY_ANSWER)
    assert len(cache) == 1 and ask(cache, SATURDAY).answer == SATURDAY_ANSWER


# ------------------------------------------------------------------- the policy

@pytest.mark.parametrize("message", [
    "Do you accept UPI?", "What time do you open on Saturday?", "Is the Wi-Fi free?",
    "How much is a general service?",
])
def test_general_questions_are_cacheable(message):
    """Impersonal, time-independent questions may use the cache."""
    assert FaqCachePolicy().is_cacheable_question(message) is True


@pytest.mark.parametrize("message", [
    "My number is 98765 43210, are you open Saturday?",   # personal data
    "I'm Asha, do you accept UPI?",                       # a name
    "write to me at asha@example.com",                    # e-mail
    "Are you open today?",                                # answer depends on the date
    "Is Saturday 9:30 available?",                        # availability changes
    "I want to book an oil change",                       # booking intent
    "What is my booking reference?",
    "x" * 300,                                            # too long to be a plain FAQ
])
def test_personal_booking_or_time_dependent_messages_are_not_cacheable(message):
    """Personal, booking-related or date-relative messages never touch the cache."""
    assert FaqCachePolicy().is_cacheable_question(message) is False


def test_cache_is_never_read_during_a_booking():
    """Mid-booking messages ('yes', 'the 1 PM one') never get cached FAQ answers."""
    session = Session()
    session.draft.services = ["Oil change"]
    session.state = BookingState.COLLECTING_DETAILS
    assert FaqCachePolicy().may_lookup(session, "Do you accept UPI?") is False
    assert FaqCachePolicy().may_lookup(Session(), "Do you accept UPI?") is True


def test_only_pure_knowledge_base_answers_are_stored():
    """Answers that used availability (or nothing at all) are not stored."""
    policy = FaqCachePolicy()
    kb_only = TurnContext("Do you accept UPI?", tools_called=["search_knowledge_base"])
    with_slots = TurnContext("Do you accept UPI?", tools_called=["search_knowledge_base", "check_availability"])
    no_tools = TurnContext("Do you accept UPI?")
    assert policy.may_store(Session(), kb_only, started_fresh=True) is True
    assert policy.may_store(Session(), kb_only, started_fresh=False) is False   # earlier context
    assert policy.may_store(Session(), with_slots, started_fresh=True) is False
    assert policy.may_store(Session(), no_tools, started_fresh=True) is False


def test_key_terms_capture_days_services_and_numbers():
    """Key terms = what the question is specifically about."""
    assert key_terms("Are you open on Sat?") == {"Saturday"}
    assert key_terms("Price of an oil change?") == {"Oil change"}
    assert key_terms("Free pick-up within 10 km?") == {"10"}


# ------------------------------------------------- end to end in the chat service

@pytest.fixture
def cached_bot():
    """A FakeGemini whose chat service has a real semantic cache."""
    fake = FakeGemini()
    fake.service = make_service(fake, faq_cache=make_cache())
    return fake


def ask_bot(fake: FakeGemini, session: Session, message: str, *responses) -> dict:
    """Helper: queue the fake model's replies, then send one message."""
    fake.queue = list(responses)
    return fake.service.run_turn(session, message)


def test_second_customer_gets_the_cached_answer_without_an_llm_call(cached_bot):
    """Customer 1's FAQ answer is reused for customer 2's same question: no model call."""
    first = ask_bot(cached_bot, Session(), SATURDAY,
                    call("search_knowledge_base", query="Saturday hours"), text(SATURDAY_ANSWER))
    assert first["cached"] is False

    second_session = Session()
    unused = text("the model must not be called")
    second = ask_bot(cached_bot, second_session, "what time do you open on saturday", unused)
    assert second["cached"] is True and second["reply"] == SATURDAY_ANSWER
    assert cached_bot.queue == [unused]                       # the LLM was never invoked
    assert [type(m).__name__ for m in second_session.history] == ["HumanMessage", "AIMessage"]


def test_answers_needing_conversation_context_are_not_cached(cached_bot):
    """A question asked mid-conversation may depend on context, so it is not stored."""
    session = Session()
    ask_bot(cached_bot, session, "hi", text("Hello! How can I help?"))
    ask_bot(cached_bot, session, SATURDAY, call("search_knowledge_base", query="Saturday"), text(SATURDAY_ANSWER))
    assert len(cached_bot.service.faq_cache) == 0


def test_cached_answers_are_not_used_inside_a_booking(cached_bot):
    """Once a booking is in progress, the same question goes to the agent again."""
    ask_bot(cached_bot, Session(), SATURDAY, call("search_knowledge_base", query="Saturday"), text(SATURDAY_ANSWER))
    session = Session()
    ask_bot(cached_bot, session, "Oil change please, Asha Rao, 9876543210, Honda City",
            call("update_booking_draft", **{k: v for k, v in ALL_DETAILS.items() if k != "slot_id"}),
            text("Which date and time would you prefer?"))
    result = ask_bot(cached_bot, session, SATURDAY, call("search_knowledge_base", query="Saturday"),
                     text("9 AM to 2 PM. Which date and time would you prefer?"))
    assert result["cached"] is False and session.draft.customer_name == "Asha Rao"


def test_embedding_failure_skips_the_cache_but_still_answers(cached_bot, monkeypatch):
    """If the embedding API fails, the cache is skipped and the agent answers normally."""
    def broken(_question):
        raise ConnectionError("embedding API down")
    monkeypatch.setattr(cached_bot.service.faq_cache, "embed", broken)
    result = ask_bot(cached_bot, Session(), SATURDAY,
                     call("search_knowledge_base", query="Saturday"), text(SATURDAY_ANSWER))
    assert result["reply"] == SATURDAY_ANSWER and result["cached"] is False
