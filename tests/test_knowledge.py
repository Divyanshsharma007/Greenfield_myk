"""Tests for knowledge-base parsing, the catalogue and the keyword (fallback) retriever.

These read the real starter_data/knowledge_base.md, so they also confirm
that prices, durations and hours are parsed from the file correctly.
"""

from greenfield import booking
from greenfield.agent.tools import knowledge_result
from greenfield.rag.loader import fallback_message, get_kb_sections, section_title
from greenfield.rag import KeywordRetriever


def search(query: str) -> dict:
    """Helper: what the search tool would return with keyword retrieval."""
    return knowledge_result(KeywordRetriever().invoke(query))


def titles(query: str) -> list[str]:
    """Helper: the titles of the sections keyword retrieval returns for a question."""
    return [s["title"] for s in search(query)["sections"]]


def test_kb_is_split_into_all_sections():
    """The KB file is split at every '## ' heading into the 8 topics, in file order."""
    names = [section_title(s) for s in get_kb_sections()]
    assert names == ["Hours", "Services & Pricing", "Loaner Cars", "Waiting Area",
                     "Cancellation Policy", "Pick-up & Drop", "Payment", "Contact"]


def test_saturday_opening_question_retrieves_hours_first():
    """'open' is a synonym of the Hours section, so Hours must rank first."""
    assert titles("What time do you open on Saturday?")[0] == "Hours"


def test_price_question_retrieves_pricing():
    """A price question returns the price table, including the real price of a tyre rotation."""
    result = search("How much is a tyre rotation?")
    assert result["found"] is True
    assert result["sections"][0]["title"] == "Services & Pricing"
    assert "₹1,200" in result["sections"][0]["content"]


def test_loaner_question_retrieves_loaner_section():
    """A loaner question returns the Loaner Cars section first."""
    assert titles("Can I get a loaner car?")[0] == "Loaner Cars"


def test_multi_section_question_returns_both_sections():
    """Questions needing two sections (loaner rule + oil change duration) get both."""
    found = titles("Can I get a loaner for an oil change?")
    assert "Loaner Cars" in found and "Services & Pricing" in found


def test_unsupported_questions_are_not_found():
    """Topics the KB doesn't cover return found=False plus the fallback with the real phone number."""
    for query in ["Is there EV charging?", "Do you paint cars?", "What's the weather like?"]:
        result = search(query)
        assert result["found"] is False, query
        assert "080-1234-5678" in result["instruction"]


def test_loosely_related_results_still_carry_the_abstain_instruction():
    """Even a loose match tells the model to fall back if the sections don't answer the question."""
    # "offer" points to the services list; EV charging is not in it, so the
    # instruction tells the model to fall back instead of guessing.
    result = search("Do you offer EV charging?")
    assert "EV" not in result["sections"][0]["content"]
    assert fallback_message() in result["instruction"]


def test_fallback_message_uses_real_phone_number():
    """The 'I don't know' sentence uses the phone number from the KB Contact section."""
    message = fallback_message()
    assert message.startswith("I don't have that information in our dealership knowledge base.")
    assert "080-1234-5678" in message


def test_services_prices_and_durations_are_parsed_from_kb():
    """Prices and durations come from the KB table (nothing hardcoded in Python)."""
    services = booking.get_services()
    assert services["Oil change"] == {"price": 2500, "duration_minutes": 45}
    assert services["General service"] == {"price": 6500, "duration_minutes": 180}
    assert services["AC check & refill"] == {"price": 1800, "duration_minutes": 60}
    assert len(services) == 6


def test_opening_hours_are_parsed_from_kb():
    """Opening hours come from the KB, including the 'Monday–Friday' range and closed Sunday."""
    hours = booking.get_opening_hours()
    assert hours["Saturday"][1].hour == 14
    assert hours["Wednesday"][0].hour == 8 and hours["Wednesday"][1].hour == 18
    assert hours["Sunday"] is None


def test_service_name_matching():
    """Customer wording ('oil', 'Tire Rotation', 'brakes') maps to official KB names; unknown -> None."""
    assert booking.canonical_service("oil") == "Oil change"
    assert booking.canonical_service("Tire Rotation") == "Tyre rotation"
    assert booking.canonical_service("AC check and refill") == "AC check & refill"
    assert booking.canonical_service("brakes") == "Brake inspection"
    assert booking.canonical_service("paint job") is None


def test_normalize_services_splits_unknown_and_removes_duplicates():
    """Duplicates collapse to one service and unknown services are reported, not dropped silently."""
    valid, unknown = booking.normalize_services(["oil", "Oil change", "wheel alignment"])
    assert valid == ["Oil change"]
    assert unknown == ["wheel alignment"]


def test_services_mentioned_in_free_text():
    """Service names and nicknames are recognised inside a sentence (used by the FAQ cache)."""
    assert booking.services_mentioned("How much is an oil change and a tyre rotation?") == {
        "Oil change", "Tyre rotation"}
    assert booking.services_mentioned("Do you take cards?") == set()
