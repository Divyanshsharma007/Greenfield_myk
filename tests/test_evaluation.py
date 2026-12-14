"""Tests for the RAG evaluation (greenfield/evaluation) and the retrieval confidence feature.

The metric functions are checked on small hand-worked examples; the full
pipeline runs offline (hashing embeddings, scripted fake Gemini).
"""

import json

import pytest
from langchain_core.documents import Document
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda

from greenfield.agent.session import Session, TurnContext
from greenfield.agent.tools import LOW_CONFIDENCE_WARNING, build_tools, knowledge_result
from greenfield.config import Settings
from greenfield.evaluation import faithfulness, metrics, retrieval_eval, runner
from greenfield.rag.loader import SECTION_KEY, fallback_message
from greenfield.rag import HashingEmbeddings, KnowledgeIndex, VectorRetriever
from greenfield.rag.confidence import ConfidenceBands, level_for_score, retrieval_confidence
from greenfield.booking import storage
from test_agent import FakeGemini, call, make_service, text

BANDS = ConfidenceBands(high=0.70, medium=0.66)


# ------------------------------------------------------------------ metrics

def test_hit_recall_precision_and_mrr_on_a_worked_example():
    """Two relevant sections; the retriever finds one at rank 2 and one at rank 3."""
    retrieved, relevant = ["Hours", "Loaner Cars", "Services & Pricing"], {"Loaner Cars", "Services & Pricing"}
    assert metrics.hit_at_k(retrieved, relevant, 1) == 0.0
    assert metrics.hit_at_k(retrieved, relevant, 2) == 1.0
    assert metrics.recall_at_k(retrieved, relevant, 2) == 0.5
    assert metrics.recall_at_k(retrieved, relevant, 3) == 1.0
    assert metrics.precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank(retrieved, relevant) == 0.5
    assert metrics.context_precision(retrieved, relevant) == pytest.approx(2 / 3)


def test_precision_counts_missing_places_and_duplicate_chunks_count_once():
    """Returning 1 result for k=3 gives P@3 = 1/3; a section split in two chunks counts once."""
    assert metrics.precision_at_k(["Hours"], {"Hours"}, 3) == pytest.approx(1 / 3)
    assert metrics.max_precision_at_k({"Hours"}, 3) == pytest.approx(1 / 3)
    assert metrics.recall_at_k(["Hours", "Hours", "Payment"], {"Payment"}, 2) == 1.0
    assert metrics.context_precision([], {"Hours"}) is None
    assert metrics.reciprocal_rank(["Payment"], {"Hours"}) == 0.0
    with pytest.raises(ValueError):
        metrics.recall_at_k(["Hours"], set(), 1)


def test_auroc_and_best_threshold():
    """Perfect separation = 1.0, identical scores = 0.5; ties go to the higher (safer) threshold."""
    assert metrics.auroc([0.8, 0.9], [0.1, 0.2]) == 1.0
    assert metrics.auroc([0.5], [0.5]) == 0.5
    assert metrics.auroc([], [0.1]) is None
    best = metrics.best_threshold([0.7, 0.8], [0.5, 0.6])
    assert best["threshold"] == 0.7 and best["balanced"] == 1.0
    row = metrics.threshold_table([0.7, 0.8], [0.5, 0.75], [0.72])[0]
    assert row["answered"] == 0.5 and row["abstained"] == 0.5


# --------------------------------------------------------------- confidence

def vector_doc(section: str, score: float) -> Document:
    return Document(page_content="x", metadata={SECTION_KEY: section, "relevance": score, "retriever": "vector"})


def test_confidence_levels_follow_the_calibrated_bands():
    assert level_for_score(0.72, BANDS) == "high"
    assert level_for_score(0.70, BANDS) == "high"
    assert level_for_score(0.67, BANDS) == "medium"
    assert level_for_score(0.61, BANDS) == "low"
    assert level_for_score(None, BANDS) == "none"
    with pytest.raises(ValueError):
        ConfidenceBands(high=0.5, medium=0.6)


def test_retrieval_confidence_uses_the_best_vector_score_and_skips_keyword_results():
    docs = [vector_doc("Hours", 0.64), vector_doc("Contact", 0.71)]
    assert retrieval_confidence(docs, BANDS) == {"level": "high", "score": 0.71}
    assert retrieval_confidence([], BANDS) == {"level": "none", "score": None}
    keyword_doc = Document(page_content="x", metadata={SECTION_KEY: "Hours", "relevance": 6.0, "retriever": "keyword"})
    assert retrieval_confidence([keyword_doc], BANDS) is None     # no cosine score, no level


def test_low_confidence_adds_a_warning_for_the_model():
    low = knowledge_result([vector_doc("Hours", 0.61)], {"level": "low", "score": 0.61})
    high = knowledge_result([vector_doc("Hours", 0.75)], {"level": "high", "score": 0.75})
    assert low["instruction"].startswith(LOW_CONFIDENCE_WARNING) and low["confidence"]["level"] == "low"
    assert LOW_CONFIDENCE_WARNING not in high["instruction"]
    assert "confidence" not in knowledge_result([vector_doc("Hours", 0.75)])   # feature off


def test_search_tool_reports_confidence_when_bands_are_configured():
    index = KnowledgeIndex(HashingEmbeddings(), "hashing-test", folder=storage.vector_index_dir)
    retriever = VectorRetriever(embeddings=HashingEmbeddings(), index=index, min_score=0.1)
    config = {"configurable": {"session": Session(), "ctx": TurnContext("UPI?")}}
    with_bands = build_tools(retriever, confidence_bands=ConfidenceBands(high=0.3, medium=0.2))[0]
    without = build_tools(retriever)[0]
    result = with_bands.invoke({"query": "Do you accept UPI?"}, config)
    assert result["confidence"]["level"] in {"high", "medium", "low"} and result["confidence"]["score"] > 0
    assert "confidence" not in without.invoke({"query": "Do you accept UPI?"}, config)


# ------------------------------------------------------------- evaluation set

def test_eval_set_is_valid_and_balanced():
    """Every label names a real section; answerable questions have key facts; both kinds present."""
    questions = retrieval_eval.load_eval_set()
    answerable = [q for q in questions if q["relevant"]]
    assert len(questions) >= 50 and len(questions) - len(answerable) >= 10
    assert all(q["key_facts"] for q in answerable)
    assert {q["kind"] for q in answerable} >= {"direct", "paraphrase", "noisy", "multi-section"}


def test_eval_set_with_an_unknown_section_is_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"questions": [{"id": "x", "question": "?", "relevant": ["Nope"],
                                              "key_facts": [], "kind": "direct"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown section"):
        retrieval_eval.load_eval_set(bad)


# ------------------------------------------------------------ answer checks

def test_numeric_grounding_flags_numbers_missing_from_the_context():
    context = "Oil change | ₹2,500 | 45 min. Saturday: 9:00 AM – 2:00 PM"
    assert faithfulness.numeric_grounding("It costs Rs 2500 and takes 45 minutes.", context)["score"] == 1.0
    assert faithfulness.numeric_grounding("We open at 9 AM on Saturday.", context)["score"] == 1.0
    bad = faithfulness.numeric_grounding("It costs ₹3,000.", context)
    assert bad["unsupported_numbers"] == ["3000"] and bad["score"] == 0.0
    # The fallback sentence's phone number is always allowed.
    assert faithfulness.numeric_grounding(fallback_message(), "")["score"] == 1.0


def test_key_fact_recall_accepts_alternative_spellings():
    assert faithfulness.key_fact_recall("Open 9 AM to 2 PM", ["9:00|9 am", "2:00|2 pm"]) == 1.0
    assert faithfulness.key_fact_recall("Open 9 AM", ["9:00|9 am", "2:00|2 pm"]) == 0.5
    assert faithfulness.key_fact_recall("anything", []) is None
    assert faithfulness.is_fallback(fallback_message()) and not faithfulness.is_fallback("We open at 9.")


def test_retrieved_context_reads_the_search_tool_messages():
    result = {"found": True, "sections": [{"title": "Hours", "content": "Sat 9-2"}],
              "confidence": {"level": "high", "score": 0.73}}
    history = [ToolMessage(content=json.dumps(result), name="search_knowledge_base", tool_call_id="1"),
               ToolMessage(content="{}", name="check_availability", tool_call_id="2")]
    context = faithfulness.retrieved_context(history)
    assert context == {"searched": True, "sections": ["Hours:\nSat 9-2"], "confidence_levels": ["high"]}


class FakeJudgeModel:
    """Stands in for ChatGoogleGenerativeAI: with_structured_output returns a scripted verdict."""

    def __init__(self, verdict):
        self.verdict, self.prompts = verdict, []

    def with_structured_output(self, schema):
        def judge(prompt):
            self.prompts.append(prompt.to_string())
            return self.verdict
        return RunnableLambda(judge)


def test_llm_judge_chain_scores_supported_claims():
    verdict = faithfulness.FaithfulnessVerdict(claims=[
        faithfulness.ClaimVerdict(claim="Open 9-2 on Saturday", supported=True),
        faithfulness.ClaimVerdict(claim="Free coffee for everyone", supported=False)])
    model = FakeJudgeModel(verdict)
    result = faithfulness.judge_score(faithfulness.build_judge(model).invoke({"context": "CTX", "answer": "ANS"}))
    assert result == {"claims": 2, "supported": 1, "unsupported_claims": ["Free coffee for everyone"], "score": 0.5}
    assert "CTX" in model.prompts[0] and "ANS" in model.prompts[0]
    assert faithfulness.judge_score(faithfulness.FaithfulnessVerdict(claims=[]))["score"] == 1.0


# ---------------------------------------------------------------- end to end

def test_offline_retrieval_evaluation_meets_regression_floors():
    """The full retrieval + confidence evaluation runs offline. The floors are a bit
    below the measured values (hit@3 0.857, MRR 0.806, abstention 0.917) so a
    real regression fails the test."""
    questions = retrieval_eval.load_eval_set()
    result = runner.evaluate_retrieval(Settings(embedding_provider="hashing"), questions)
    ranking, production = result["ranking"]["summary"], result["production"]["summary"]
    assert ranking["hit@3"] >= 0.80 and ranking["mrr"] >= 0.75
    assert production["correct_abstention_rate"] >= 0.85
    assert result["confidence"]["auroc"] >= 0.85
    assert result["confidence"]["levels"] is None            # no calibrated bands for hashing


def test_answer_evaluation_with_a_scripted_agent():
    """One grounded answer, one invented price, one correct fallback."""
    fake = FakeGemini()
    service = make_service(fake)
    questions = [
        {"id": "a", "question": "How much is an oil change?", "relevant": ["Services & Pricing"],
         "key_facts": ["2,500|2500"], "kind": "direct"},
        {"id": "b", "question": "How much is a tyre rotation?", "relevant": ["Services & Pricing"],
         "key_facts": ["1,200|1200"], "kind": "direct"},
        {"id": "c", "question": "Do you paint cars?", "relevant": [], "key_facts": [], "kind": "unanswerable"},
    ]
    fake.queue = [call("search_knowledge_base", query="oil change price"), text("An oil change costs ₹2,500."),
                  call("search_knowledge_base", query="tyre rotation price"), text("A tyre rotation costs ₹999."),
                  call("search_knowledge_base", query="painting"), text(fallback_message())]
    summary = runner.evaluate_answers(service, questions)["summary"]
    assert summary["errors"] == 0 and summary["search_tool_used"] == 1.0
    assert summary["answers_with_unsupported_numbers"] == ["b"]       # ₹999 is not in the KB
    assert summary["key_fact_recall"] == 0.5
    assert summary["correct_abstention_rate"] == 1.0 and summary["false_abstention_rate"] == 0.0


def test_polite_scope_declines_count_as_abstentions():
    assert faithfulness.answer_outcome(fallback_message()) == "fallback"
    assert faithfulness.answer_outcome("I can only help with Greenfield Motors service questions.") == "declined"
    assert faithfulness.answer_outcome("We open at 9 AM on Saturday.") == "answered"
