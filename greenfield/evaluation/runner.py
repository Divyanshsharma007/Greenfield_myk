"""
Runs the evaluation: retrieval, confidence and (optionally) answer faithfulness.

Everything runs on a TEMPORARY data folder, so data/ (bookings, slots, the saved
index) is never touched. An existing saved FAISS index is copied there first,
so the knowledge base is not embedded again.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from pathlib import Path

from greenfield.agent.chat_service import ChatService
from greenfield.agent.graph import build_agent_graph
from greenfield.agent.llm import GeminiUnavailable, LLMClient, gemini_model_factory
from greenfield.agent.session import Session, SessionStore
from greenfield.agent.tools import build_tools
from greenfield.booking import storage
from greenfield.config import DEFAULT_DATA_DIR, Settings
from greenfield.container import CONFIDENCE_BANDS, DEFAULT_MIN_RELEVANCE, build_retriever
from greenfield.evaluation import faithfulness, metrics, retrieval_eval
from greenfield.rag.loader import fallback_message
from greenfield.rag import HashingEmbeddings, KeywordRetriever, KnowledgeIndex, VectorRetriever, build_embeddings
from greenfield.rag.confidence import LEVELS, ConfidenceBands, level_for_score
from greenfield.rag.embeddings import embedding_model_id

log = logging.getLogger("greenfield.evaluation")

# Candidate relevance floors shown in the report, on each provider's own score scale.
THRESHOLDS_TO_SHOW = {"gemini": (0.55, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70),
                      "hashing": (0.02, 0.05, 0.10, 0.15, 0.20, 0.30)}


# ---------------------------------------------------------------------------
# Set-up
# ---------------------------------------------------------------------------

def use_temporary_data_dir() -> Path:
    """Point the app's storage at a fresh temp folder (with a copy of the saved index)."""
    folder = Path(tempfile.mkdtemp(prefix="gm-eval-"))
    saved_index = DEFAULT_DATA_DIR / "vector_index"
    if saved_index.exists():
        shutil.copytree(saved_index, folder / "vector_index")
    storage.DATA_DIR = folder
    storage.ensure_data_files()
    return folder


def query_cached(embeddings):
    """LangChain's CacheBackedEmbeddings with a query cache: each question is
    embedded once, although it is searched with several retriever settings."""
    from langchain_classic.embeddings import CacheBackedEmbeddings
    from langchain_core.stores import InMemoryByteStore
    return CacheBackedEmbeddings.from_bytes_store(
        embeddings, InMemoryByteStore(), namespace="eval", query_embedding_cache=True, key_encoder="sha256")


def embeddings_for(settings: Settings):
    """(embeddings, model id) for the configured provider."""
    if settings.embedding_provider == "hashing":
        return HashingEmbeddings(), "hashing"
    return build_embeddings(settings), embedding_model_id(settings)


# ---------------------------------------------------------------------------
# Retrieval + confidence
# ---------------------------------------------------------------------------

def evaluate_retrieval(settings: Settings, questions: list[dict]) -> dict:
    """Measure the ranking, the production retriever, the keyword baseline and confidence."""
    raw, model_id = embeddings_for(settings)
    embeddings = query_cached(raw)
    index = KnowledgeIndex(embeddings, model_id, folder=storage.vector_index_dir)
    floor = settings.min_relevance
    if floor is None:
        floor = DEFAULT_MIN_RELEVANCE.get(settings.embedding_provider, 0.5)

    # Plain similarity ranking over all chunks (lambda 1.0 = no diversity, no floor).
    ranking = retrieval_eval.run_retriever(
        VectorRetriever(embeddings=embeddings, index=index, top_k=5, fetch_k=8, lambda_mult=1.0, min_score=-1.0),
        questions)
    # Exactly the chatbot's retriever (floor + MMR + top_k). No keyword fallback
    # here: an embedding error must fail the evaluation, not hide in the numbers.
    production = retrieval_eval.run_retriever(
        VectorRetriever(embeddings=embeddings, index=index, top_k=settings.retrieval_top_k,
                        fetch_k=settings.retrieval_fetch_k, lambda_mult=settings.mmr_lambda, min_score=floor),
        questions)
    keyword = retrieval_eval.run_retriever(KeywordRetriever(max_sections=settings.retrieval_top_k), questions)

    bands = CONFIDENCE_BANDS.get(settings.embedding_provider)
    return {
        "provider": settings.embedding_provider,
        "model": model_id,
        "min_relevance": floor,
        "ranking": {"summary": retrieval_eval.summarize_ranking(ranking),
                    "by_kind": retrieval_eval.summarize_by_kind(ranking),
                    "misses_at_1": [r for r in ranking if r["relevant"]
                                    and not metrics.hit_at_k(r["retrieved"], set(r["relevant"]), 1)],
                    "results": ranking},
        "production": {"summary": retrieval_eval.summarize_production(production, k=settings.retrieval_top_k),
                       "results": production},
        "keyword_baseline": {"summary": retrieval_eval.summarize_ranking(keyword, ks=(1, 3)),
                             "production": retrieval_eval.summarize_production(keyword, k=settings.retrieval_top_k)},
        "confidence": evaluate_confidence(ranking, production, bands,
                                          THRESHOLDS_TO_SHOW.get(settings.embedding_provider, (floor,))),
    }


def evaluate_confidence(ranking: list[dict], production: list[dict], bands: ConfidenceBands | None,
                        thresholds=(0.60,)) -> dict:
    """Is the top similarity score a trustworthy confidence signal?

    * AUROC: does the score separate answerable from unanswerable questions?
    * threshold table: what each possible relevance floor would answer / block
    * per confidence level (as the chatbot assigns it): how many questions land
      there, how many are unanswerable, and how often the top section is right
    """
    positive, negative = retrieval_eval.top_scores(ranking)
    result = {
        "auroc": metrics.auroc(positive, negative),
        "answerable_score_range": [min(positive), max(positive)] if positive else None,
        "unanswerable_score_range": [min(negative), max(negative)] if negative else None,
        "best_threshold": metrics.best_threshold(positive, negative),
        "thresholds": metrics.threshold_table(positive, negative, thresholds),
        "bands": None,
        "levels": None,
    }
    if bands is None:
        return result

    levels = {level: {"questions": 0, "answerable": 0, "unanswerable": 0, "top1_correct": 0} for level in LEVELS}
    for r in production:
        level = level_for_score(r["scores"][0] if r["scores"] else None, bands)
        row = levels[level]
        row["questions"] += 1
        if r["relevant"]:
            row["answerable"] += 1
            row["top1_correct"] += int(metrics.hit_at_k(r["retrieved"], set(r["relevant"]), 1))
        else:
            row["unanswerable"] += 1
    for row in levels.values():
        row["top1_accuracy"] = row["top1_correct"] / row["answerable"] if row["answerable"] else None
    result["bands"] = {"high": bands.high, "medium": bands.medium}
    result["levels"] = levels
    return result


# ---------------------------------------------------------------------------
# Answers: faithfulness through the real agent
# ---------------------------------------------------------------------------

def build_eval_service(settings: Settings, rate_limiter) -> ChatService:
    """The production agent (same retriever, tools, prompt, guards), with:
    the FAQ cache off (every answer is freshly generated) and a rate limiter."""
    raw, _ = embeddings_for(settings)
    retriever, _, _ = build_retriever(settings, raw)
    tools = build_tools(retriever, confidence_bands=CONFIDENCE_BANDS.get(settings.embedding_provider))
    llm = LLMClient(gemini_model_factory(settings, tools, rate_limiter=rate_limiter))
    return ChatService(build_agent_graph(llm, tools), SessionStore(), model_name=settings.chat_model,
                       retrieval_name="faiss+mmr (fallback: keyword)", faq_cache=None)


def build_judge_model(settings: Settings, rate_limiter, model_name: str | None = None):
    """The Gemini model used as the faithfulness judge (temperature 0)."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=model_name or settings.chat_model, google_api_key=settings.gemini_api_key,
                                  temperature=0, max_retries=1, rate_limiter=rate_limiter)


def _ask(service: ChatService, question: str) -> tuple[Session, dict]:
    """One fresh conversation with a single question. On a 429 (free-tier
    per-minute limit) wait one minute and try ONCE more."""
    for attempt in range(2):
        session = Session()
        try:
            return session, service.run_turn(session, question)
        except GeminiUnavailable as err:
            if err.status_code != 429 or attempt == 1:
                raise
            log.warning("Rate limited; waiting 65 s before one retry.")
            time.sleep(65)
    raise AssertionError("unreachable")


def evaluate_answers(service: ChatService, questions: list[dict], judge=None) -> dict:
    """Ask every question, then check each answer against what was retrieved."""
    rows = []
    for number, q in enumerate(questions, start=1):
        log.info("[%d/%d] %s", number, len(questions), q["question"])
        try:
            session, response = _ask(service, q["question"])
        except Exception as err:   # report the failure, keep evaluating the rest
            rows.append({"id": q["id"], "question": q["question"], "error": f"{type(err).__name__}: {err}"})
            continue
        answer = response["reply"]
        context = faithfulness.retrieved_context(session.history)
        context_text = "\n\n".join(context["sections"])
        row = {
            "id": q["id"], "kind": q["kind"], "question": q["question"], "answerable": bool(q["relevant"]),
            "answer": answer,
            "searched": context["searched"],
            "confidence": context["confidence_levels"][-1] if context["confidence_levels"] else None,
            "outcome": faithfulness.answer_outcome(answer),
            "numeric": faithfulness.numeric_grounding(answer, context_text),
            "key_fact_recall": faithfulness.key_fact_recall(answer, q["key_facts"]),
        }
        if judge is not None:
            try:
                verdict = judge.invoke({"context": (context_text or "(nothing was retrieved)")
                                        + f"\n\nApproved fallback sentence: {fallback_message()}",
                                        "answer": answer})
                row["judge"] = faithfulness.judge_score(verdict)
            except Exception as err:
                row["judge_error"] = f"{type(err).__name__}: {err}"
        rows.append(row)
    return {"rows": rows, "summary": summarize_answers(rows)}


def rescore_rows(rows: list[dict]) -> list[dict]:
    """Recompute the rule-based outcome of saved answers (after a scoring change),
    without asking Gemini again. Judge verdicts are kept as they were."""
    for r in rows:
        if "error" not in r:
            r["outcome"] = faithfulness.answer_outcome(r["answer"])
            r.pop("fallback", None)
    return rows


def summarize_answers(rows: list[dict]) -> dict:
    """Aggregate the per-question answer checks.

    Only 'answered' replies (that state facts) are checked for faithfulness;
    a fallback or a scope decline states no dealership facts.
    """
    done = [r for r in rows if "error" not in r]
    answerable = [r for r in done if r["answerable"]]
    unanswerable = [r for r in done if not r["answerable"]]
    answered = [r for r in done if r["outcome"] == "answered"]
    judged = [r for r in answered if "judge" in r]
    summary = {
        "questions": len(rows),
        "errors": len(rows) - len(done),
        "search_tool_used": metrics.mean(float(r["searched"]) for r in done),
        "numeric_grounding": metrics.mean(r["numeric"]["score"] for r in answered),
        "answers_with_unsupported_numbers": [r["id"] for r in answered if r["numeric"]["unsupported_numbers"]],
        "key_fact_recall": metrics.mean(r["key_fact_recall"] for r in answerable),
        "correct_abstention_rate": metrics.mean(float(r["outcome"] != "answered") for r in unanswerable),
        "unanswerable_fallback": sum(r["outcome"] == "fallback" for r in unanswerable),
        "unanswerable_declined": sum(r["outcome"] == "declined" for r in unanswerable),
        "false_abstention_rate": metrics.mean(float(r["outcome"] != "answered") for r in answerable),
        "faithfulness": metrics.mean(r["judge"]["score"] for r in judged),
        "fully_faithful_rate": metrics.mean(float(r["judge"]["score"] == 1.0) for r in judged),
        "judged_answers": len(judged),
        "unfaithful_answers": [r["id"] for r in judged if r["judge"]["score"] < 1.0],
    }
    # End-to-end view of the confidence feature: outcome per level.
    by_level = {}
    for level in (*LEVELS, None):
        group = [r for r in done if r["confidence"] == level]
        if not group:
            continue
        by_level[level or "keyword/no-search"] = {
            "questions": len(group),
            "unanswerable": sum(not r["answerable"] for r in group),
            "abstained": sum(r["outcome"] != "answered" for r in group),
            "key_fact_recall": metrics.mean(r["key_fact_recall"] for r in group if r["answerable"]),
            "faithfulness": metrics.mean(r["judge"]["score"] for r in group
                                         if "judge" in r and r["outcome"] == "answered"),
        }
    summary["by_confidence_level"] = by_level
    return summary
