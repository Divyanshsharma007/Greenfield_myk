"""
Composition root: the ONE place where concrete classes are chosen and connected.

Every other module receives its collaborators through its constructor or
function arguments (Dependency Inversion). This file decides, from the
Settings, which implementations are used:

    Settings
      -> embeddings      Gemini embedding model (or offline hashing)
      -> retriever       FAISS + MMR (LangChain retriever), .with_fallbacks to keyword search
      -> FAQ cache       semantic cache (embeddings tuned for question similarity)
      -> tools           the 4 LangChain tools, with the retriever injected
      -> LLM client      Gemini chat model with the tools bound (.bind_tools)
      -> graph           LangGraph agent (prompt | model, prebuilt ToolNode)
      -> guardrails      input moderation (rules + Gemini classifier), PII and grounding checks
      -> calendar sync   optional: confirmed bookings -> calendar MCP server
      -> ChatService     everything above, ready for the API

Changing a technology (another vector DB, another LLM) means changing this
file, not the code that uses it.
"""

from __future__ import annotations

import logging

from langchain_core.runnables import Runnable

from greenfield.agent.chat_service import ChatService
from greenfield.agent.faq_policy import FaqCachePolicy, key_terms
from greenfield.agent.graph import build_agent_graph
from greenfield.agent.llm import LLMClient, gemini_model_factory
from greenfield.agent.session import SessionStore
from greenfield.agent.tools import build_tools
from greenfield.integrations import CalendarSync
from greenfield.guardrails import GroundingGuard, InputGuard, LLMModerator, PiiGuard, gemini_moderation_model
from greenfield import booking
from greenfield.booking import storage
from greenfield.config import Settings, load_settings
from greenfield.rag.loader import kb_fingerprint
from greenfield.rag import (
    KeywordRetriever,
    KnowledgeIndex,
    SemanticCache,
    VectorRetriever,
    build_embeddings,
    embedding_model_id,
)
from greenfield.rag.confidence import ConfidenceBands
from greenfield.rag.embeddings import EmbeddingsUnavailable

log = logging.getLogger("greenfield")

# Minimum cosine similarity for a chunk to count as relevant, per provider.
# Calibrated on this knowledge base with gemini-embedding-001 (768 dims):
# answerable questions scored 0.61-0.76 for their best chunk; clearly off-topic
# ones (weather, cricket, poems) scored 0.55-0.59. Near-domain questions the KB
# does not answer ("Do you paint cars?", ~0.61-0.63) still pass this floor, so
# the tool's "answer ONLY from these sections, otherwise use the fallback
# sentence" instruction remains the second line of defence.
# Offline hashing vectors only measure shared content words: unrelated questions
# score 0.0, related ones 0.1 and up.
DEFAULT_MIN_RELEVANCE = {"gemini": 0.60, "hashing": 0.10}

# Retrieval confidence bands (rag/confidence.py), calibrated with
# `python -m greenfield.evaluation` on evaluation_data/rag_eval_set.json
# (gemini-embedding-001, 768 dims, 54 questions): every question scoring >= 0.70
# had the right section ranked first; 0.66-0.70 held only answerable questions;
# all 10 unanswerable questions above the 0.60 floor scored below 0.66.
# Only for Gemini: hashing scores are on a different scale.
CONFIDENCE_BANDS = {"gemini": ConfidenceBands(high=0.70, medium=0.66)}


def build_retriever(settings: Settings, embeddings) -> tuple[Runnable, KnowledgeIndex | None, str]:
    """FAISS + MMR when embeddings are available; keyword search otherwise.

    Returns (retriever, index to warm up or None, label for /api/health).
    """
    keyword = KeywordRetriever(max_sections=settings.retrieval_top_k)
    if embeddings is None:
        return keyword, None, "keyword"
    index = KnowledgeIndex(embeddings, embedding_model_id(settings), folder=storage.vector_index_dir)
    min_score = settings.min_relevance
    if min_score is None:
        min_score = DEFAULT_MIN_RELEVANCE.get(settings.embedding_provider, 0.5)
    vector = VectorRetriever(
        embeddings=embeddings, index=index,
        top_k=settings.retrieval_top_k,
        fetch_k=settings.retrieval_fetch_k,
        lambda_mult=settings.mmr_lambda,
        min_score=min_score,
    )
    # LangChain's .with_fallbacks: if the vector retriever raises (embedding quota,
    # network), the same question is answered by keyword search instead.
    return vector.with_fallbacks([keyword]), index, "faiss+mmr (fallback: keyword)"


def build_faq_cache(settings: Settings) -> SemanticCache | None:
    """The semantic FAQ cache, or None when disabled or without embeddings."""
    if not settings.faq_cache_enabled:
        return None
    try:
        # Its own embeddings, tuned for question-vs-question similarity
        # (retrieval uses question-vs-passage vectors, which spread paraphrases apart).
        embeddings = build_embeddings(settings, task_type="SEMANTIC_SIMILARITY")
    except EmbeddingsUnavailable:
        return None
    return SemanticCache(
        embeddings,
        key_terms=key_terms,                       # same weekdays/services/numbers required
        threshold=settings.faq_cache_threshold,
        max_entries=settings.faq_cache_max_entries,
        ttl_seconds=settings.faq_cache_ttl_seconds,
        version=kb_fingerprint,                    # KB edited -> cache emptied
    )


def build_input_guard(settings: Settings) -> InputGuard | None:
    """Rules always (unless off); the Gemini classifier only with mode "llm" and a key."""
    if settings.moderation_mode == "off":
        return None
    use_llm = settings.moderation_mode == "llm" and settings.gemini_configured
    return InputGuard(LLMModerator(gemini_moderation_model(settings)) if use_llm else None)


def build_output_guards(settings: Settings) -> list:
    """PII removal first (it may shorten the reply), then the grounding check."""
    if not settings.output_guardrails:
        return []
    return [PiiGuard(load_bookings=booking.load_bookings),
            GroundingGuard(schedule_range=booking.schedule_date_range)]


def build_calendar_sync(settings: Settings) -> CalendarSync | None:
    """The MCP calendar client, or None when CALENDAR_MCP_COMMAND is not set."""
    if not settings.calendar_mcp_command:
        return None
    return CalendarSync.from_command_line(settings.calendar_mcp_command, calendar_id=settings.calendar_id,
                                          time_zone=settings.calendar_timezone,
                                          tool=settings.calendar_mcp_tool)


def build_chat_service(settings: Settings | None = None) -> ChatService:
    """Wire the whole application together from the settings."""
    settings = settings or load_settings()

    # Embeddings for retrieval (question -> knowledge-base passage).
    try:
        embeddings = build_embeddings(settings)
    except EmbeddingsUnavailable as err:
        log.warning("Vector search disabled (%s); using keyword retrieval and no FAQ cache.", err)
        embeddings = None

    retriever, index, retrieval_name = build_retriever(settings, embeddings)
    # Confidence levels only make sense for the embedding model they were calibrated on.
    bands = CONFIDENCE_BANDS.get(settings.embedding_provider) if embeddings is not None else None
    tools = build_tools(retriever, confidence_bands=bands)
    llm = LLMClient(gemini_model_factory(settings, tools))
    graph = build_agent_graph(llm, tools)

    calendar = build_calendar_sync(settings)
    return ChatService(
        graph=graph,
        sessions=SessionStore(),
        model_name=settings.chat_model,
        retrieval_name=retrieval_name,
        faq_cache=build_faq_cache(settings),
        faq_policy=FaqCachePolicy(),
        # At start-up, load (or build once) the FAISS index so the first
        # customer question doesn't wait for it.
        warm_up=index.get if index is not None else None,
        input_guard=build_input_guard(settings),
        output_guards=build_output_guards(settings),
        on_booking=calendar.notify if calendar is not None else None,
    )
