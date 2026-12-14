"""
Retrievers: given a customer's question, return the knowledge-base passages to answer from.

Both retrievers are LangChain `BaseRetriever`s, so they share LangChain's
standard interface: `retriever.invoke(question) -> list[Document]`. Because a
retriever is a LangChain Runnable, they can be combined with Runnable tools:

    VectorRetriever(...).with_fallbacks([KeywordRetriever()])

  * VectorRetriever    semantic search in LangChain's FAISS store + MMR (main path)
  * KeywordRetriever   heading/synonym keyword overlap (offline fallback)
  * .with_fallbacks()  LangChain's fallback mechanism: if the vector retriever
                       RAISES (e.g. the embedding API is over quota), the keyword
                       retriever answers instead. An empty result is not an error,
                       so "the KB doesn't cover this" is never overruled.

Every returned Document has metadata["section"] (the KB heading),
metadata["relevance"] (cosine similarity, or the keyword score) and
metadata["retriever"] ("vector" or "keyword"), so later steps know which
scale the relevance is on (only cosine scores map to a confidence level).

A retriever only finds evidence. Deciding what the model is told to do with
it (answer or fall back to "I don't know") is the search tool's job.
"""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from greenfield.rag.loader import SECTION_KEY, get_kb_sections, section_title
from greenfield.rag.chunking import chunk_body
from greenfield.rag.embeddings import to_unit_vectors
from greenfield.rag.text import content_tokens, tokenize

log = logging.getLogger("greenfield.rag")


# ===========================================================================
# Vector retriever (LangChain FAISS + MMR)
# ===========================================================================

class VectorRetriever(BaseRetriever):
    """Semantic retrieval: embed the question, search FAISS, re-rank with MMR.

    Pipeline for one question:
        1. embed the question                               (embedding model)
        2. find the chunks among the `fetch_k` most similar
           whose cosine similarity is >= `min_score`         (FAISS similarity search)
        3. choose `top_k` of exactly those with MMR          (FAISS MMR search)

    Step 2 runs before MMR on purpose: MMR rewards "different from what was
    already picked", and an off-topic chunk is very different, so it must be
    removed BEFORE MMR can prefer it over a relevant one.

    MMR (Maximal Marginal Relevance) picks results one at a time, maximising
        lambda * similarity(chunk, question) - (1 - lambda) * similarity(chunk, closest chunk already picked)
    lambda = 1.0 is plain similarity search, 0.0 pure diversity; we use 0.7.
    LangChain's FAISS store implements it (langchain_community.vectorstores.utils.maximal_marginal_relevance).
    """

    # BaseRetriever is a Pydantic model: these are its fields.
    model_config = ConfigDict(arbitrary_types_allowed=True)
    embeddings: Embeddings
    index: Any                 # a KnowledgeIndex (anything with .get() -> FAISS store)
    top_k: int = 3             # chunks finally given to the LLM
    fetch_k: int = 8           # candidates considered by MMR (at most)
    lambda_mult: float = 0.7   # relevance vs diversity
    min_score: float = 0.6     # minimum cosine similarity to count as relevant

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        try:
            store = self.index.get()                                       # loads or builds FAISS
            # Normalised here because LangChain's MMR search uses the vector as given.
            query_vector = to_unit_vectors(self.embeddings.embed_query(query))[0].tolist()   # step 1
            relevant = store.similarity_search_with_score_by_vector(        # step 2
                query_vector, k=max(self.fetch_k, self.top_k), score_threshold=self.min_score)
            if not relevant:
                return []
            # step 3: FAISS returns its candidates in similarity order, so asking
            # for len(relevant) candidates gives MMR exactly the relevant ones.
            picks = store.max_marginal_relevance_search_with_score_by_vector(
                query_vector, k=self.top_k, fetch_k=len(relevant), lambda_mult=self.lambda_mult)
        except Exception as err:
            # Logged here; the exception is re-raised so .with_fallbacks() can react.
            log.warning("Vector retrieval failed (%s); falling back if configured.", type(err).__name__)
            raise
        return [
            Document(page_content=chunk_body(doc),
                     metadata={**doc.metadata, "relevance": round(float(score), 4), "retriever": "vector"})
            for doc, score in picks
        ]


# ===========================================================================
# Keyword retriever (no embeddings, no network)
# ===========================================================================

# Extra words that point to a section even if they do not literally appear in
# it (e.g. a customer asks "when do you open?" but the section says "Hours").
# Keys are section titles in lowercase. Unknown titles are simply ignored.
SECTION_SYNONYMS: dict[str, set[str]] = {
    "hours": {"open", "opening", "close", "closing", "closed", "timing", "timings", "time",
              "hour", "when", "weekend", "today", "tomorrow", "working", "holiday"},
    "services & pricing": {"price", "prices", "cost", "costs", "much", "charge", "charges",
                           "fee", "fees", "rate", "rates", "rupee", "rupees", "long", "duration",
                           "take", "takes", "offer", "offered", "service", "services",
                           "oil", "tyre", "tire", "brake", "brakes", "wash", "ac", "general"},
    "loaner cars": {"loaner", "loaners", "courtesy", "replacement", "rental", "substitute",
                    "borrow", "spare", "licence", "license"},
    "waiting area": {"wait", "waiting", "wifi", "wi-fi", "internet", "coffee", "tea",
                     "kids", "children", "lounge", "sit"},
    "cancellation policy": {"cancel", "cancellation", "cancelling", "canceling", "reschedule",
                            "noshow", "no-show", "penalty", "refund"},
    "pick-up & drop": {"pickup", "pick", "drop", "collect", "collection", "deliver",
                       "delivery", "home", "km", "distance"},
    "payment": {"pay", "payment", "payments", "upi", "card", "cards", "credit", "debit",
                "cash", "gpay", "paytm"},
    "contact": {"phone", "contact", "call", "number", "reach", "telephone", "email"},
}


def _strip_plural(words: set[str]) -> set[str]:
    """Apply the same singular rule to a set of synonyms, so both sides match."""
    return {tokenize(w)[0] for w in words if tokenize(w)}


def score_section(query_tokens: set[str], section: Document) -> int:
    """Keyword-overlap score: a heading/synonym match counts 3, a body match 1."""
    title = section_title(section)
    body_tokens = set(tokenize(section.page_content))
    # "Title tokens" = words of the heading + that section's synonyms.
    title_tokens = set(tokenize(title)) | _strip_plural(SECTION_SYNONYMS.get(title.lower(), set()))
    score = 0
    for token in query_tokens:
        if token in title_tokens:
            score += 3     # strong signal: the question is ABOUT this topic
        elif token in body_tokens:
            score += 1     # weak signal: the word just appears in the text
    return score


class KeywordRetriever(BaseRetriever):
    """Keyword search over whole KB sections. Needs no model and no network.

    (LangChain's BM25Retriever always returns its top k, even for questions
    that share no word with the KB, so it could not say "not covered"; this
    retriever returns nothing when nothing matches.)
    """

    max_sections: int = 3

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        # 1. Turn the question into meaningful keywords (stopwords removed).
        query_tokens = set(content_tokens(query))
        # 2. Score every section against those keywords.
        scored = [(score_section(query_tokens, s), s) for s in get_kb_sections()]
        # 3. Keep sections with any overlap, best first, at most `max_sections`.
        relevant = sorted([(sc, s) for sc, s in scored if sc > 0], key=lambda pair: pair[0], reverse=True)
        return [
            Document(page_content=s.page_content,
                     metadata={SECTION_KEY: section_title(s), "relevance": float(score), "retriever": "keyword"})
            for score, s in relevant[:self.max_sections]
        ]
