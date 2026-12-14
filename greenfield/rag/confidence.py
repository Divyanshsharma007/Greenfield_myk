"""
Retrieval confidence: how sure are we that the retrieved passages answer the question?

The signal is the best cosine similarity among the retrieved chunks. It is turned
into a level the LLM (and a developer reading logs) can act on:

    high     top score >= bands.high     the right section was ranked first for
                                         every evaluated question in this band
    medium   top score >= bands.medium   usually right; answerable questions only
    low      anything lower              where all the unanswerable questions that
                                         slip past the relevance floor ended up
    none     nothing retrieved           the KB does not cover the question

The bands are CALIBRATED on the labelled set in evaluation_data/rag_eval_set.json
(run `python -m greenfield.evaluation`), separately per embedding model,
because raw similarity values differ between models. Keyword-fallback results
have no cosine score, so they get no level.
"""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

LEVELS = ("high", "medium", "low", "none")


@dataclass(frozen=True)
class ConfidenceBands:
    """Score cut-offs between the levels (high >= medium)."""
    high: float
    medium: float

    def __post_init__(self):
        if self.high < self.medium:
            raise ValueError("high must be >= medium")


def top_score(documents: list[Document]) -> float | None:
    """Best cosine similarity among vector-retrieved documents (None if there are none)."""
    scores = [d.metadata["relevance"] for d in documents
              if d.metadata.get("retriever") == "vector" and d.metadata.get("relevance") is not None]
    return max(scores) if scores else None


def level_for_score(score: float | None, bands: ConfidenceBands) -> str:
    """'high' / 'medium' / 'low' for a score; 'none' when nothing was retrieved."""
    if score is None:
        return "none"
    if score >= bands.high:
        return "high"
    if score >= bands.medium:
        return "medium"
    return "low"


def retrieval_confidence(documents: list[Document], bands: ConfidenceBands) -> dict | None:
    """{"level": ..., "score": ...} for the retrieved documents.

    None when the documents came from the keyword fallback (no cosine scores,
    so no calibrated level can be given).
    """
    if not documents:
        return {"level": "none", "score": None}
    score = top_score(documents)
    if score is None:
        return None
    return {"level": level_for_score(score, bands), "score": round(score, 3)}
