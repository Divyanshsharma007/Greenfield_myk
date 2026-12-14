"""
Retrieval evaluation: run every labelled question through a retriever and score it.

Two retriever configurations are measured, because they answer different questions:

  * "ranking"     plain similarity ranking of ALL chunks (no relevance floor,
                  no diversity): how well do the embeddings RANK the right
                  section? Gives hit/recall/precision at k = 1, 3, 5 and the
                  top score of every question (used for the confidence analysis).
  * "production"  the retriever exactly as the chatbot uses it (relevance floor
                  0.60 + MMR, top 3): what does the LLM actually SEE? Gives
                  context precision, false abstentions and correct abstentions.

The keyword retriever (the offline fallback) can be measured the same way, as
a baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from langchain_core.runnables import Runnable

from greenfield.evaluation import metrics
from greenfield.rag.loader import get_kb_sections, section_title

DEFAULT_EVAL_SET = Path(__file__).resolve().parents[2] / "evaluation_data" / "rag_eval_set.json"


def load_eval_set(path: Path = DEFAULT_EVAL_SET) -> list[dict]:
    """Read the labelled questions and check every label names a real KB section."""
    questions = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    known = {section_title(s) for s in get_kb_sections()}
    for q in questions:
        unknown = set(q["relevant"]) - known
        if unknown:
            raise ValueError(f"{q['id']}: unknown section(s) {sorted(unknown)}")
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("question ids must be unique")
    return questions


def run_retriever(retriever: Runnable, questions: Iterable[dict]) -> list[dict]:
    """Invoke the retriever for each question; record sections and scores in rank order."""
    results = []
    for q in questions:
        documents = retriever.invoke(q["question"])
        results.append({
            "id": q["id"],
            "kind": q["kind"],
            "question": q["question"],
            "relevant": q["relevant"],
            "retrieved": [section_title(d) for d in documents],
            "scores": [d.metadata.get("relevance") for d in documents],
        })
    return results


def summarize_ranking(results: list[dict], ks: Iterable[int] = (1, 3, 5)) -> dict:
    """hit@k, recall@k, precision@k (+ its maximum) and MRR over the answerable questions."""
    answerable = [r for r in results if r["relevant"]]
    summary: dict = {"questions": len(answerable)}
    for k in ks:
        summary[f"hit@{k}"] = metrics.mean(metrics.hit_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable)
        summary[f"recall@{k}"] = metrics.mean(metrics.recall_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable)
        summary[f"precision@{k}"] = metrics.mean(metrics.precision_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable)
        summary[f"max_precision@{k}"] = metrics.mean(metrics.max_precision_at_k(set(r["relevant"]), k) for r in answerable)
    summary["mrr"] = metrics.mean(metrics.reciprocal_rank(r["retrieved"], set(r["relevant"])) for r in answerable)
    return summary


def summarize_by_kind(results: list[dict], k: int = 3) -> dict[str, dict]:
    """hit@1, hit@k and recall@k per question kind (direct, paraphrase, noisy, multi-section)."""
    kinds: dict[str, list[dict]] = {}
    for r in results:
        if r["relevant"]:
            kinds.setdefault(r["kind"], []).append(r)
    return {
        kind: {
            "questions": len(rows),
            "hit@1": metrics.mean(metrics.hit_at_k(r["retrieved"], set(r["relevant"]), 1) for r in rows),
            f"hit@{k}": metrics.mean(metrics.hit_at_k(r["retrieved"], set(r["relevant"]), k) for r in rows),
            f"recall@{k}": metrics.mean(metrics.recall_at_k(r["retrieved"], set(r["relevant"]), k) for r in rows),
        }
        for kind, rows in sorted(kinds.items())
    }


def summarize_production(results: list[dict], k: int = 3) -> dict:
    """What the chatbot's retriever gives the LLM.

    answerable:   hit@k, recall@k, context precision (noise in the prompt) and
                  false abstentions (nothing returned although the KB has the answer)
    unanswerable: correct abstentions (nothing returned, so the bot must use the fallback)
    """
    answerable = [r for r in results if r["relevant"]]
    unanswerable = [r for r in results if not r["relevant"]]
    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        f"hit@{k}": metrics.mean(metrics.hit_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable),
        f"recall@{k}": metrics.mean(metrics.recall_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable),
        f"precision@{k}": metrics.mean(metrics.precision_at_k(r["retrieved"], set(r["relevant"]), k) for r in answerable),
        "context_precision": metrics.mean(metrics.context_precision(r["retrieved"], set(r["relevant"])) for r in answerable),
        "avg_sections_returned": metrics.mean(len(metrics.unique_in_order(r["retrieved"])) for r in answerable),
        "false_abstention_rate": metrics.mean(float(not r["retrieved"]) for r in answerable) if answerable else None,
        "correct_abstention_rate": metrics.mean(float(not r["retrieved"]) for r in unanswerable) if unanswerable else None,
        "false_abstentions": [r["id"] for r in answerable if not r["retrieved"]],
        "unanswerable_leaks": [r["id"] for r in unanswerable if r["retrieved"]],
    }


def top_scores(results: list[dict]) -> tuple[list[float], list[float]]:
    """Best retrieval score per question: (answerable scores, unanswerable scores)."""
    positive = [r["scores"][0] for r in results if r["relevant"] and r["scores"]]
    negative = [r["scores"][0] for r in results if not r["relevant"] and r["scores"]]
    return positive, negative


def misses(results: list[dict], k: int = 3) -> list[dict]:
    """Answerable questions whose relevant section is NOT in the top k (for the report)."""
    return [r for r in results if r["relevant"] and not metrics.hit_at_k(r["retrieved"], set(r["relevant"]), k)]
