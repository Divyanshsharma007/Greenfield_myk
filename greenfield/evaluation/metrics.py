"""
Retrieval and confidence metrics: small pure functions, easy to test by hand.

Notation for one question:
    retrieved = section titles in rank order (best first), e.g. ["Hours", "Contact"]
    relevant  = the labelled sections that contain the answer, e.g. {"Hours"}

    hit@k        1 if ANY relevant section is in the top k, else 0   ("retrieval@k")
    recall@k     share of the relevant sections found in the top k
    precision@k  share of the top-k results that are relevant, divided by k
                 (standard IR definition: returning fewer than k results counts the
                 empty places as misses)
    context precision  share of what was actually RETURNED that is relevant
                 (what the LLM sees: 1.0 = no noise in the prompt)
    reciprocal rank    1 / position of the first relevant section (0 if none)

The same section can appear twice when a long section is split into several
chunks; duplicates are removed first, so every section counts once.
"""

from __future__ import annotations

from typing import Iterable, Sequence


def unique_in_order(items: Iterable[str]) -> list[str]:
    """['A', 'B', 'A'] -> ['A', 'B'] (a section split into two chunks counts once)."""
    seen: set[str] = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def hit_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """1.0 if any relevant section is among the first k results."""
    return 1.0 if set(unique_in_order(retrieved)[:k]) & relevant else 0.0


def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant sections found in the first k results."""
    if not relevant:
        raise ValueError("recall is undefined for a question without relevant sections")
    return len(set(unique_in_order(retrieved)[:k]) & relevant) / len(relevant)


def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    """Relevant results in the first k, divided by k."""
    return len(set(unique_in_order(retrieved)[:k]) & relevant) / k


def max_precision_at_k(relevant: set[str], k: int) -> float:
    """The best precision@k possible: with 1 relevant section, P@3 can be at most 1/3."""
    return min(len(relevant), k) / k


def context_precision(retrieved: Sequence[str], relevant: set[str]) -> float | None:
    """Share of the returned sections that are relevant (None when nothing was returned)."""
    returned = unique_in_order(retrieved)
    if not returned:
        return None
    return len(set(returned) & relevant) / len(returned)


def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant section; 0 if none was retrieved."""
    for rank, section in enumerate(unique_in_order(retrieved), start=1):
        if section in relevant:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float | None]) -> float | None:
    """Average, ignoring None; None when there is nothing to average."""
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


# ---------------------------------------------------------------------------
# Confidence: does the retrieval score tell answerable from unanswerable?
# ---------------------------------------------------------------------------

def auroc(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> float | None:
    """Area under the ROC curve: the probability that a random positive scores
    higher than a random negative (ties count half). 1.0 = perfect separation,
    0.5 = no better than chance.
    """
    if not positive_scores or not negative_scores:
        return None
    wins = 0.0
    for p in positive_scores:
        for n in negative_scores:
            wins += 1.0 if p > n else 0.5 if p == n else 0.0
    return wins / (len(positive_scores) * len(negative_scores))


def threshold_table(positive_scores: Sequence[float], negative_scores: Sequence[float],
                    thresholds: Iterable[float]) -> list[dict]:
    """For each threshold t ("answer only if score >= t"):
        answered    share of answerable questions that pass (true positive rate)
        abstained   share of unanswerable questions that are blocked (true negative rate)
        balanced    the average of the two
    """
    rows = []
    for t in thresholds:
        answered = sum(s >= t for s in positive_scores) / len(positive_scores) if positive_scores else None
        abstained = sum(s < t for s in negative_scores) / len(negative_scores) if negative_scores else None
        balanced = mean([answered, abstained])
        rows.append({"threshold": round(t, 4), "answered": answered, "abstained": abstained, "balanced": balanced})
    return rows


def best_threshold(positive_scores: Sequence[float], negative_scores: Sequence[float]) -> dict | None:
    """The threshold (among the observed scores) with the best balanced accuracy.

    Ties go to the HIGHER threshold: a missed answer only costs a fallback
    sentence, a wrong answer costs trust.
    """
    candidates = sorted(set(positive_scores) | set(negative_scores))
    if not positive_scores or not negative_scores or not candidates:
        return None
    rows = threshold_table(positive_scores, negative_scores, candidates)
    return max(rows, key=lambda r: (r["balanced"], r["threshold"]))
