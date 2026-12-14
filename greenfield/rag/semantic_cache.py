"""
Semantic cache: reuse an earlier answer when a NEW question means the same thing.

A normal cache only helps when the text is identical. A semantic cache compares
question *embeddings*: "When do you open on Saturdays?" can reuse the answer to
"What time do you open on Saturday?". A hit answers instantly and costs no LLM
call, which matters on a free-tier quota.

Storage: a LangChain FAISS vector store (cosine similarity). Each cached
question is one Document:
    page_content            the question
    metadata["answer"]      the answer given to it
    metadata["key_terms"]   weekdays / services / numbers it mentions (sorted list)
    metadata["entry_id"]    our id, used for expiry and eviction (FAISS delete)

The embeddings come from Gemini with task type SEMANTIC_SIMILARITY (made for
"do these two texts mean the same?"). Measured on this domain (768 dims):
    true paraphrases                         0.930 - 0.995  (6 of 7 >= 0.961)
    "oil change: price?" vs "duration?"      0.925   <- different answers!
    "Saturday hours?" vs "open on Sunday?"   0.924
    "Do you accept UPI?" vs "...cash?"       0.852

Two safety checks decide a hit, because similar-sounding questions can need
DIFFERENT answers:

  1. similarity >= threshold (0.95 by default): above the hardest "different
     question" pair measured (0.925), while still catching most paraphrases.
     A missed paraphrase only costs one normal LLM answer; a wrong hit would
     give a wrong answer, so the threshold errs on the side of missing.
  2. the "key terms" of both questions must be identical (weekdays, services,
     numbers). This is a metadata FILTER on the FAISS search, so a Sunday
     question is only ever compared with other Sunday questions.

This class only stores and compares. WHEN the cache may be read or written
(FAQ questions only, never personal or booking messages) is decided by the
caller: see greenfield/agent/faq_policy.py.
"""

from __future__ import annotations

import itertools
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable

from langchain_core.embeddings import Embeddings

from greenfield.rag.embeddings import to_unit_vectors
from greenfield.rag.vector_store import FAISS, faiss_from_vectors


@dataclass(frozen=True)
class CacheHit:
    """A successful lookup: which cached question matched, and how closely."""
    question: str
    answer: str
    similarity: float


class SemanticCache:
    """Thread-safe, size- and age-limited semantic question -> answer cache."""

    def __init__(
        self,
        embeddings: Embeddings,
        key_terms: Callable[[str], frozenset[str]],
        threshold: float = 0.95,
        max_entries: int = 200,
        ttl_seconds: float = 24 * 60 * 60,
        version: Callable[[], str] = lambda: "",
        clock: Callable[[], float] = time.time,
    ):
        self.embeddings = embeddings
        self.key_terms = key_terms          # injected: what must match exactly
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_seconds = ttl_seconds
        # `version` returns e.g. the KB hash. When it changes, every cached
        # answer may be outdated, so the whole cache is emptied.
        self._version = version
        self._clock = clock                 # injectable so tests can fake time passing
        self._store: FAISS | None = None    # created with the first entry (needs a vector size)
        # entry_id -> created_at, ordered from least to most recently used (for LRU eviction).
        self._entries: OrderedDict[str, float] = OrderedDict()
        self._ids = itertools.count()
        self._current_version: str | None = None
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._entries)

    # --- public API ------------------------------------------------------------

    def embed(self, question: str) -> list[float]:
        """Embed a question once; the vector is reused for lookup AND store."""
        return to_unit_vectors(self.embeddings.embed_query(question))[0].tolist()

    def lookup(self, question: str, vector: list[float]) -> CacheHit | None:
        """The best cached answer for this question, or None."""
        with self._lock:
            self._drop_stale()
            match = self._most_similar(vector, self.key_terms(question))
            if match is None or match[1] < self.threshold:
                return None
            doc, similarity = match
            self._entries.move_to_end(doc.metadata["entry_id"])   # recently used -> evicted last
            return CacheHit(doc.page_content, doc.metadata["answer"], similarity)

    def store(self, question: str, vector: list[float], answer: str) -> None:
        """Remember an answer (replacing a near-identical older question, if any)."""
        terms = self.key_terms(question)
        with self._lock:
            self._drop_stale()
            match = self._most_similar(vector, terms)
            if match is not None and match[1] >= self.threshold:
                self._delete([match[0].metadata["entry_id"]])     # keep only the newest wording
            entry_id = f"faq-{next(self._ids)}"
            metadata = {"answer": answer, "key_terms": sorted(terms), "entry_id": entry_id}
            if self._store is None:
                self._store = faiss_from_vectors([(question, vector)], self.embeddings, [metadata], [entry_id])
            else:
                self._store.add_embeddings([(question, vector)], metadatas=[metadata], ids=[entry_id])
            self._entries[entry_id] = self._clock()
            if len(self._entries) > self.max_entries:
                self._delete([next(iter(self._entries))])        # evict the least recently used

    def clear(self) -> None:
        """Forget everything."""
        with self._lock:
            self._store = None
            self._entries.clear()

    # --- internals (called with the lock held) -----------------------------------

    def _drop_stale(self) -> None:
        """Remove expired entries, or everything if the knowledge base changed."""
        version = self._version()
        if version != self._current_version:
            self._store = None
            self._entries.clear()
            self._current_version = version
        oldest_allowed = self._clock() - self.ttl_seconds
        expired = [i for i, created in self._entries.items() if created < oldest_allowed]
        if expired:
            self._delete(expired)

    def _delete(self, entry_ids: list[str]) -> None:
        """Remove entries from the FAISS store and from our bookkeeping."""
        self._store.delete(entry_ids)
        for entry_id in entry_ids:
            del self._entries[entry_id]

    def _most_similar(self, vector: list[float], terms: frozenset[str]):
        """(Document, similarity) of the closest entry with the SAME key terms, or None."""
        if self._store is None or not self._entries:
            return None
        wanted = sorted(terms)
        results = self._store.similarity_search_with_score_by_vector(
            vector, k=1,
            filter=lambda metadata: metadata["key_terms"] == wanted,   # key terms must match exactly
            fetch_k=len(self._entries),                                # consider every entry
        )
        if not results:
            return None
        doc, score = results[0]
        return doc, float(score)
