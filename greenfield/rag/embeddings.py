"""
Embeddings: turning text into vectors whose closeness reflects closeness in meaning.

Abstraction (Dependency Inversion): everything in greenfield/rag depends on
LangChain's `Embeddings` interface (embed_documents / embed_query), never on
a concrete provider. Two implementations are available:

  * GoogleGenerativeAIEmbeddings  (Gemini, semantic; the default)
  * HashingEmbeddings             (offline word hashing; no API key, used in
                                   tests and as a no-network demo mode)

Because both honour the same interface, either can be plugged into the
vector retriever and the FAQ cache unchanged (Liskov Substitution).
"""

from __future__ import annotations

import hashlib

import numpy as np
from langchain_core.embeddings import Embeddings

from greenfield.config import Settings
from greenfield.rag.text import content_tokens

# Size of the offline hashing vectors. Large enough that two different words
# rarely share a bucket (with 512, "loaner" and "cancellation" collided).
HASHING_DIMENSIONS = 2048


def to_unit_vectors(vectors) -> np.ndarray:
    """Convert to a float32 matrix whose rows have length 1.

    For unit vectors, the dot product equals the cosine similarity, so FAISS's
    fast inner-product search (IndexFlatIP) gives us cosine similarity.
    """
    matrix = np.asarray(vectors, dtype="float32")
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)          # a single vector -> a 1-row matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0                     # avoid dividing by zero for an empty text
    return matrix / norms


class HashingEmbeddings(Embeddings):
    """Offline, deterministic embeddings based on the "hashing trick".

    Every word is hashed into one of `dimensions` buckets (+1 or -1), so texts
    that share words get similar vectors. It captures word overlap, not
    meaning ("cost" and "price" are unrelated to it), which is why the Gemini
    model is the default. Useful when there is no API key or no network.
    """

    def __init__(self, dimensions: int = HASHING_DIMENSIONS):
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = np.zeros(self.dimensions, dtype="float32")
        # Only content words: "do", "you", "is" would otherwise make every
        # question look similar to every other question.
        for token in content_tokens(text):
            # A stable hash (unlike Python's hash(), which changes every run).
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            bucket = value % self.dimensions
            sign = 1.0 if (value >> 32) & 1 else -1.0   # random sign reduces collisions' effect
            vector[bucket] += sign
        return to_unit_vectors(vector)[0].tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Vectors for the knowledge-base chunks."""
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Vector for a customer question (same method as documents here)."""
        return self._embed(text)


class EmbeddingsUnavailable(RuntimeError):
    """The configured embedding provider can't be used (e.g. no API key)."""


def build_embeddings(settings: Settings, task_type: str | None = None) -> Embeddings:
    """Factory: create the embedding model named in the settings.

    task_type: None for retrieval (the default), or "SEMANTIC_SIMILARITY" for
    comparing two questions (the FAQ cache).
    """
    provider = settings.embedding_provider
    if provider == "hashing":
        return HashingEmbeddings()   # has no task types: same vectors for every purpose
    if provider == "gemini":
        if not settings.gemini_api_key:
            raise EmbeddingsUnavailable("GEMINI_API_KEY is not set")
        # Imported here so the offline mode doesn't need the Google package at all.
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        # Gemini optimises vectors for a "task type":
        #   task_type=None (retrieval): embed_documents -> RETRIEVAL_DOCUMENT and
        #       embed_query -> RETRIEVAL_QUERY, tuned for question -> passage matching.
        #   SEMANTIC_SIMILARITY: tuned for "do these two texts mean the same?",
        #       used by the FAQ cache to compare question with question.
        return GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.gemini_api_key,
            output_dimensionality=settings.embedding_dimensions,   # 768 instead of 3072: smaller, still accurate
            task_type=task_type,
        )
    raise EmbeddingsUnavailable(f"Unknown EMBEDDING_PROVIDER '{provider}' (use 'gemini' or 'hashing').")


def embedding_model_id(settings: Settings) -> str:
    """A name for the embedding setup, stored next to the FAISS index.

    If the model or the vector size changes, old vectors are meaningless for
    new queries, so the index is rebuilt when this id changes.
    """
    if settings.embedding_provider == "hashing":
        return f"hashing-{HASHING_DIMENSIONS}"
    return f"{settings.embedding_model}@{settings.embedding_dimensions}"
