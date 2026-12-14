"""
Building, saving and re-loading the FAISS index of the knowledge base.

Single responsibility: making sure there is an index that matches the CURRENT
knowledge base and embedding model, while calling the embedding API as rarely
as possible:

    first use      -> load data/vector_index/ if its manifest matches, else
                      chunk the KB, embed all chunks in one batch, save
    later calls    -> reuse the index in memory
    KB file edited -> its hash changes -> rebuild automatically (no restart)
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Callable

from langchain_core.embeddings import Embeddings

from greenfield.rag.loader import get_kb_sections, kb_fingerprint
from greenfield.rag.chunking import CHUNKER_VERSION, chunk_sections
from greenfield.rag.vector_store import FAISS, build_faiss, load_faiss, save_faiss

log = logging.getLogger("greenfield.rag")


class KnowledgeIndex:
    """Lazily provides an up-to-date LangChain FAISS store of the knowledge base."""

    def __init__(self, embeddings: Embeddings, model_id: str, folder: Callable[[], Path]):
        self.embeddings = embeddings
        self.model_id = model_id   # e.g. "models/gemini-embedding-001@768"
        # A function (not a fixed path) so tests can redirect the data folder.
        self._folder = folder
        self._store: FAISS | None = None
        self._built_for: dict | None = None      # manifest of the index in memory
        self._lock = threading.Lock()            # two first requests must not both build it

    def manifest(self) -> dict:
        """Everything the index depends on. If any value changes, the index is stale."""
        return {"kb_sha256": kb_fingerprint(), "embedding_model": self.model_id,
                "chunker": CHUNKER_VERSION}

    def get(self) -> FAISS:
        """The current index (loading or building it if needed)."""
        expected = self.manifest()
        with self._lock:
            if self._store is None or self._built_for != expected:
                self._store = self._load_or_build(expected)
                self._built_for = expected
            return self._store

    def _load_or_build(self, expected: dict) -> FAISS:
        folder = self._folder()
        # 1. Try the saved index (no API calls at all).
        store = load_faiss(folder, self.embeddings, expected)
        if store is not None:
            log.info("Loaded FAISS index (%d chunks) from %s", store.index.ntotal, folder)
            return store
        # 2. Build: chunk the KB and embed every chunk in one batch request.
        chunks = chunk_sections(get_kb_sections())
        store = build_faiss(chunks, self.embeddings)
        try:
            save_faiss(store, folder, expected)
        except OSError as err:
            # Saving is an optimisation; the in-memory index still works.
            log.warning("Could not save the FAISS index: %s", err)
        log.info("Built FAISS index: %d chunks, %d dimensions (%s)",
                 store.index.ntotal, store.index.d, self.model_id)
        return store
