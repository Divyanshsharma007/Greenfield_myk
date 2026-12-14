"""
The vector database: LangChain's FAISS vector store, configured for cosine similarity.

FAISS (Facebook AI Similarity Search) stores vectors and finds the ones closest
to a query vector. LangChain's `FAISS` class wraps it together with a docstore,
so a search returns `Document`s (text + metadata) instead of row numbers, and
it also provides MMR search and save/load.

Configuration used everywhere in this app:
  * distance_strategy=MAX_INNER_PRODUCT + normalize_L2=True
        vectors are scaled to length 1, so the inner product IS the cosine
        similarity (1.0 = same meaning). Scores are "higher = better".
  * the underlying index is an exact (flat) inner-product index, which is right
    for tens of chunks; approximate indexes (IVF, HNSW) only pay off with
    hundreds of thousands of vectors.

Note: langchain-community (which contains this class) is marked as "being
sunset" by LangChain; it is pinned in requirements.txt. Swapping it for another
vector store only touches this module.
"""

from __future__ import annotations

import logging
import warnings
from contextlib import contextmanager
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from greenfield.common.files import read_json, write_json_atomic

# Importing langchain_community prints a deprecation notice ("being sunset") on
# every start; it is documented above, so keep the logs readable.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from langchain_community.vectorstores import FAISS
    from langchain_community.vectorstores.utils import DistanceStrategy

log = logging.getLogger("greenfield.rag")

MANIFEST_FILE = "manifest.json"   # what the index was built from (KB hash, model, ...)
INDEX_NAME = "index"              # LangChain writes index.faiss + index.pkl

# The settings that make FAISS scores cosine similarities (see module docstring).
COSINE = {"distance_strategy": DistanceStrategy.MAX_INNER_PRODUCT, "normalize_L2": True}



@contextmanager
def _cosine_store():
    """Hide one misleading warning while a FAISS store object is created.

    LangChain's FAISS warns "Normalizing L2 is not applicable" for inner-product
    stores, yet it DOES normalise every added and query vector when
    normalize_L2 is set (see FAISS.__add / similarity_search_with_score_by_vector),
    which is exactly what turns inner product into cosine similarity.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Normalizing L2 is not applicable.*")
        yield


def build_faiss(documents: list[Document], embeddings: Embeddings) -> FAISS:
    """Embed the documents (one batch call) and put them in a new FAISS store."""
    with _cosine_store():
        return FAISS.from_documents(documents, embeddings, **COSINE)


def faiss_from_vectors(texts_and_vectors: list[tuple[str, list[float]]], embeddings: Embeddings,
                       metadatas: list[dict], ids: list[str] | None = None) -> FAISS:
    """A FAISS store from vectors that were already computed (no embedding call)."""
    with _cosine_store():
        return FAISS.from_embeddings(texts_and_vectors, embeddings, metadatas=metadatas, ids=ids, **COSINE)


def save_faiss(store: FAISS, folder: Path, manifest: dict) -> None:
    """Save the store (LangChain's save_local) plus our manifest.

    The manifest is written LAST: if we crash before it, the next start sees no
    matching manifest and simply rebuilds.
    """
    folder.mkdir(parents=True, exist_ok=True)
    store.save_local(str(folder), index_name=INDEX_NAME)
    write_json_atomic(folder / MANIFEST_FILE, manifest)


def load_faiss(folder: Path, embeddings: Embeddings, expected_manifest: dict) -> FAISS | None:
    """Load a saved store, or None if it is missing, broken or out of date."""
    try:
        if read_json(folder / MANIFEST_FILE) != expected_manifest:
            return None   # built from another KB version or embedding model
        # The docstore is saved with pickle, which LangChain only loads when told
        # it is safe. It is: the file is written by this app into its own data/
        # folder, never received from outside.
        with _cosine_store():
            return FAISS.load_local(str(folder), embeddings, index_name=INDEX_NAME,
                                    allow_dangerous_deserialization=True, **COSINE)
    except Exception as err:   # anything unexpected: rebuilding is always safe
        log.info("Saved FAISS index not usable (%s); it will be rebuilt.", type(err).__name__)
        return None
