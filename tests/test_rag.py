"""Tests for the RAG pipeline (greenfield/rag): chunking, MMR, FAISS, index persistence, retrievers.

Everything here runs offline: HashingEmbeddings (deterministic word-hashing
vectors) stands in for the Gemini embedding model. The LangChain splitters,
the LangChain FAISS vector store, its MMR search and our retrievers are the
real production code.
"""

import numpy as np
import pytest
from langchain_community.vectorstores.utils import maximal_marginal_relevance
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from greenfield.agent.session import Session, TurnContext
from greenfield.agent.tools import build_tools
from greenfield.booking import storage
from greenfield.config import Settings
from greenfield.container import build_chat_service, build_retriever
from greenfield.rag.loader import SECTION_KEY, get_kb_sections, section_title
from greenfield.rag import (
    HashingEmbeddings,
    KeywordRetriever,
    KnowledgeIndex,
    VectorRetriever,
    chunk_body,
    chunk_sections,
)
from greenfield.rag.embeddings import to_unit_vectors
from greenfield.rag.vector_store import MANIFEST_FILE, build_faiss, faiss_from_vectors, load_faiss, save_faiss


def section(title: str, body: str) -> Document:
    """Helper: a knowledge-base section, as the Markdown splitter produces it."""
    return Document(page_content=body, metadata={SECTION_KEY: title})


def titles(documents: list[Document]) -> list[str]:
    """Helper: the section titles of retrieved Documents."""
    return [section_title(d) for d in documents]


class CountingEmbeddings(HashingEmbeddings):
    """HashingEmbeddings that counts calls, to prove when the API would be used."""

    def __init__(self):
        super().__init__()
        self.document_calls = 0

    def embed_documents(self, texts):
        self.document_calls += 1
        return super().embed_documents(texts)


def make_index(embeddings=None) -> KnowledgeIndex:
    """Helper: a KnowledgeIndex saved in the (temporary) data folder."""
    return KnowledgeIndex(embeddings or HashingEmbeddings(), "hashing-test", folder=storage.vector_index_dir)


def retriever(**overrides) -> VectorRetriever:
    """Helper: the production retriever with offline embeddings."""
    embeddings = HashingEmbeddings()
    settings = {"top_k": 3, "fetch_k": 8, "lambda_mult": 0.7, "min_score": 0.10, **overrides}
    return VectorRetriever(embeddings=embeddings, index=make_index(embeddings), **settings)


# -------------------------------------------------------------------- chunking

def test_kb_chunks_follow_sections_and_keep_the_price_table_whole():
    """Each KB section becomes one chunk; the price table is never split from its rows."""
    chunks = chunk_sections(get_kb_sections())
    assert [c.metadata["chunk_id"] for c in chunks][:2] == ["hours#0", "services-pricing#0"]
    assert len(chunks) == 8
    pricing = next(c for c in chunks if section_title(c) == "Services & Pricing")
    for service in ["Oil change", "Tyre rotation", "General service", "AC check & refill"]:
        assert service in chunk_body(pricing)
    assert pricing.page_content.startswith("Services & Pricing\n")   # title is embedded too


def test_long_sections_split_at_paragraph_boundaries():
    """A section longer than chunk_size is split between paragraphs, never inside one."""
    paragraphs = [f"Paragraph {i}. " + "word " * 70 for i in range(3)]    # ~360 chars each
    chunks = chunk_sections([section("Long Policy", "\n\n".join(paragraphs))], chunk_size=800)
    assert len(chunks) == 2 and titles(chunks) == ["Long Policy", "Long Policy"]
    assert chunk_body(chunks[0]).count("Paragraph") == 2 and chunk_body(chunks[1]).startswith("Paragraph 2")
    assert [c.metadata["chunk_id"] for c in chunks] == ["long-policy#0", "long-policy#1"]


def test_a_single_huge_paragraph_is_split_by_lines():
    """A paragraph bigger than chunk_size falls back to splitting at line breaks."""
    block = "\n".join(f"- rule number {i} " + "x" * 50 for i in range(30))
    chunks = chunk_sections([section("Rules", block)], chunk_size=500)
    assert len(chunks) > 1 and all(len(chunk_body(c)) <= 500 for c in chunks)
    assert all(chunk_body(c).startswith("- rule number") for c in chunks)   # cut at line starts


# ------------------------------------------------------------------------- MMR
# The MMR maths is LangChain's (used inside FAISS.max_marginal_relevance_search);
# these tests document how lambda_mult trades relevance against diversity.

def unit(*values) -> np.ndarray:
    """Helper: a unit-length vector."""
    return to_unit_vectors(np.array(values, dtype="float32"))[0]


def test_mmr_prefers_diverse_results_over_near_duplicates():
    """With a diversity weight, a near-duplicate loses to a chunk that adds new information."""
    query = unit(1, 0.4, 0)
    a = unit(1, 0, 0)            # relevant (similarity 0.928)
    a_copy = unit(1, 0.02, 0)    # almost identical to a, slightly MORE relevant (0.936)
    b = unit(0.6, 0.8, 0)        # less relevant (0.854), but says something different
    candidates = [a, a_copy, b]
    # Pure relevance: the two near-identical chunks.
    assert maximal_marginal_relevance(query, candidates, k=2, lambda_mult=1.0) == [1, 0]
    # MMR: after a_copy, "a" adds nothing new (similarity to a_copy ~1.0), so b wins.
    assert maximal_marginal_relevance(query, candidates, k=2, lambda_mult=0.5) == [1, 2]


def test_mmr_edge_cases():
    """No candidates -> nothing; k larger than the candidates -> all of them, most relevant first."""
    query = unit(1, 0)
    assert maximal_marginal_relevance(query, [], k=3) == []
    assert maximal_marginal_relevance(query, [unit(0, 1), unit(1, 0)], k=5) == [1, 0]


# ---------------------------------------------------------------- FAISS store

def test_faiss_search_returns_cosine_similarity_best_first():
    """LangChain FAISS (inner product on L2-normalised vectors) ranks by cosine similarity."""
    store = faiss_from_vectors([(f"text {i}", v) for i, v in enumerate([[1, 0], [0, 1], [1, 1]])],
                               HashingEmbeddings(), metadatas=[{SECTION_KEY: f"T{i}"} for i in range(3)])
    hits = store.similarity_search_with_score_by_vector([1, 0.1], k=3)   # query is normalised too
    assert [section_title(doc) for doc, _ in hits] == ["T0", "T2", "T1"]
    assert hits[0][1] == pytest.approx(0.995, abs=0.001)


def test_faiss_index_save_and_load_round_trip(tmp_path):
    """A saved index loads back with the same chunks and search results; a stale one is ignored."""
    embeddings = HashingEmbeddings()
    store = build_faiss(chunk_sections(get_kb_sections()), embeddings)
    save_faiss(store, tmp_path, {"kb_sha256": "abc"})

    loaded = load_faiss(tmp_path, embeddings, {"kb_sha256": "abc"})
    query = embeddings.embed_query("tyre rotation price")
    assert loaded.index.ntotal == store.index.ntotal == 8
    original = store.similarity_search_with_score_by_vector(query, k=2)
    again = loaded.similarity_search_with_score_by_vector(query, k=2)
    assert [(d.page_content, round(s, 5)) for d, s in again] == [(d.page_content, round(s, 5)) for d, s in original]
    assert load_faiss(tmp_path, embeddings, {"kb_sha256": "different"}) is None   # stale -> rebuild
    (tmp_path / MANIFEST_FILE).write_text("not json", encoding="utf-8")
    assert load_faiss(tmp_path, embeddings, {"kb_sha256": "abc"}) is None         # broken -> rebuild


def test_index_is_embedded_once_then_loaded_from_disk(monkeypatch):
    """The KB is embedded only when needed: later starts load the saved index; a KB edit rebuilds it."""
    first = CountingEmbeddings()
    make_index(first).get()
    assert first.document_calls == 1 and (storage.vector_index_dir() / MANIFEST_FILE).exists()

    second = CountingEmbeddings()          # e.g. after a server restart
    index = make_index(second)
    index.get()
    assert second.document_calls == 0      # loaded from disk, no embedding calls

    # Simulate an edit of knowledge_base.md: its fingerprint changes.
    monkeypatch.setattr("greenfield.rag.indexing.kb_fingerprint", lambda: "edited")
    index.get()
    assert second.document_calls == 1      # rebuilt automatically


# ------------------------------------------------------------------ retrievers

def test_vector_retriever_finds_the_right_sections():
    """Questions are answered from the right KB sections (retriever.invoke -> Documents)."""
    assert titles(retriever().invoke("How much is a tyre rotation?"))[0] == "Services & Pricing"
    assert titles(retriever().invoke("Do you accept UPI?"))[0] == "Payment"
    found = titles(retriever().invoke("Can I get a loaner for an oil change?"))
    assert "Loaner Cars" in found and "Services & Pricing" in found   # both facts are needed


def test_vector_retriever_returns_nothing_below_the_relevance_threshold():
    """Off-topic questions retrieve nothing, so the tool tells the model to use the fallback."""
    for question in ["What's the weather like?", "Who won the cricket match?"]:
        assert retriever().invoke(question) == []


def test_vector_retriever_applies_mmr(monkeypatch):
    """With two near-identical chunks, MMR returns the duplicate only once."""
    sections = [section("Payment", "We accept UPI and cards."),
                section("Payment (copy)", "We accept UPI and cards."),
                section("Waiting Area", "Free Wi-Fi and UPI-free coffee while you wait.")]
    monkeypatch.setattr("greenfield.rag.indexing.get_kb_sections", lambda: sections)
    plain = titles(retriever(top_k=2, lambda_mult=1.0, min_score=0.0).invoke("pay by UPI"))
    diverse = titles(retriever(top_k=2, lambda_mult=0.3, min_score=0.0).invoke("pay by UPI"))
    assert sorted(plain) == ["Payment", "Payment (copy)"]      # pure similarity: the duplicate pair
    assert diverse[0].startswith("Payment") and diverse[1] == "Waiting Area"


def test_retrieved_documents_carry_body_section_and_relevance():
    """Results are LangChain Documents: body text without the title, section + score in metadata."""
    doc = retriever().invoke("Do you accept UPI?")[0]
    assert isinstance(doc, Document) and not doc.page_content.startswith("Payment\n")
    assert doc.metadata[SECTION_KEY] == "Payment" and 0 < doc.metadata["relevance"] <= 1


class BrokenRetriever(BaseRetriever):
    """A primary retriever whose embedding API is down."""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        raise ConnectionError("embedding API unreachable")


class EmptyRetriever(BaseRetriever):
    """A primary retriever that (correctly) finds nothing relevant."""

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun):
        return []


def test_with_fallbacks_uses_keywords_only_when_the_primary_fails():
    """.with_fallbacks: errors switch to keyword search; an honest 'nothing found' does not."""
    broken = BrokenRetriever().with_fallbacks([KeywordRetriever()])
    empty = EmptyRetriever().with_fallbacks([KeywordRetriever()])
    assert titles(broken.invoke("Do you accept UPI?"))[0] == "Payment"
    assert empty.invoke("Do you accept UPI?") == []


def test_search_tool_returns_vector_passages_with_relevance():
    """The search tool (a LangChain tool), given the FAISS retriever, returns passages with a score."""
    search = build_tools(retriever())[0]
    config = {"configurable": {"session": Session(), "ctx": TurnContext("UPI?")}}
    result = search.invoke({"query": "Do you accept UPI?"}, config)
    assert result["found"] is True and result["sections"][0]["title"] == "Payment"
    assert 0 < result["sections"][0]["relevance"] <= 1


def test_container_wires_faiss_retriever_and_cache_in_offline_mode():
    """The production wiring with offline embeddings: FAISS+MMR with keyword fallback, cache on."""
    service = build_chat_service(Settings(embedding_provider="hashing"))
    assert service.retrieval_name == "faiss+mmr (fallback: keyword)"
    assert service.faq_cache is not None
    service.warm_up()                                   # builds and saves the index
    assert (storage.vector_index_dir() / MANIFEST_FILE).exists()


class BrokenEmbeddings(HashingEmbeddings):
    """An embedding model whose API is down (quota used up, no network)."""

    def embed_documents(self, texts):
        raise ConnectionError("embedding API unreachable")

    def embed_query(self, text):
        raise ConnectionError("embedding API unreachable")


def test_container_retriever_falls_back_to_keywords_when_embeddings_fail():
    """The production retriever (vector.with_fallbacks([keyword])) still answers when embedding fails."""
    retriever, _, name = build_retriever(Settings(embedding_provider="hashing"), BrokenEmbeddings())
    assert name == "faiss+mmr (fallback: keyword)"
    assert titles(retriever.invoke("Do you accept UPI?"))[0] == "Payment"
