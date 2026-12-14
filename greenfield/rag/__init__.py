"""
Retrieval-Augmented Generation (RAG) for the dealership knowledge base, built on LangChain.

Instead of letting the LLM answer from its general knowledge, every factual
question is answered from passages RETRIEVED from knowledge_base.md:

    knowledge_base.md
        -> MarkdownHeaderTextSplitter        one Document per '## ' section   (knowledge/)
        -> RecursiveCharacterTextSplitter    long sections split further       (chunking.py)
        -> Embeddings                        Gemini embedding model            (embeddings.py)
        -> FAISS vector store                langchain_community, saved under data/  (vector_store.py, indexing.py)
        -> VectorRetriever (BaseRetriever)   similarity floor + MMR re-ranking (retrievers.py)
           .with_fallbacks([KeywordRetriever()])   keyword search if embeddings fail
        -> the search tool hands the passages to the LLM, which must answer
           only from them (or say it doesn't know)

semantic_cache.py adds a semantic FAQ cache (also a LangChain FAISS store) in
front of all of this: a question that means the same as one answered before is
answered instantly, without calling the LLM.
"""

from greenfield.rag.chunking import chunk_body, chunk_sections
from greenfield.rag.embeddings import HashingEmbeddings, build_embeddings, embedding_model_id
from greenfield.rag.indexing import KnowledgeIndex
from greenfield.rag.retrievers import KeywordRetriever, VectorRetriever
from greenfield.rag.semantic_cache import CacheHit, SemanticCache

__all__ = [
    "CacheHit", "HashingEmbeddings", "KeywordRetriever", "KnowledgeIndex", "SemanticCache",
    "VectorRetriever", "build_embeddings", "chunk_body", "chunk_sections", "embedding_model_id",
]
