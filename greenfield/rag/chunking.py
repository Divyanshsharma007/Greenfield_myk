"""
Chunking: cut the knowledge base into pieces that are embedded and retrieved.

Two LangChain splitters, one after the other (structure-aware chunking):
  1. MarkdownHeaderTextSplitter (in greenfield/knowledge) cuts the file at every
     '## ' heading, so a chunk never mixes two topics.
  2. RecursiveCharacterTextSplitter cuts a section further ONLY if it is longer
     than `chunk_size`, trying paragraph breaks first, then line breaks, then
     spaces. Short sections (all of them, today) stay whole, so the price table
     is never separated from its rows.

Every chunk starts with its section title ("Loaner Cars\n...") so the topic is
part of what gets embedded, and carries metadata:
    section   the heading, e.g. "Loaner Cars"
    chunk_id  stable id, e.g. "loaner-cars#0"
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from greenfield.knowledge import SECTION_KEY, section_title

# Bump this when the chunking rules change: the saved FAISS index records it
# and is rebuilt automatically when it no longer matches.
CHUNKER_VERSION = "lc-markdown-recursive-v1"
DEFAULT_CHUNK_SIZE = 800


def _slug(title: str) -> str:
    """'Pick-up & Drop' -> 'pick-up-drop' (used in chunk ids)."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def chunk_sections(sections: list[Document], chunk_size: int = DEFAULT_CHUNK_SIZE) -> list[Document]:
    """Split section Documents into chunk Documents, keeping the knowledge-base order."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0,                       # facts are short; overlap would only duplicate them
        separators=["\n\n", "\n", " ", ""],    # paragraph -> line -> word -> character
    )
    chunks: list[Document] = []
    for section in sections:
        title = section_title(section)
        pieces = splitter.split_text(section.page_content)
        for i, piece in enumerate(pieces):
            chunks.append(Document(
                page_content=f"{title}\n{piece}",   # title first: it is part of the meaning
                metadata={SECTION_KEY: title, "chunk_id": f"{_slug(title)}#{i}"},
            ))
    return chunks


def chunk_body(chunk: Document) -> str:
    """The chunk text without its leading title line (what is shown to the model as 'content')."""
    title = section_title(chunk)
    text = chunk.page_content
    return text[len(title) + 1:] if text.startswith(title + "\n") else text
