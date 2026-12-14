"""
Knowledge base access: reading knowledge_base.md and splitting it into sections.

Both the booking rules (prices, hours) and the RAG pipeline (chunks to embed)
read the knowledge base through this package, so there is exactly one parser
(LangChain's MarkdownHeaderTextSplitter). Sections are LangChain Documents.
"""

from greenfield.knowledge.kb_loader import (
    SECTION_KEY,
    contact_phone,
    fallback_message,
    get_kb_sections,
    kb_fingerprint,
    load_kb_text,
    parse_kb_sections,
    section_title,
)

__all__ = [
    "SECTION_KEY", "contact_phone", "fallback_message", "get_kb_sections",
    "kb_fingerprint", "load_kb_text", "parse_kb_sections", "section_title",
]
