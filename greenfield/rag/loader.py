"""
Read knowledge_base.md and split it into '## Heading' sections.

Uses LangChain's MarkdownHeaderTextSplitter, so every section is a LangChain
`Document`:
    page_content        the text under the heading
    metadata["section"] the heading, e.g. "Loaner Cars"

Single responsibility: turning the Markdown file into section Documents (plus
two facts every part of the app needs: the contact phone number and the
"I don't know" fallback sentence). Searching is done by the other rag modules.

It lives in the rag package (first step of the pipeline) but is also used by
booking/catalogue.py, which parses prices and hours from the same sections,
so there is exactly one parser for the knowledge base.
"""

from __future__ import annotations

import hashlib    # sha256 fingerprint of the KB (to know when the FAISS index is stale)
import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from greenfield import config

# Metadata key under which the splitter stores the '## ' heading text.
SECTION_KEY = "section"

# Split at level-2 headings only; strip_headers=True keeps the heading out of
# page_content (it is in the metadata instead).
_SPLITTER = MarkdownHeaderTextSplitter(headers_to_split_on=[("##", SECTION_KEY)], strip_headers=True)


def load_kb_text() -> str:
    """Read the whole knowledge base file.

    Read on every call (no caching) so edits to knowledge_base.md take effect
    without restarting the server. The file is tiny, so this is cheap.
    """
    return config.KB_FILE.read_text(encoding="utf-8")


def kb_fingerprint() -> str:
    """A hash that changes whenever the knowledge base text changes.

    Used to rebuild the FAISS index and to empty the FAQ cache after a KB edit,
    so neither ever serves outdated facts.
    """
    return hashlib.sha256(load_kb_text().encode("utf-8")).hexdigest()


def section_title(doc: Document) -> str:
    """The '## ' heading a section Document came from."""
    return doc.metadata[SECTION_KEY]


def parse_kb_sections(markdown: str) -> list[Document]:
    """Split Markdown text into one Document per '## ' section, in file order."""
    sections = []
    for doc in _SPLITTER.split_text(markdown):
        if SECTION_KEY not in doc.metadata:
            continue   # text before the first '## ' (the '# Greenfield Motors' title)
        # The splitter joins lines that were separated by a blank line with
        # "  \n" (Markdown line break); drop those trailing spaces.
        clean = "\n".join(line.rstrip() for line in doc.page_content.splitlines())
        sections.append(Document(page_content=clean, metadata={SECTION_KEY: doc.metadata[SECTION_KEY]}))
    return sections


def get_kb_sections() -> list[Document]:
    """Convenience wrapper: read the file and split it into section Documents."""
    return parse_kb_sections(load_kb_text())


def contact_phone() -> str:
    """Dealership phone number, read from the KB 'Contact' section."""
    for section in get_kb_sections():
        # Matches the KB's phone format, e.g. 080-1234-5678.
        match = re.search(r"\d{3}-\d{4}-\d{4}", section.page_content)
        if section_title(section).lower() == "contact" and match:
            return match.group(0)
    return "the dealership"  # only if the KB has no phone number at all


def fallback_message() -> str:
    """The exact sentence the bot uses when the KB does not have the answer.

    Change this one function to change the "I don't know" wording everywhere:
    the system prompt, the retrieval results and the tests all call it.
    """
    return (
        "I don't have that information in our dealership knowledge base. "
        f"Please contact Greenfield Motors at {contact_phone()} for confirmation."
    )
