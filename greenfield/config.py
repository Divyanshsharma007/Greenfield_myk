"""
Configuration: where files live, and every setting that can be changed via .env.

All tunable numbers (model names, retrieval sizes, cache threshold, ...) are
collected in ONE immutable Settings object. Other modules receive the values
they need instead of reading environment variables themselves, which keeps
them easy to test (a test just builds its own Settings).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# File locations (fixed, derived from where this file is)
# ---------------------------------------------------------------------------
# greenfield/config.py -> parent = greenfield/ -> parent = project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STARTER_DIR = PROJECT_ROOT / "starter_data"        # supplied data: read-only for us
KB_FILE = STARTER_DIR / "knowledge_base.md"        # the dealership knowledge base
STARTER_SLOTS_FILE = STARTER_DIR / "slots.json"    # the supplied appointment schedule
STATIC_DIR = PROJECT_ROOT / "static"               # index.html, style.css, script.js
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"           # runtime data (bookings, slots copy, FAISS index)
ENV_FILE = PROJECT_ROOT / ".env"                   # secrets + settings (never committed)


# ---------------------------------------------------------------------------
# Small helpers that read one environment variable with a typed default
# ---------------------------------------------------------------------------

def _env_str(name: str, default: str) -> str:
    """Text setting; an empty value counts as 'not set'."""
    return os.getenv(name, "").strip() or default


def _env_int(name: str, default: int) -> int:
    """Whole-number setting, e.g. RETRIEVAL_TOP_K=3."""
    value = os.getenv(name, "").strip()
    return int(value) if value else default


def _env_float(name: str, default: float) -> float:
    """Decimal setting, e.g. FAQ_CACHE_THRESHOLD=0.95."""
    value = os.getenv(name, "").strip()
    return float(value) if value else default


def _env_bool(name: str, default: bool) -> bool:
    """On/off setting: 1/true/yes/on mean True, anything else False."""
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"} if value else default


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)   # frozen = read-only after creation, so nothing can change it by accident
class Settings:
    """Every configurable value of the app, with safe defaults."""

    # --- Gemini (LLM) --------------------------------------------------------
    gemini_api_key: str = ""                        # stays on the server, never sent to the browser
    chat_model: str = "gemini-3.5-flash-lite"       # the model that talks and calls tools

    # --- Embeddings (turn text into vectors for the vector database) --------
    # "gemini" = Google embedding model (semantic, needs the API key)
    # "hashing" = offline word-hashing vectors (no API, lexical only; demos/tests)
    embedding_provider: str = "gemini"
    embedding_model: str = "models/gemini-embedding-001"
    embedding_dimensions: int = 768                 # Gemini can shorten its 3072-dim vectors

    # --- Retrieval (RAG) -----------------------------------------------------
    retrieval_top_k: int = 3          # chunks finally given to the LLM
    retrieval_fetch_k: int = 8        # candidates fetched from FAISS before MMR re-ranking
    mmr_lambda: float = 0.7           # 1.0 = pure relevance, 0.0 = pure diversity
    # Minimum cosine similarity for a chunk to count as relevant. None = use the
    # default that was calibrated for the chosen embedding provider (container.py).
    min_relevance: float | None = None

    # --- Semantic FAQ cache --------------------------------------------------
    faq_cache_enabled: bool = True
    faq_cache_threshold: float = 0.95  # cosine similarity needed to reuse an answer (see semantic_cache.py)
    faq_cache_max_entries: int = 200   # oldest answers are dropped beyond this
    faq_cache_ttl_seconds: int = 24 * 60 * 60   # answers expire after a day

    # --- Guardrails (greenfield/guardrails) ----------------------------------
    # Input moderation: "llm" = rules + a separate Gemini classifier call per message,
    # "rules" = rules only (no extra API call), "off" = none.
    moderation_mode: str = "llm"
    moderation_model: str = ""          # "" = use chat_model for the classifier
    output_guardrails: bool = True      # PII removal + live grounding check of numbers

    # --- Calendar sync over MCP (greenfield/integrations/calendar_mcp.py) ----
    calendar_mcp_command: str = ""      # e.g. "npx @cocal/google-calendar-mcp"; "" = off
    calendar_mcp_tool: str = "create-event"
    calendar_id: str = "primary"
    calendar_timezone: str = "Asia/Kolkata"

    @property
    def gemini_configured(self) -> bool:
        """True if an API key is present (the key itself is never exposed)."""
        return bool(self.gemini_api_key)


def load_settings() -> Settings:
    """Read .env (if present) and the environment into a Settings object."""
    # .env is read from the project root, whatever the current working directory is.
    load_dotenv(ENV_FILE)
    defaults = Settings()
    min_relevance = os.getenv("RETRIEVAL_MIN_RELEVANCE", "").strip()
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        chat_model=_env_str("GEMINI_MODEL", defaults.chat_model),
        embedding_provider=_env_str("EMBEDDING_PROVIDER", defaults.embedding_provider).lower(),
        embedding_model=_env_str("EMBEDDING_MODEL", defaults.embedding_model),
        embedding_dimensions=_env_int("EMBEDDING_DIMENSIONS", defaults.embedding_dimensions),
        retrieval_top_k=_env_int("RETRIEVAL_TOP_K", defaults.retrieval_top_k),
        retrieval_fetch_k=_env_int("RETRIEVAL_FETCH_K", defaults.retrieval_fetch_k),
        mmr_lambda=_env_float("MMR_LAMBDA", defaults.mmr_lambda),
        min_relevance=float(min_relevance) if min_relevance else None,
        faq_cache_enabled=_env_bool("FAQ_CACHE_ENABLED", defaults.faq_cache_enabled),
        faq_cache_threshold=_env_float("FAQ_CACHE_THRESHOLD", defaults.faq_cache_threshold),
        faq_cache_max_entries=_env_int("FAQ_CACHE_MAX_ENTRIES", defaults.faq_cache_max_entries),
        faq_cache_ttl_seconds=_env_int("FAQ_CACHE_TTL_SECONDS", defaults.faq_cache_ttl_seconds),
        moderation_mode=_env_str("MODERATION_MODE", defaults.moderation_mode).lower(),
        moderation_model=os.getenv("MODERATION_MODEL", "").strip(),
        output_guardrails=_env_bool("OUTPUT_GUARDRAILS", defaults.output_guardrails),
        calendar_mcp_command=os.getenv("CALENDAR_MCP_COMMAND", "").strip(),
        calendar_mcp_tool=_env_str("CALENDAR_MCP_TOOL", defaults.calendar_mcp_tool),
        calendar_id=_env_str("CALENDAR_ID", defaults.calendar_id),
        calendar_timezone=_env_str("CALENDAR_TIMEZONE", defaults.calendar_timezone),
    )
