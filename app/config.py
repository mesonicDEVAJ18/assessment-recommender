"""Runtime configuration.

Per CONTRACT.md the container receives only OPENAI_API_KEY, OPENAI_BASE_URL and PORT.
Nothing else may be read from the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "data" / "shl_product_catalog.json"

# Committed Chroma index (CONTRACT.md section 5, Option A).
INDEX_DIR = ROOT_DIR / "index"
INDEX_COLLECTION = "catalog"

# Models enabled on the OPENAI_BASE_URL endpoint (see README).
CHAT_MODEL = "claude-haiku-5.5"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536  # same value for the index and every query

# Search (spec section 05).
EMBED_TIMEOUT_S = 2.0  # one try; on failure search falls back to BM25 alone
EMBED_QUERY_MAX_CHARS = 1500
CANDIDATE_K = 20  # candidates shown to the LLM
POOL_K = 40  # candidates kept in code for filtering and filling the shortlist
RRF_K = 60

# Limits from CONTRACT.md section 4.
CHAT_TIMEOUT_S = 30
# Spec section 10: one Haiku call, 6 s, no retry, so embedding (2 s) + LLM stay near 8 s.
LLM_TIMEOUT_S = 6.0
LLM_MAX_TOKENS = 300
MAX_RECOMMENDATIONS = 10
MIN_RECOMMENDATIONS = 5  # Recall@5 scores the first five; an empty slot can only lose points
# Search-only fallback: a first message this short with no catalog skill word is "vague".
VAGUE_MAX_WORDS = 12


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_base_url: str | None
    port: int


def load_settings() -> Settings:
    return Settings(
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
        port=int(os.environ.get("PORT", "8000")),
    )
