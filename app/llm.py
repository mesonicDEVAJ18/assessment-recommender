"""Thin wrapper around the OpenAI-compatible endpoint at OPENAI_BASE_URL.

The client is created lazily so the service starts (and /health passes) even when
the endpoint is unreachable or the key is a dummy (CONTRACT.md section 3, rule 4).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import List, Optional

from openai import OpenAI

from app.config import (
    EMBED_TIMEOUT_S,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    LLM_TIMEOUT_S,
    load_settings,
)
from app.status import note_llm_success

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    s = load_settings()
    return OpenAI(
        api_key=s.openai_api_key or "missing",
        base_url=s.openai_base_url,
        timeout=LLM_TIMEOUT_S,
        max_retries=1,
    )


@lru_cache(maxsize=1)
def get_embed_client() -> OpenAI:
    s = load_settings()
    return OpenAI(
        api_key=s.openai_api_key or "missing",
        base_url=s.openai_base_url,
        timeout=EMBED_TIMEOUT_S,
        max_retries=0,
    )


def embed_query(text: str) -> Optional[List[float]]:
    """Embed one query. Returns None on any failure so search can use BM25 alone."""
    if not text.strip():
        return None
    try:
        resp = get_embed_client().embeddings.create(
            model=EMBEDDING_MODEL, input=[text], dimensions=EMBEDDING_DIMENSIONS
        )
        vec = list(resp.data[0].embedding)
        note_llm_success()
        return vec
    except Exception as exc:  # network, auth, timeout, bad payload
        log.warning("query embedding failed, using BM25 only: %s", type(exc).__name__)
        return None
