"""Thin wrapper around the OpenAI-compatible endpoint at OPENAI_BASE_URL.

The client is created lazily so the service starts (and /health passes) even when
the endpoint is unreachable or the key is a dummy (CONTRACT.md section 3, rule 4).
"""

from __future__ import annotations

from functools import lru_cache

from openai import OpenAI

from app.config import LLM_TIMEOUT_S, load_settings


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    s = load_settings()
    return OpenAI(
        api_key=s.openai_api_key or "missing",
        base_url=s.openai_base_url,
        timeout=LLM_TIMEOUT_S,
        max_retries=1,
    )
