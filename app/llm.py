"""Thin wrapper around the OpenAI-compatible endpoint at OPENAI_BASE_URL.

The client is created lazily so the service starts (and /health passes) even when
the endpoint is unreachable or the key is a dummy (CONTRACT.md section 3, rule 4).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence

from openai import OpenAI

from app.catalog import Assessment, Catalog
from app.compress import compress_history
from app.config import (
    CHAT_MODEL,
    EMBED_TIMEOUT_S,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_S,
    load_settings,
)
from app.prompts import TurnUnderstanding, build_messages, candidate_ids
from app.schemas import Message
from app.status import note_llm_success

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    # No retries: a retry could double the wait; the agent has a search-only fallback.
    s = load_settings()
    return OpenAI(
        api_key=s.openai_api_key or "missing",
        base_url=s.openai_base_url,
        timeout=LLM_TIMEOUT_S,
        max_retries=0,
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


# ---------------------------------------------------------------------------
# Turn understanding: the one Haiku call per /chat request (spec section 04).
# ---------------------------------------------------------------------------


@dataclass
class Turn:
    """Validated LLM output plus its picks mapped back to real catalog items."""

    understanding: TurnUnderstanding
    picks: List[Assessment] = field(default_factory=list)


COST_HEADERS = ("x-litellm-response-cost", "x-litellm-response-cost-usd")


def usage_fields(resp: Any, raw: Any) -> Dict[str, Any]:
    """Token counts and LiteLLM's cost header, None where the endpoint gives nothing."""
    usage = getattr(resp, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    cost = None
    headers = getattr(raw, "headers", None) or {}
    for name in COST_HEADERS:
        try:
            value = headers.get(name)
        except Exception:
            value = None
        if value:
            try:
                cost = float(value)
                break
            except (TypeError, ValueError):
                pass
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "cached_tokens": getattr(details, "cached_tokens", None),
        "cost_usd": cost,
    }


def log_llm_call(ok: bool, seconds: float, resp: Any = None, raw: Any = None) -> None:
    """One INFO line per chat call, so spend against the 5 USD budget is visible (spec 10)."""
    f = usage_fields(resp, raw)
    log.info(
        "llm_call model=%s ok=%s prompt_tokens=%s completion_tokens=%s cached_tokens=%s cost_usd=%s seconds=%.2f",
        CHAT_MODEL, str(ok).lower(), f["prompt_tokens"], f["completion_tokens"],
        f["cached_tokens"], f["cost_usd"], seconds,
    )


def parse_json_object(text: str) -> Dict[str, Any]:
    """The JSON object in a model reply: plain, fenced in ``` or wrapped in prose."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("no JSON object in reply")
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    return data


def understand_turn(
    messages: Sequence[Message], candidates: Sequence[Assessment], catalog: Catalog
) -> Optional[Turn]:
    """Read the conversation with one Haiku call. None on any failure (timeout, network,
    bad JSON, failed validation), so the caller falls back to a search-only answer."""
    ids = candidate_ids(candidates)
    reply_number = sum(1 for m in messages if m.role == "assistant") + 1
    prompt = build_messages(compress_history(messages, catalog), candidates, reply_number)
    start = time.perf_counter()
    raw = resp = None
    try:
        raw = get_client().chat.completions.with_raw_response.create(
            model=CHAT_MODEL,
            messages=prompt,
            temperature=0,
            max_tokens=LLM_MAX_TOKENS,
            response_format={"type": "json_object"},
        )
        resp = raw.parse()
        content = resp.choices[0].message.content or ""
        understanding = TurnUnderstanding.model_validate(parse_json_object(content))
    except Exception as exc:  # network, timeout, auth, empty choices, bad JSON, validation
        log_llm_call(ok=False, seconds=time.perf_counter() - start, resp=resp, raw=raw)
        log.warning("turn understanding failed, using search-only fallback: %s", type(exc).__name__)
        return None
    log_llm_call(ok=True, seconds=time.perf_counter() - start, resp=resp, raw=raw)
    note_llm_success()
    picks: List[Assessment] = []
    for cid in understanding.picks:
        item = ids.get(cid.strip().lower())
        if item is not None and item not in picks:
            picks.append(item)
    return Turn(understanding, picks)
