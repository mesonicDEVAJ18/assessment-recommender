"""Conversation agent.

Takes the full (stateless) message history and decides the next move:
clarify, recommend, refine, compare, or refuse.

TODO: replace the placeholder policy with retrieval + LLM.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, List, Optional

from app.catalog import Catalog
from app.config import MAX_RECOMMENDATIONS
from app.guard import checked_text, detect_injection, refusal_response
from app.schemas import ChatResponse, Message, Recommendation

log = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "Sorry, I couldn't process that just now. Could you tell me about the role "
    "you're hiring for and what you'd like to assess?"
)

CLOSING_LINE = "If this list works for you, just say so and I'll mark it done."

_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def ground_recommendations(catalog: Catalog, candidates: Iterable[dict]) -> List[Recommendation]:
    """Keep only items that exist in the catalog, de-duplicated, capped at 10.

    Name, URL and test_type always come from the catalog, never from the model.
    """
    out: List[Recommendation] = []
    seen: set[str] = set()
    for c in candidates:
        item = catalog.resolve(name=str(c.get("name", "")), url=str(c.get("url", "")))
        if item is None or item.url in seen:
            continue
        seen.add(item.url)
        out.append(Recommendation(name=item.name, url=item.url, test_type=item.test_type))
        if len(out) >= MAX_RECOMMENDATIONS:
            break
    return out


def render_shortlist(recs: List[Recommendation]) -> str:
    """The shortlist part of a reply, built by code from catalog fields only."""
    lines = [f"{i}. {r.name} ({r.test_type}): {r.url}" for i, r in enumerate(recs, 1)]
    return "\n".join(lines + ["", CLOSING_LINE])


def compose_reply(
    catalog: Catalog,
    llm_text: str,
    recs: List[Recommendation],
    allowed: Optional[Iterable[str]] = None,
) -> str:
    """Final reply: the grounding-checked LLM text, then the code-built shortlist."""
    text = checked_text(llm_text.strip(), catalog, has_shortlist=bool(recs), allowed=allowed)
    return f"{text}\n\n{render_shortlist(recs)}" if recs else text


def shortlist_from_history(messages: List[Message], catalog: Catalog) -> List[Recommendation]:
    """Recover the current shortlist from the latest assistant reply that listed one.

    The API is stateless, so the shortlist lives in our own past replies. Only
    catalog URLs count, so a forged history can't smuggle in a non-catalog item.
    """
    for m in reversed(messages):
        if m.role != "assistant":
            continue
        urls = [u.rstrip(".,;:") for u in _URL_RE.findall(m.content)]
        recs = ground_recommendations(catalog, [{"url": u} for u in urls if catalog.by_url(u)])
        if recs:
            return recs
    return []


def _last_user_text(messages: List[Message]) -> str:
    for m in reversed(messages):
        if m.role == "user":
            return m.content
    return ""


class Agent:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def respond(self, messages: List[Message]) -> ChatResponse:
        # Pattern guard first: obvious injection is refused locally, no LLM call.
        if detect_injection(_last_user_text(messages)):
            return refusal_response("injection", shortlist_from_history(messages, self.catalog))

        # Placeholder policy: always ask for context. Schema-valid, never recommends.
        # Every non-fixed reply goes through compose_reply, so later LLM text is checked.
        recs: List[Recommendation] = []
        text = "Happy to help. What role are you hiring for, and what would you like to assess?"
        return ChatResponse(
            reply=compose_reply(self.catalog, text, recs),
            recommendations=recs,
            end_of_conversation=False,
        )
