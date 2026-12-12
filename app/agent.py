"""Conversation agent.

Takes the full (stateless) message history and decides the next move:
clarify, recommend, refine, compare, or refuse.

TODO: replace the placeholder policy with retrieval + LLM.
"""

from __future__ import annotations

import logging
from typing import Iterable, List

from app.catalog import Catalog
from app.schemas import ChatResponse, Message, Recommendation
from app.config import MAX_RECOMMENDATIONS

log = logging.getLogger(__name__)

FALLBACK_REPLY = (
    "Sorry, I couldn't process that just now. Could you tell me about the role "
    "you're hiring for and what you'd like to assess?"
)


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


class Agent:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def respond(self, messages: List[Message]) -> ChatResponse:
        # Placeholder policy: always ask for context. Schema-valid, never recommends.
        return ChatResponse(
            reply="Happy to help. What role are you hiring for, and what would you like to assess?",
            recommendations=[],
            end_of_conversation=False,
        )
