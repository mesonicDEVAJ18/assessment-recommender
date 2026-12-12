"""Conversation agent.

Takes the full (stateless) message history and decides the next move:
clarify, recommend, refine, compare, or refuse. One Haiku call reads the turn;
search, filters, ordering and grounding stay in code. If the call fails, a
search-only answer keeps every response schema-valid.
"""

from __future__ import annotations

import logging
import re
from typing import Callable, Iterable, List, Optional, Sequence

from app import llm
from app.catalog import Assessment, Catalog, find_aliases
from app.compress import skill_vocab
from app.config import CANDIDATE_K, MAX_RECOMMENDATIONS, MIN_RECOMMENDATIONS, POOL_K, VAGUE_MAX_WORDS
from app.guard import SAFE_LEAD_IN, SAFE_QUESTION, checked_text, detect_injection, refusal_response
from app.llm import Turn
from app.prompts import TurnUnderstanding
from app.schemas import ChatResponse, Message, Recommendation
from app.search import SearchFilters, Searcher, get_searcher, tokenize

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


# ---------------------------------------------------------------------------
# Turn flow (spec section 03): guard, search, one LLM call, route, ground.
# ---------------------------------------------------------------------------

NO_FIT_REPLY = (
    "None of the catalog assessments fit all of those limits. Could you relax one of "
    "them, for example the language or the maximum duration?"
)


def _name_tokens(text: str) -> set[str]:
    return set(tokenize(text))


def resolve_names(
    names: Iterable[str], catalog: Catalog, among: Sequence[Assessment] = ()
) -> List[Assessment]:
    """Catalog items the user meant by these names ("OPQ", "REST", "Excel").

    Exact name or alias first; then items in `among` (the current shortlist) whose
    name contains every word; then catalog-wide, only when that is unambiguous
    (at most MAX_WIDE_MATCHES items, e.g. the Excel versions).
    """
    out: List[Assessment] = []

    def push(items: Iterable[Assessment]) -> None:
        for a in items:
            if a not in out:
                out.append(a)

    for name in names:
        exact = catalog.resolve(name=name)
        if exact is not None:
            push([exact])
            continue
        aliased = find_aliases(name, catalog)
        if aliased:
            push(aliased)
            continue
        want = _name_tokens(name)
        if not want:
            continue
        local = _matching(want, among)
        if local:
            push(local)
            continue
        wide = _matching(want, catalog.items)
        if 0 < len(wide) <= MAX_WIDE_MATCHES:
            push(wide)
    return out


MAX_WIDE_MATCHES = 3  # "Excel" -> its three versions; anything broader is ambiguous


def _matching(want: set[str], items: Sequence[Assessment]) -> List[Assessment]:
    """Items whose name has every wanted word; failing that, words starting with them
    ("REST" -> "RESTful Web Services")."""
    exact = [a for a in items if want <= _name_tokens(a.name)]
    if exact:
        return exact

    def covers(a: Assessment) -> bool:
        toks = _name_tokens(a.name)
        return all(any(t.startswith(w) for t in toks) for w in want if len(w) >= 3) and all(
            len(w) >= 3 or w in toks for w in want
        )

    return [a for a in items if covers(a)]


def filters_from(u: TurnUnderstanding, catalog: Catalog, current: Sequence[Assessment]) -> SearchFilters:
    """Hard limits from the LLM's reading of the conversation, applied in code."""
    return SearchFilters(
        avoid_types=set(u.avoid_types),
        language=u.language,
        max_minutes=u.max_minutes,
        removed_urls={a.url for a in resolve_names(u.remove, catalog, current)},
        keep_urls={a.url for a in resolve_names(u.add, catalog, current)},
    )


def _skill_hit(skill: str, searcher: Searcher, filters: SearchFilters) -> Optional[Assessment]:
    """Best test for one named skill, only if the item's name carries the skill's words,
    so "communication" can't drag in an unrelated test. Among the top BM25 hits, the
    name that covers the skill most closely wins ("SQL" -> "SQL (New)", not "Oracle PL/SQL")."""
    want = _name_tokens(skill)
    if not want:
        return None
    best: Optional[Assessment] = None
    best_key: Optional[tuple] = None
    for rank, a in enumerate(searcher.skill_matches(skill, filters, n=5)):
        toks = _name_tokens(a.name)
        overlap = len(want & toks)
        if not overlap:
            continue
        key = (-overlap, len(toks - want), rank)
        if best_key is None or key < best_key:
            best, best_key = a, key
    return best


def build_shortlist(
    u: TurnUnderstanding,
    picks: Sequence[Assessment],
    pool: Sequence[Assessment],
    current: Sequence[Assessment],
    filters: SearchFilters,
    searcher: Searcher,
    catalog: Catalog,
) -> List[Assessment]:
    """Interim order until the slot rules (#21): current list on refine, explicit adds,
    one test per named skill, LLM picks, then search order to fill five. Every item
    passes the filters; at most ten."""
    out: List[Assessment] = []

    def push(a: Optional[Assessment]) -> None:
        if a is not None and a not in out and filters.allows(a) and len(out) < MAX_RECOMMENDATIONS:
            out.append(a)

    if u.action == "refine":
        for a in current:
            push(a)
    for a in resolve_names(u.add, catalog, current):
        push(a)
    for skill in u.skills:
        push(_skill_hit(skill, searcher, filters))
    for a in picks:
        push(a)
    for a in pool:
        if len(out) >= MIN_RECOMMENDATIONS:
            break
        push(a)
    return out


def _to_recs(items: Iterable[Assessment]) -> List[Recommendation]:
    return [Recommendation(name=a.name, url=a.url, test_type=a.test_type) for a in items][:MAX_RECOMMENDATIONS]


def _respond(reply: str, recs: List[Recommendation]) -> ChatResponse:
    return ChatResponse(reply=reply, recommendations=recs, end_of_conversation=False)


class Agent:
    def __init__(
        self,
        catalog: Catalog,
        searcher: Optional[Searcher] = None,
        understand: Optional[Callable[..., Optional[Turn]]] = None,
    ):
        self.catalog = catalog
        self._searcher = searcher
        self._understand = understand

    def searcher(self) -> Searcher:
        return self._searcher or get_searcher()

    def respond(self, messages: List[Message]) -> ChatResponse:
        catalog = self.catalog
        current_recs = shortlist_from_history(messages, catalog)
        # Pattern guard first: obvious injection is refused locally, no LLM call.
        if detect_injection(_last_user_text(messages)):
            return refusal_response("injection", current_recs)

        current = [a for a in (catalog.by_url(r.url) for r in current_recs) if a is not None]
        searcher = self.searcher()
        user_texts = [m.content for m in messages if m.role == "user"]
        pool = [c.item for c in searcher.search(user_texts, k=POOL_K)]

        understand = self._understand or llm.understand_turn
        turn = understand(messages, pool[:CANDIDATE_K], catalog)
        if turn is None:
            return self.fallback(messages, pool, current_recs)

        u = turn.understanding
        if u.action == "refuse":
            return refusal_response(u.refuse_reason or "off_topic", current_recs)  # type: ignore[arg-type]
        if u.action == "clarify":
            return _respond(compose_reply(catalog, u.question or u.lead_in or SAFE_QUESTION, []), [])

        named = resolve_names(u.compare_items, catalog, current)
        if u.action == "compare" and current:
            items = current  # a question about the list returns it unchanged
        else:
            filters = filters_from(u, catalog, current)
            items = build_shortlist(u, turn.picks, pool, current, filters, searcher, catalog)
        if not items:
            return _respond(compose_reply(catalog, NO_FIT_REPLY, []), [])
        recs = _to_recs(items)
        allowed = [r.name for r in recs] + [a.name for a in named]
        return _respond(compose_reply(catalog, u.lead_in or SAFE_LEAD_IN, recs, allowed=allowed), recs)

    def fallback(
        self, messages: List[Message], pool: Sequence[Assessment], current: List[Recommendation]
    ) -> ChatResponse:
        """Search-only answer when the LLM call fails: never an error, never invented items.

        An existing shortlist is returned unchanged. Otherwise a clearly vague chat gets
        a fixed question, and anything else gets the top search results.
        """
        catalog = self.catalog
        if current:
            return _respond(compose_reply(catalog, SAFE_LEAD_IN, current), current)
        if not pool or is_vague(messages, catalog):
            return _respond(SAFE_QUESTION, [])
        recs = _to_recs(pool[:MIN_RECOMMENDATIONS])
        return _respond(compose_reply(catalog, SAFE_LEAD_IN, recs), recs)


def is_vague(messages: Sequence[Message], catalog: Catalog) -> bool:
    """First turn, short, and no catalog skill word: "I need an assessment"."""
    if any(m.role == "assistant" for m in messages):
        return False
    text = " ".join(m.content for m in messages if m.role == "user")
    if len(text.split()) > VAGUE_MAX_WORDS:
        return False
    return not (skill_vocab(catalog) & set(tokenize(text)))
