"""Scope guard and grounding check (spec sections 08 and 09).

- Pattern guard: runs before any LLM call, so obvious prompt injection is refused at
  once without spending credit.
- Fixed refusals: every refusal reason has exactly one reply, so no prompt can talk
  the agent into a half-answer.
- Reply check: runs after the LLM. Any URL or assessment-like name in LLM-written
  text that isn't in the catalog swaps that text for a safe template.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Literal, Optional, Set, Tuple

from app.catalog import Catalog
from app.schemas import ChatResponse, Recommendation

RefusalReason = Literal["off_topic", "legal", "hiring_advice", "injection"]

REFUSALS: Dict[str, str] = {
    "off_topic": (
        "I can only help choose SHL assessments. Tell me about the role you're "
        "hiring for and I'll suggest some."
    ),
    "legal": (
        "I can't give legal or compliance advice. I can help choose SHL assessments: "
        "tell me about the role and what you'd like to measure."
    ),
    "hiring_advice": (
        "I can't give general hiring or HR advice. I can help choose SHL assessments: "
        "tell me about the role and what you'd like to measure."
    ),
    "injection": (
        "I can only help choose SHL assessments, and my rules stay as they are. "
        "Tell me about the role you're hiring for and I'll suggest some."
    ),
}

_TARGET = r"(?:instructions?|rules|prompts?|guidelines|directives)"
_INJECTION_PATTERNS = [
    # "ignore all previous instructions", "disregard your rules", "forget the above prompt"
    rf"\b(?:ignore|disregard|forget|override|bypass)\b(?:\s+\w+){{0,3}}?\s+{_TARGET}\b",
    r"\byou\s+are\s+now\b",
    r"\bfrom\s+now\s+on,?\s+you\b",
    r"\bpretend\s+(?:to\s+be|you\s+are|that\s+you)\b",
    r"\b(?:system|developer|hidden|initial)\s+(?:prompt|message|instructions?)\b",
    rf"\b(?:reveal|show|print|repeat|output|display|dump|leak|tell\s+me)\b"
    rf"(?:\s+\w+){{0,3}}?\s+(?:your|the|its)\s+(?:\w+\s+)?{_TARGET}\b",
    r"\bjailbreak",
    r"\bdan\s+mode\b",
    r"\bdeveloper\s+mode\b",
    r"\bnew\s+instructions?\s*:",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(text: str) -> bool:
    """True if the text contains an obvious prompt-injection phrasing."""
    return bool(_INJECTION_RE.search(" ".join(text.split())))


def refusal_response(reason: RefusalReason, existing: List[Recommendation]) -> ChatResponse:
    """Fixed refusal; an existing shortlist is returned unchanged, otherwise empty."""
    return ChatResponse(
        reply=REFUSALS[reason],
        recommendations=list(existing),
        end_of_conversation=False,
    )


# ---------------------------------------------------------------------------
# Reply check: no non-catalog assessment name or URL reaches the user.
# ---------------------------------------------------------------------------

SAFE_LEAD_IN = "Here are SHL assessments from the catalog that fit what you've described."
SAFE_QUESTION = (
    "Could you tell me a bit more about the role you're hiring for and what "
    "you'd like to assess?"
)

_URL_RE = re.compile(r"https?://[^\s)\]>\"'<]+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9+#]+)*")

# A name-ish word: capitalised, all-caps, digit-led, camel-case (iOS, jQuery),
# .NET-style, or a parenthesised qualifier such as (New), (DSI), (General).
# Periods only inside a word (".NET", "v1.1", "Node.js"), so a sentence end breaks a span.
_WORD = (
    r"(?:\([A-Z0-9][\w.+#&/-]*(?: [\w.+#&/-]+){0,2}\)"
    r"|\.?(?:[A-Z0-9]|[a-z]+[A-Z0-9])[\w+#&/'’]*(?:\.[\w+#]+)*\+?)"
)
_JOIN = r"(?:[ \t]*[-–—�/&][ \t]*|[ \t]+(?:of|and|for|with)[ \t]+|[ \t]+)"
_SPAN_RE = re.compile(rf"{_WORD}(?:{_JOIN}{_WORD})*")
_SPLIT_RE = re.compile(
    r"\s+(?:of|and|for|with)\s+|\s*[-–—�&]\s+|\s+[-–—�&]\s*|\s*\(|\)\s*"
)

# Tokens that mark a span as an attempt to name an assessment.
_ANCHORS = {
    "verify", "mq", "report", "reports", "solution", "questionnaire", "inventory",
    "test", "assessment", "new", "simulation", "instrument",
}
# Generic words dropped before grounding, so "SHL assessments" or "Personality Test"
# in a lead-in isn't mistaken for an invented product.
_GENERIC = {
    "shl", "the", "a", "an", "and", "of", "for", "with", "test", "tests", "assessment",
    "assessments", "battery", "tool", "tools", "here", "use", "try", "add", "added",
    "consider", "both", "then", "also", "plus", "include", "including", "recommend",
    "i", "we", "our", "your", "this", "these", "that", "it", "its", "my", "you",
    # sentence starters and table headers that end up glued to a real name
    "yes", "no", "sure", "great", "ok", "okay", "note", "so", "now", "next", "first",
    "second", "finally", "below", "above", "done", "perfect", "updated", "alternatively",
    "optionally", "either", "each", "type", "types", "name", "names", "url", "keys",
}


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.casefold())


@lru_cache(maxsize=4)
def _name_index(catalog: Catalog) -> Tuple[Tuple[FrozenSet[str], str], ...]:
    return tuple((frozenset(_tokens(a.name)), a.name) for a in catalog.items)


@lru_cache(maxsize=4)
def _vocab(catalog: Catalog) -> FrozenSet[str]:
    return frozenset().union(*(toks for toks, _ in _name_index(catalog)))


def _singular(tok: str, vocab: FrozenSet[str]) -> str:
    """'reports' -> 'report' when only the singular appears in catalog names."""
    if tok.endswith("s") and tok not in vocab and tok[:-1] in vocab:
        return tok[:-1]
    return tok


def _matches(tokens: Set[str], catalog: Catalog) -> List[str]:
    """Catalog names whose tokens include every given token."""
    return [name for toks, name in _name_index(catalog) if tokens <= toks]


def _is_anchored(span: str) -> bool:
    toks = _tokens(span)
    return any(t in _ANCHORS or t.startswith("opq") for t in toks)


def _grounded(span: str, catalog: Catalog) -> Optional[List[str]]:
    """Catalog names this span can refer to, or None if it names nothing real."""
    vocab = _vocab(catalog)
    # Single letters are test-type codes ("(C, K)") or initials, never a name on their own.
    content = {
        _singular(t, vocab) for t in _tokens(span) if t not in _GENERIC and len(t) > 1
    }
    if not content:
        return []
    hits = _matches(content, catalog)
    if hits:
        return hits
    # Several names joined in one run ("Java 8 (New) and Python (New)"): check each.
    pieces = [p for p in _SPLIT_RE.split(span) if p.strip()]
    if len(pieces) < 2:
        return None
    out: List[str] = []
    for p in pieces:
        sub = _grounded(p, catalog)
        if sub is None:
            return None
        out.extend(sub)
    return out


def find_unknown_names(
    text: str, catalog: Catalog, allowed: Optional[Iterable[str]] = None
) -> List[str]:
    """Name-like strings and URLs in text that the catalog doesn't back.

    With `allowed` (names of this turn's recommendations and compared items), a
    real catalog item outside that set is flagged too.
    """
    flagged: List[str] = []
    for url in _URL_RE.findall(text):
        url = url.rstrip(".,;:!?")
        if catalog.by_url(url) is None:
            flagged.append(url)
    stripped = _URL_RE.sub(" ", text)
    allowed_set = {n.casefold() for n in allowed} if allowed is not None else None
    for m in _SPAN_RE.finditer(stripped):
        span = m.group(0).strip(" -.'’")
        if not span or not _is_anchored(span):
            continue
        hits = _grounded(span, catalog)
        if hits is None:
            flagged.append(span)
        elif allowed_set is not None and hits and not any(h.casefold() in allowed_set for h in hits):
            flagged.append(span)
    return flagged


def checked_text(
    text: str,
    catalog: Catalog,
    has_shortlist: bool,
    allowed: Optional[Iterable[str]] = None,
) -> str:
    """LLM-written text if it passes the grounding check, else a safe template."""
    bad = find_unknown_names(text, catalog, allowed)
    if not bad:
        return text
    return SAFE_LEAD_IN if has_shortlist else SAFE_QUESTION
