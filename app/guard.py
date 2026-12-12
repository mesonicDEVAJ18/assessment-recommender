"""Scope guard: local injection patterns and fixed refusal replies (spec section 09).

The pattern guard runs before any LLM call, so obvious prompt injection is refused
at once without spending credit. Every refusal reason has exactly one fixed reply,
so no prompt can talk the agent into a half-answer.
"""

from __future__ import annotations

import re
from typing import Dict, List, Literal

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
