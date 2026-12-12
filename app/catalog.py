"""Catalog loading and lookup.

The catalog is the single source of truth: every recommendation returned by the
API must resolve to an item here (CONTRACT.md: url must be a catalog `link`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from app.config import CATALOG_PATH

# CONTRACT.md section 4: test type codes derived from catalog `keys`.
KEY_TO_CODE: Dict[str, str] = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}


def test_type_for(keys: List[str]) -> str:
    """Comma-separated letter codes in catalog-key order, e.g. "C, K"."""
    codes: List[str] = []
    for key in keys:
        code = KEY_TO_CODE.get(key)
        if code and code not in codes:
            codes.append(code)
    return ", ".join(codes)


@dataclass(frozen=True)
class Assessment:
    entity_id: str
    name: str
    url: str
    description: str
    keys: List[str]
    test_type: str
    job_levels: List[str] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    duration: str = ""
    remote: str = ""
    adaptive: str = ""


class Catalog:
    def __init__(self, items: List[Assessment]):
        self.items = items
        self._by_url: Dict[str, Assessment] = {a.url: a for a in items}
        self._by_name: Dict[str, Assessment] = {a.name.casefold(): a for a in items}

    def __len__(self) -> int:
        return len(self.items)

    def by_url(self, url: str) -> Optional[Assessment]:
        return self._by_url.get(url)

    def by_name(self, name: str) -> Optional[Assessment]:
        return self._by_name.get(name.strip().casefold())

    def resolve(self, name: str = "", url: str = "") -> Optional[Assessment]:
        """Map an LLM-produced (name, url) back to a real catalog item, or None."""
        found = self.by_url(url) or self.by_name(name)
        if found is None and name:
            target = ALIASES.get(name.strip().casefold())
            found = self.by_name(target) if target else None
        return found


# Short names people use for one specific item (spec section 05). "OPQ" matches 20+
# items but people mean the questionnaire; "G+" breaks apart in tokenisers; "GSA"
# appears nowhere in the catalog. tests/test_search.py checks every target exists.
ALIASES: Dict[str, str] = {
    "opq": "Occupational Personality Questionnaire OPQ32r",
    "opq32": "Occupational Personality Questionnaire OPQ32r",
    "opq32r": "Occupational Personality Questionnaire OPQ32r",
    "gsa": "Global Skills Assessment",
    "g+": "SHL Verify Interactive G+",
    "verify g+": "SHL Verify Interactive G+",
    "verify interactive g+": "SHL Verify Interactive G+",
    "mq": "Motivation Questionnaire MQM5",
    "mqm5": "Motivation Questionnaire MQM5",
    "dsi": "Dependability and Safety Instrument (DSI)",
    "ucr": "OPQ Universal Competency Report 2.0",
    "ucf report": "OPQ Universal Competency Report 2.0",
    "live coding": "Smart Interview Live Coding",
    "verify numerical": "SHL Verify Interactive – Numerical Reasoning",
    "verify deductive": "SHL Verify Interactive – Deductive Reasoning",
    "verify inductive": "SHL Verify Interactive - Inductive Reasoning",
}

# Longest first, so "verify g+" wins over "g+" in the same text.
_ALIAS_RE = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(re.escape(a) for a in sorted(ALIASES, key=len, reverse=True))
    + r")(?![a-z0-9+])"
)


def find_aliases(text: str, catalog: "Catalog") -> List[Assessment]:
    """Items named by alias in the text, in order of first mention, de-duplicated."""
    out: List[Assessment] = []
    for m in _ALIAS_RE.finditer(text.casefold()):
        item = catalog.by_name(ALIASES[m.group(1)])
        if item is not None and item not in out:
            out.append(item)
    return out


def embed_text(a: Assessment) -> str:
    """The exact text embedded for an item and stored as its Chroma document.

    Name, test-type keys and description only (spec section 05): job levels,
    languages and duration are matched as exact filters instead.
    """
    return f"{a.name}. {', '.join(a.keys)}. {a.description}"


def _parse(raw: dict) -> Assessment:
    keys = list(raw.get("keys") or [])
    return Assessment(
        entity_id=str(raw.get("entity_id", "")),
        name=raw["name"].strip(),
        url=raw["link"].strip(),
        description=(raw.get("description") or "").strip(),
        keys=keys,
        test_type=test_type_for(keys),
        job_levels=list(raw.get("job_levels") or []),
        languages=list(raw.get("languages") or []),
        duration=(raw.get("duration") or "").strip(),
        remote=raw.get("remote") or "",
        adaptive=raw.get("adaptive") or "",
    )


def load_catalog(path: Path = CATALOG_PATH) -> Catalog:
    with open(path, encoding="utf-8") as f:
        raw_items = json.load(f)
    items = [_parse(r) for r in raw_items if r.get("name") and r.get("link")]
    return Catalog(items)


@lru_cache(maxsize=1)
def get_catalog() -> Catalog:
    return load_catalog()
