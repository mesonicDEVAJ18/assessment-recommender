"""Catalog loading and lookup.

The catalog is the single source of truth: every recommendation returned by the
API must resolve to an item here (CONTRACT.md: url must be a catalog `link`).
"""

from __future__ import annotations

import json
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
        return self.by_url(url) or self.by_name(name)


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
