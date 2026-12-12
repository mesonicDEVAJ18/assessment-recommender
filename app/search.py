"""Catalog search: embeddings + BM25, merged with reciprocal rank fusion (spec section 05).

Turns the user's messages into about 20 real catalog candidates before the LLM sees
anything. Everything returned is an `Assessment` from the catalog, never free text.

- Embeddings (meaning): one query embedding per request against the committed Chroma
  index. A 2 s timeout with no retry; on any failure search runs on BM25 alone.
- BM25 (exact words): local, no API. Catches product names and versions that
  embeddings blur ("Java 8" vs "JavaScript", "OPQ", "G+", "Excel").
- Aliases: short names people use ("GSA", "OPQ") put their item first in the BM25 list.
- Merge: RRF, so anything either method ranks highly makes the cut.

Nothing here runs at import or startup; the index is opened on first use.
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

from app.catalog import Assessment, Catalog, find_aliases, get_catalog
from app.config import (
    CANDIDATE_K,
    EMBED_QUERY_MAX_CHARS,
    INDEX_COLLECTION,
    INDEX_DIR,
    RRF_K,
)

log = logging.getLogger(__name__)

POOL = 50  # how deep each method's list goes before fusion
RECENCY_DECAY = 0.7  # BM25 weight per older user message (newest = 1.0)

_TOKEN = re.compile(r"\.?[a-z0-9][a-z0-9+#]*(?:\.[a-z0-9]+)*")
_STOPWORDS = frozenset(
    """a an and are as at be but by can do does for from has have i if in into is it its
    me my need needs of on or our so that the their them they this to us was we were
    what which who will with would you your""".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens that keep `+`, `#` and inner dots: g+, c#, c++, .net, node.js."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS]


class BM25Index:
    """Okapi BM25 over name (counted twice), test-type keys and description."""

    def __init__(self, items: Sequence[Assessment], k1: float = 1.5, b: float = 0.75):
        self.items = list(items)
        self.k1, self.b = k1, b
        docs = [tokenize(f"{a.name} {a.name} {' '.join(a.keys)} {a.description}") for a in self.items]
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg_len = sum(self.len) / max(len(docs), 1)
        df: Counter = Counter()
        for d in docs:
            df.update(set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: str) -> List[float]:
        terms = [t for t in tokenize(query) if t in self.idf]
        out = [0.0] * len(self.items)
        if not terms:
            return out
        qtf = Counter(terms)
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg_len)
            s = 0.0
            for t, qn in qtf.items():
                f = tf.get(t)
                if f:
                    s += qn * self.idf[t] * f * (self.k1 + 1) / (f + norm)
            out[i] = s
        return out

    def rank(self, query: str, n: int = POOL) -> List[Assessment]:
        return self.rank_weighted([(query, 1.0)], n)

    def rank_weighted(self, parts: Sequence[tuple[str, float]], n: int = POOL) -> List[Assessment]:
        total = [0.0] * len(self.items)
        for text, w in parts:
            for i, s in enumerate(self.scores(text)):
                total[i] += w * s
        order = sorted((i for i, s in enumerate(total) if s > 0), key=lambda i: -total[i])
        return [self.items[i] for i in order[:n]]


class VectorIndex:
    """The committed Chroma collection, opened from a temp copy so runtime never writes to it."""

    def __init__(self, path: Path = INDEX_DIR, collection: str = INDEX_COLLECTION):
        import chromadb
        from chromadb.config import Settings

        self._tmp = tempfile.mkdtemp(prefix="shl-index-")
        copy = Path(self._tmp) / "index"
        shutil.copytree(path, copy)
        client = chromadb.PersistentClient(path=str(copy), settings=Settings(anonymized_telemetry=False))
        self.collection = client.get_collection(collection)

    def count(self) -> int:
        return self.collection.count()

    def query(self, vector: List[float], n: int = POOL) -> List[str]:
        """Entity ids, nearest first."""
        res = self.collection.query(query_embeddings=[vector], n_results=n, include=["distances"])
        return list(res["ids"][0])


def rrf(lists: Sequence[Sequence[str]], k: int = RRF_K) -> Dict[str, float]:
    """Reciprocal rank fusion: each list adds 1 / (k + rank), rank starting at 1."""
    scores: Dict[str, float] = {}
    for lst in lists:
        for rank, key in enumerate(lst, start=1):
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
    return scores


def build_query(user_texts: Sequence[str]) -> tuple[str, List[tuple[str, float]]]:
    """From the user's messages (oldest first): the embedding text and weighted BM25 parts.

    Newest first, so the embedding text keeps the latest message when it is cut to
    EMBED_QUERY_MAX_CHARS, and BM25 weights older messages down by RECENCY_DECAY.
    """
    newest_first = [t.strip() for t in reversed(user_texts) if t and t.strip()]
    embed = "\n".join(newest_first)[:EMBED_QUERY_MAX_CHARS]
    parts = [(t, RECENCY_DECAY**age) for age, t in enumerate(newest_first)]
    return embed, parts


@dataclass
class SearchFilters:
    """Hard limits from the conversation, applied to catalog fields (not embeddings).

    avoid_types: letter codes the user ruled out ("no personality" -> {"P"}).
    language: required language, matched as a substring ("Spanish" -> "Latin American Spanish").
    max_minutes: longest acceptable duration.
    removed_urls: items the user dropped; banned for the rest of the conversation.
    keep_urls: items the user explicitly added; exempt from the type ban.
    Items with no languages or no parseable duration are kept: missing data is not a "no".
    """

    avoid_types: Set[str] = field(default_factory=set)
    language: Optional[str] = None
    max_minutes: Optional[int] = None
    removed_urls: Set[str] = field(default_factory=set)
    keep_urls: Set[str] = field(default_factory=set)

    def allows(self, a: Assessment) -> bool:
        if a.url in self.removed_urls:
            return False
        if a.url in self.keep_urls:
            return True
        if self.avoid_types and set(_codes(a)) & {t.upper() for t in self.avoid_types}:
            return False
        if self.language and a.languages:
            want = self.language.strip().casefold()
            if not any(want in lang.casefold() for lang in a.languages):
                return False
        if self.max_minutes is not None:
            minutes = duration_minutes(a.duration)
            if minutes is not None and minutes > self.max_minutes:
                return False
        return True


def _codes(a: Assessment) -> List[str]:
    return [c.strip() for c in a.test_type.split(",") if c.strip()]


def duration_minutes(duration: str) -> Optional[int]:
    """'10 minutes' -> 10; '', 'Untimed', 'Variable', 'TBC', '-' -> None."""
    m = re.search(r"\d+", duration or "")
    return int(m.group()) if m else None


@dataclass(frozen=True)
class Candidate:
    item: Assessment
    score: float
    bm25_rank: Optional[int] = None  # 1-based, None if not in that list
    vector_rank: Optional[int] = None


class Searcher:
    def __init__(
        self,
        catalog: Catalog,
        embed: Optional[Callable[[str], Optional[List[float]]]] = None,
        vector_index_factory: Optional[Callable[[], VectorIndex]] = None,
    ):
        self.catalog = catalog
        self.bm25 = BM25Index(catalog.items)
        self._by_id: Dict[str, Assessment] = {a.entity_id: a for a in catalog.items}
        self._embed = embed
        self._vector_factory = vector_index_factory
        self._vector: Optional[VectorIndex] = None
        self._vector_failed = False
        self._lock = threading.Lock()

    def vector_index(self) -> Optional[VectorIndex]:
        if self._vector is None and not self._vector_failed and self._vector_factory:
            with self._lock:
                if self._vector is None and not self._vector_failed:
                    try:
                        self._vector = self._vector_factory()
                    except Exception as exc:
                        log.warning("vector index unavailable, BM25 only: %s", exc)
                        self._vector_failed = True
        return self._vector

    def _vector_ids(self, text: str) -> List[str]:
        if not self._embed or not text:
            return []
        index = self.vector_index()
        if index is None:
            return []
        vec = self._embed(text)
        if vec is None:
            return []
        try:
            return [i for i in index.query(vec, POOL) if i in self._by_id]
        except Exception as exc:
            log.warning("vector query failed, BM25 only: %s", exc)
            return []

    def _bm25_ids(self, parts: Sequence[tuple[str, float]], alias_text: str) -> List[str]:
        ids = [a.entity_id for a in self.bm25.rank_weighted(parts, POOL)]
        aliased = [a.entity_id for a in find_aliases(alias_text, self.catalog)]
        return aliased + [i for i in ids if i not in aliased]

    def search(
        self,
        user_texts: Sequence[str],
        filters: Optional[SearchFilters] = None,
        k: int = CANDIDATE_K,
    ) -> List[Candidate]:
        """About k candidates for the conversation, best first. Never raises on embedding failure.

        Filters run on the whole fused list before it is cut to k, so a ban never
        leaves the pool short while allowed items remain.
        """
        embed_text, parts = build_query(user_texts)
        if not parts:
            return []
        bm25_ids = self._bm25_ids(parts, " ".join(t for t, _ in parts))
        vec_ids = self._vector_ids(embed_text)
        fused = rrf([bm25_ids, vec_ids])
        b_rank = {i: r for r, i in enumerate(bm25_ids, start=1)}
        v_rank = {i: r for r, i in enumerate(vec_ids, start=1)}
        order = sorted(fused, key=lambda i: (-fused[i], b_rank.get(i, 10**6)))
        if filters is not None:
            order = [i for i in order if filters.allows(self._by_id[i])]
        return [
            Candidate(self._by_id[i], fused[i], b_rank.get(i), v_rank.get(i)) for i in order[:k]
        ]

    def skill_matches(
        self, skill: str, filters: Optional[SearchFilters] = None, n: int = 3
    ) -> List[Assessment]:
        """Second BM25 pass for one named skill, so each skill gets its best matching test."""
        items = [self._by_id[i] for i in self._bm25_ids([(skill, 1.0)], skill)]
        if filters is not None:
            items = [a for a in items if filters.allows(a)]
        return items[:n]


@lru_cache(maxsize=1)
def get_searcher() -> Searcher:
    from app.llm import embed_query

    return Searcher(get_catalog(), embed=embed_query, vector_index_factory=VectorIndex)
