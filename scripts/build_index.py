"""Rebuild the committed Chroma index at index/ from data/shl_product_catalog.json.

CONTRACT.md section 5, Option A. Needs only OPENAI_API_KEY and OPENAI_BASE_URL
(taken from the environment, or from a local .env if they are not set).

    python scripts/build_index.py

Embeds each item's name, test-type keys and description (app.catalog.embed_text)
with text-embedding-3-small and stores that exact text as the record's document.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import chromadb  # noqa: E402
from chromadb.config import Settings  # noqa: E402
from openai import OpenAI  # noqa: E402

from app.catalog import embed_text, load_catalog  # noqa: E402
from app.config import (  # noqa: E402
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_COLLECTION,
    INDEX_DIR,
)

BATCH = 100
MAX_INDEX_MB = 50


def load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def dir_size_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def main() -> None:
    load_env()
    key = os.environ.get("OPENAI_API_KEY")
    base = os.environ.get("OPENAI_BASE_URL")
    if not key or not base:
        sys.exit("OPENAI_API_KEY and OPENAI_BASE_URL must be set (in the environment or .env).")
    client = OpenAI(api_key=key, base_url=base, timeout=60, max_retries=2)

    items = load_catalog().items
    ids = [a.entity_id for a in items]
    if len(set(ids)) != len(ids):
        sys.exit("catalog entity_ids are not unique")
    docs = [embed_text(a) for a in items]

    vectors: list[list[float]] = []
    tokens = 0
    for i in range(0, len(docs), BATCH):
        resp = client.embeddings.create(
            model=EMBEDDING_MODEL, input=docs[i : i + BATCH], dimensions=EMBEDDING_DIMENSIONS
        )
        vectors += [list(d.embedding) for d in sorted(resp.data, key=lambda d: d.index)]
        tokens += getattr(resp.usage, "total_tokens", 0) or 0
    if len(vectors) != len(docs) or any(len(v) != EMBEDDING_DIMENSIONS for v in vectors):
        sys.exit("embedding response has the wrong count or dimensions")

    if INDEX_DIR.exists():
        shutil.rmtree(INDEX_DIR)
    chroma = chromadb.PersistentClient(
        path=str(INDEX_DIR), settings=Settings(anonymized_telemetry=False)
    )
    col = chroma.create_collection(
        name=INDEX_COLLECTION,
        embedding_function=None,
        metadata={
            "embedding_model": EMBEDDING_MODEL,
            "embedding_dimensions": EMBEDDING_DIMENSIONS,
            "hnsw:space": "cosine",
        },
    )
    col.add(
        ids=ids,
        embeddings=vectors,
        documents=docs,
        metadatas=[{"url": a.url, "name": a.name} for a in items],
    )
    count = col.count()
    del col, chroma  # release file handles before measuring

    size = dir_size_mb(INDEX_DIR)
    print(f"indexed {count} items, {tokens} tokens, {size:.1f} MB at {INDEX_DIR}")
    if size > MAX_INDEX_MB:
        sys.exit(f"index is {size:.1f} MB, over the {MAX_INDEX_MB} MB limit")


if __name__ == "__main__":
    main()
