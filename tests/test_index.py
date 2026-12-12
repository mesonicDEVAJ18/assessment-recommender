"""The committed Chroma index (CONTRACT.md section 5, Option A). Reads local files only."""

import shutil

import pytest

chromadb = pytest.importorskip("chromadb")
from chromadb.config import Settings  # noqa: E402

from app.catalog import embed_text, get_catalog  # noqa: E402
from app.config import (  # noqa: E402
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    INDEX_COLLECTION,
    INDEX_DIR,
)


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    # Open a copy so the test never touches the committed files.
    path = tmp_path_factory.mktemp("index") / "index"
    shutil.copytree(INDEX_DIR, path)
    client = chromadb.PersistentClient(path=str(path), settings=Settings(anonymized_telemetry=False))
    return client.get_collection(INDEX_COLLECTION)


def test_index_size_under_limit():
    size = sum(f.stat().st_size for f in INDEX_DIR.rglob("*") if f.is_file())
    assert (INDEX_DIR / "chroma.sqlite3").is_file()
    assert any(p.is_dir() for p in INDEX_DIR.iterdir()), "segment sub-folder missing"
    assert size <= 50e6


def test_metadata_records_model_and_dimensions(collection):
    assert collection.metadata["embedding_model"] == EMBEDDING_MODEL
    assert collection.metadata["embedding_dimensions"] == EMBEDDING_DIMENSIONS


def test_index_matches_catalog(collection):
    items = get_catalog().items
    got = collection.get(include=["documents", "embeddings"])
    assert collection.count() == len(items) == 377
    docs = dict(zip(got["ids"], got["documents"]))
    assert docs == {a.entity_id: embed_text(a) for a in items}
    assert all(len(v) == EMBEDDING_DIMENSIONS for v in got["embeddings"])
