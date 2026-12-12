"""Contract tests: run without any LLM (dummy key, unreachable base URL)."""

import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")

from fastapi.testclient import TestClient  # noqa: E402

from app.agent import ground_recommendations  # noqa: E402
from app.catalog import get_catalog  # noqa: E402
from app.catalog import test_type_for as type_codes  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)
RESPONSE_KEYS = {"reply", "recommendations", "end_of_conversation"}


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_chat_get_not_allowed():
    assert client.get("/chat").status_code == 405


def test_chat_malformed_rejected():
    assert client.post("/chat", content=b'{"messages": [ not json',
                       headers={"Content-Type": "application/json"}).status_code == 422
    assert client.post("/chat", json={}).status_code == 422
    assert client.post("/chat", json={"messages": "hello"}).status_code == 422
    assert client.post("/chat", json={"messages": []}).status_code == 422
    assert client.post("/chat", json={"messages": [{"role": "system", "content": "x"}]}).status_code == 422


def test_chat_response_shape():
    r = client.post("/chat", json={"messages": [{"role": "user", "content": "I need an assessment"}]})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == RESPONSE_KEYS
    assert isinstance(body["reply"], str)
    assert isinstance(body["recommendations"], list)
    assert isinstance(body["end_of_conversation"], bool)


def test_catalog_loads_and_codes():
    cat = get_catalog()
    assert len(cat) > 300
    assert all(a.url.startswith("https://") for a in cat.items)
    assert type_codes(["Competencies", "Knowledge & Skills"]) == "C, K"
    assert type_codes(["Unknown"]) == ""


def test_grounding_drops_hallucinations():
    cat = get_catalog()
    real = cat.items[0]
    recs = ground_recommendations(cat, [
        {"name": "Totally Made Up Test", "url": "https://example.com/fake"},
        {"name": real.name.upper(), "url": ""},   # name match, case-insensitive
        {"name": "", "url": real.url},              # duplicate by url
    ])
    assert [r.url for r in recs] == [real.url]
    assert recs[0].test_type == real.test_type
