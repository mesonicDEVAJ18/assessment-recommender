"""GET / chat page and its static font. The page must not disturb the contract routes."""

import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

client = TestClient(app)


def test_page_served():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    html = r.text
    assert "Describe the role. Get a grounded shortlist." in html
    assert "MAX_TURNS = 8" in html
    assert 'maxlength="4000"' in html
    assert 'fetch("/chat"' in html
    assert "This works, we're done" in html
    # No server or user text goes through innerHTML.
    assert "innerHTML" not in html
    # No runtime fetches beyond our own origin.
    assert "fonts.googleapis" not in html and "fonts.gstatic" not in html


def test_font_served():
    r = client.get("/static/fonts/Montserrat.woff2")
    assert r.status_code == 200
    assert r.headers["content-type"] == "font/woff2"
    assert r.content[:4] == b"wOF2"


def test_contract_routes_unchanged():
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/chat").status_code == 405
    assert client.get("/static/missing.css").status_code == 404
