"""Token usage log line per LLM call (spend against the 5 USD budget). LLM faked."""

import logging
import re

from app.catalog import get_catalog
from app.llm import understand_turn, usage_fields
from app.schemas import Message
from tests.fakes import use_fake

CATALOG = get_catalog()
MSGS = [Message(role="user", content="Hiring a Java developer")]


def _lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("llm_call ")]


def test_success_logs_tokens_and_cost(monkeypatch, caplog):
    use_fake(monkeypatch, content={"a": "clarify", "q": "Which level?"},
             headers={"x-litellm-response-cost": "0.00042"})
    with caplog.at_level(logging.INFO, logger="app.llm"):
        understand_turn(MSGS, CATALOG.items[:3], CATALOG)
    (line,) = _lines(caplog)
    assert "ok=true" in line and "model=claude-haiku-5.5" in line
    assert "prompt_tokens=1200" in line and "completion_tokens=80" in line
    assert "cached_tokens=1000" in line and "cost_usd=0.00042" in line
    assert re.search(r"seconds=\d+\.\d\d", line)


def test_failure_is_logged_too(monkeypatch, caplog):
    use_fake(monkeypatch, exc=TimeoutError())
    with caplog.at_level(logging.INFO, logger="app.llm"):
        assert understand_turn(MSGS, CATALOG.items[:3], CATALOG) is None
    (line,) = _lines(caplog)
    assert "ok=false" in line and "prompt_tokens=None" in line


def test_bad_json_still_logs_the_tokens_spent(monkeypatch, caplog):
    use_fake(monkeypatch, content="not json")
    with caplog.at_level(logging.INFO, logger="app.llm"):
        understand_turn(MSGS, CATALOG.items[:3], CATALOG)
    (line,) = _lines(caplog)
    assert "ok=false" in line and "prompt_tokens=1200" in line


def test_missing_usage_and_headers_do_not_raise(monkeypatch, caplog):
    use_fake(monkeypatch, content={"a": "clarify"}, usage=None)
    with caplog.at_level(logging.INFO, logger="app.llm"):
        assert understand_turn(MSGS, CATALOG.items[:3], CATALOG) is not None
    (line,) = _lines(caplog)
    assert "prompt_tokens=None" in line and "cost_usd=None" in line


def test_usage_fields_handles_nothing():
    assert usage_fields(None, None) == {
        "prompt_tokens": None, "completion_tokens": None, "cached_tokens": None, "cost_usd": None}
    assert usage_fields(None, type("R", (), {"headers": {"x-litellm-response-cost": "abc"}})())["cost_usd"] is None
