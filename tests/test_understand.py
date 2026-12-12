"""The one Haiku call: request shape, parsing, validation, failure handling. LLM faked."""

import httpx
import openai
import pytest

from app import llm
from app.catalog import get_catalog
from app.config import CHAT_MODEL, LLM_MAX_TOKENS, LLM_TIMEOUT_S
from app.llm import parse_json_object, understand_turn
from app.prompts import SYSTEM_PROMPT
from app.schemas import Message
from tests.fakes import use_fake

CATALOG = get_catalog()
CANDS = CATALOG.items[:5]
MSGS = [Message(role="user", content="Hiring a Java developer, mid-level, Spring and SQL.")]


def test_client_has_short_timeout_and_no_retries():
    client = llm.get_client()  # conftest swaps OpenAI for a recorder
    assert client.kwargs["timeout"] == LLM_TIMEOUT_S == 6.0
    assert client.kwargs["max_retries"] == 0


def test_request_shape(monkeypatch):
    fake = use_fake(monkeypatch, content={"a": "recommend", "picks": ["c2"]})
    understand_turn(MSGS, CANDS, CATALOG)
    (call,) = fake.completions.calls
    assert call["model"] == CHAT_MODEL
    assert call["max_tokens"] == LLM_MAX_TOKENS and call["temperature"] == 0
    assert call["response_format"] == {"type": "json_object"}
    system, user = call["messages"]
    assert system["content"] == SYSTEM_PROMPT
    assert "<user>Hiring a Java developer" in user["content"]
    assert f"c1 | {CANDS[0].name}" in user["content"]
    assert "reply 1 of at most 8" in user["content"]


def test_picks_map_to_catalog_items_and_unknown_ids_drop(monkeypatch):
    use_fake(monkeypatch, content={"a": "recommend", "picks": ["c3", "c99", "C1", "c3", "url"]})
    turn = understand_turn(MSGS, CANDS, CATALOG)
    assert turn.understanding.action == "recommend"
    assert turn.picks == [CANDS[2], CANDS[0]]


def test_json_wrapped_in_prose_or_fences_still_parses(monkeypatch):
    use_fake(monkeypatch, content='Sure!\n```json\n{"a": "clarify", "q": "Backend or full-stack?"}\n```')
    turn = understand_turn(MSGS, CANDS, CATALOG)
    assert turn.understanding.question == "Backend or full-stack?"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"exc": openai.APITimeoutError(request=httpx.Request("POST", "http://x"))},
        {"exc": openai.APIConnectionError(request=httpx.Request("POST", "http://x"))},
        {"content": "not json at all"},
        {"content": '{"a": "dance"}'},
        {"content": "[1, 2]"},
        {"content": None},
        {"content": {"a": "recommend"}, "no_choices": True},
    ],
    ids=["timeout", "connection", "bad-json", "bad-action", "not-object", "empty", "no-choices"],
)
def test_any_failure_returns_none(monkeypatch, kwargs):
    use_fake(monkeypatch, **kwargs)
    assert understand_turn(MSGS, CANDS, CATALOG) is None


def test_offline_default_returns_none():
    assert understand_turn(MSGS, CANDS, CATALOG) is None  # conftest client raises


def test_parse_json_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('text {"a": {"b": 2}} more') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        parse_json_object("no braces")
