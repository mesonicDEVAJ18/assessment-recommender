"""Agent turn flow with a faked LLM and the real BM25 searcher (no embeddings, no network)."""

import time

import httpx
import openai
import pytest

from app.agent import (
    CLOSING_LINE,
    Agent,
    filters_from,
    is_vague,
    render_shortlist,
    resolve_names,
)
from app.catalog import get_catalog
from app.guard import REFUSALS, SAFE_LEAD_IN, SAFE_QUESTION
from app.prompts import TurnUnderstanding
from app.schemas import ChatResponse, Message, Recommendation
from app.search import Searcher
from tests.fakes import use_fake

CATALOG = get_catalog()
SEARCHER = Searcher(CATALOG)  # BM25 only: no embedder, no vector index
OPQ = CATALOG.by_name("Occupational Personality Questionnaire OPQ32r")
JAVA8 = CATALOG.by_name("Java 8 (New)")
SPRING = CATALOG.by_name("Spring (New)")
SQL = CATALOG.by_name("SQL (New)")
REST = CATALOG.by_name("RESTful Web Services (New)")
URLS = {a.url for a in CATALOG.items}

SPECIFIC = "Hiring a mid-level backend Java developer. Needs Java 8, Spring and SQL."
VAGUE = "I need an assessment"


def agent():
    return Agent(CATALOG, searcher=SEARCHER)


def user(t):
    return Message(role="user", content=t)


def bot(t):
    return Message(role="assistant", content=t)


def shortlist_reply(items):
    recs = [Recommendation(name=a.name, url=a.url, test_type=a.test_type) for a in items]
    return bot("Here you go.\n\n" + render_shortlist(recs))


def assert_valid(r: ChatResponse):
    ChatResponse.model_validate(r.model_dump())
    assert 0 <= len(r.recommendations) <= 10
    for rec in r.recommendations:
        item = CATALOG.by_url(rec.url)
        assert item is not None and rec.name == item.name and rec.test_type == item.test_type
    assert r.end_of_conversation is False


def names(r):
    return [x.name for x in r.recommendations]


# --- LLM answers --------------------------------------------------------------


def test_recommend_puts_named_skills_first_then_fills_five(monkeypatch):
    use_fake(monkeypatch, content={"a": "recommend", "sk": ["Java 8", "Spring", "SQL"],
                                   "picks": ["c1", "c99"], "lead": "Here's a battery for a mid-level Java developer."})
    r = agent().respond([user(SPECIFIC)])
    assert_valid(r)
    assert names(r)[:3] == [JAVA8.name, SPRING.name, SQL.name]
    assert len(r.recommendations) >= 5
    assert r.reply.startswith("Here's a battery for a mid-level Java developer.")
    assert CLOSING_LINE in r.reply


def test_clarify_returns_question_and_no_recommendations(monkeypatch):
    use_fake(monkeypatch, content={"a": "clarify", "q": "Who is this assessment for?"})
    r = agent().respond([user(VAGUE)])
    assert_valid(r)
    assert r.reply == "Who is this assessment for?" and r.recommendations == []


@pytest.mark.parametrize("why,key", [("legal", "legal"), ("hiring_advice", "hiring_advice"), (None, "off_topic")])
def test_refuse_uses_fixed_reply(monkeypatch, why, key):
    use_fake(monkeypatch, content={"a": "refuse", "why": why})
    r = agent().respond([user("What's the weather like?")])
    assert_valid(r)
    assert r.reply == REFUSALS[key] and r.recommendations == []


def test_refuse_keeps_existing_shortlist_unchanged(monkeypatch):
    use_fake(monkeypatch, content={"a": "refuse", "why": "legal"})
    history = [user(SPECIFIC), shortlist_reply([JAVA8, SPRING, SQL]), user("Is this legal in California?")]
    r = agent().respond(history)
    assert names(r) == [JAVA8.name, SPRING.name, SQL.name]


def test_refine_removes_item_and_keeps_order(monkeypatch):
    use_fake(monkeypatch, content={"a": "refine", "rm": ["REST"], "lead": "Removed the REST test."})
    history = [user(SPECIFIC), shortlist_reply([JAVA8, REST, SPRING, SQL, OPQ]), user("Drop REST please")]
    r = agent().respond(history)
    assert_valid(r)
    assert REST.name not in names(r)
    assert names(r)[:4] == [JAVA8.name, SPRING.name, SQL.name, OPQ.name]


def test_refine_add_by_alias(monkeypatch):
    use_fake(monkeypatch, content={"a": "refine", "add": ["OPQ"]})
    history = [user(SPECIFIC), shortlist_reply([JAVA8, SPRING, SQL]), user("Add the OPQ")]
    r = agent().respond(history)
    assert OPQ.name in names(r)
    assert names(r)[:3] == [JAVA8.name, SPRING.name, SQL.name]


def test_avoided_types_never_appear_even_if_picked(monkeypatch):
    use_fake(monkeypatch, content={"a": "recommend", "avoid": ["P"], "add": ["OPQ"],
                                   "picks": ["c1", "c2", "c3", "c4", "c5", "c6"]})
    r = agent().respond([user("Sales manager role, personality and reasoning, no personality tests")])
    assert_valid(r)
    # an explicit add overrides a type ban; nothing else of type P gets in
    assert all("P" not in x.test_type.split(", ") or x.name == OPQ.name for x in r.recommendations)


def test_compare_with_existing_list_returns_it_unchanged(monkeypatch):
    use_fake(monkeypatch, content={"a": "compare", "cmp": ["OPQ", "Java 8"], "lead": "OPQ32r measures behaviour."})
    history = [user(SPECIFIC), shortlist_reply([JAVA8, SPRING, OPQ]), user("How does OPQ differ from Java 8?")]
    r = agent().respond(history)
    assert names(r) == [JAVA8.name, SPRING.name, OPQ.name]


def test_invented_name_in_lead_is_replaced(monkeypatch):
    use_fake(monkeypatch, content={"a": "recommend", "sk": ["Java 8"], "lead": "Try the Rust Mastery Test (New)."})
    r = agent().respond([user(SPECIFIC)])
    assert "Rust Mastery" not in r.reply
    assert r.reply.startswith(SAFE_LEAD_IN)


# --- LLM fails: search-only fallback ------------------------------------------


FAILURES = [
    {"exc": openai.APITimeoutError(request=httpx.Request("POST", "http://x"))},
    {"content": "not json"},
    {"content": '{"a": "dance"}'},
    {"content": {"a": "recommend"}, "no_choices": True},
]


@pytest.mark.parametrize("kwargs", FAILURES, ids=["timeout", "bad-json", "bad-action", "no-choices"])
def test_failures_still_answer_fast_and_valid(monkeypatch, kwargs):
    use_fake(monkeypatch, **kwargs)
    for history in ([user(VAGUE)], [user(SPECIFIC)]):
        t = time.perf_counter()
        r = agent().respond(history)
        assert time.perf_counter() - t < 1.0
        assert_valid(r)


def test_vague_first_message_with_llm_down_asks_question():
    r = agent().respond([user(VAGUE)])  # conftest: every LLM call fails
    assert r.reply == SAFE_QUESTION and r.recommendations == []


def test_specific_message_with_llm_down_gets_catalog_shortlist():
    r = agent().respond([user(SPECIFIC)])
    assert_valid(r)
    assert len(r.recommendations) >= 5
    assert all(x.url in URLS for x in r.recommendations)


def test_llm_down_keeps_existing_shortlist():
    history = [user(SPECIFIC), shortlist_reply([JAVA8, SPRING]), user("Add a personality test")]
    r = agent().respond(history)
    assert names(r) == [JAVA8.name, SPRING.name]


def test_no_items_fit_returns_question_not_empty_list_claim(monkeypatch):
    use_fake(monkeypatch, content={"a": "recommend", "avoid": list("ABCDEKPS")})
    r = agent().respond([user(SPECIFIC)])
    assert_valid(r)
    assert r.recommendations == [] and r.reply.endswith("?")


# --- helpers ------------------------------------------------------------------


def test_resolve_names():
    assert resolve_names(["OPQ"], CATALOG) == [OPQ]
    assert resolve_names(["Spring (New)"], CATALOG) == [SPRING]
    assert resolve_names(["REST"], CATALOG, [JAVA8, REST]) == [REST]
    assert {a.name for a in resolve_names(["Excel"], CATALOG)} == {
        "MS Excel (New)", "Microsoft Excel 365 (New)", "Microsoft Excel 365 - Essentials (New)"}
    assert resolve_names(["Java"], CATALOG) == []  # ambiguous catalog-wide
    assert resolve_names(["Totally Unknown Product"], CATALOG) == []


def test_filters_from_understanding():
    u = TurnUnderstanding.model_validate({"a": "refine", "avoid": ["P"], "lang": "Spanish",
                                          "max_min": 20, "rm": ["REST"], "add": ["OPQ"]})
    f = filters_from(u, CATALOG, [JAVA8, REST])
    assert f.avoid_types == {"P"} and f.language == "Spanish" and f.max_minutes == 20
    assert f.removed_urls == {REST.url} and f.keep_urls == {OPQ.url}


def test_is_vague():
    assert is_vague([user(VAGUE)], CATALOG)
    assert not is_vague([user(SPECIFIC)], CATALOG)
    assert not is_vague([user("Hiring a Java developer")], CATALOG)
    assert not is_vague([user(VAGUE), bot("Who is it for?"), user("sales")], CATALOG)
