"""Reply grounding check (issue #30): no non-catalog name or URL reaches the user."""

import re
from pathlib import Path

import pytest

from app.agent import compose_reply, render_shortlist
from app.catalog import get_catalog
from app.guard import SAFE_LEAD_IN, SAFE_QUESTION, checked_text, find_unknown_names
from app.schemas import Recommendation

CAT = get_catalog()
SAMPLE_DIR = Path(__file__).resolve().parent.parent / "sample_cases"


def _recs(*names):
    out = []
    for n in names:
        a = CAT.by_name(n)
        assert a is not None, n
        out.append(Recommendation(name=a.name, url=a.url, test_type=a.test_type))
    return out


def test_every_catalog_name_passes():
    flagged = {a.name: find_unknown_names(a.name, CAT) for a in CAT.items}
    assert {k: v for k, v in flagged.items() if v} == {}


def test_reference_agent_replies_pass():
    """The sample cases' own agent replies use real names and aliases only."""
    flagged = []
    for path in sorted(SAMPLE_DIR.glob("C*.md")):
        text = path.read_text(encoding="utf-8")
        for block in re.findall(r"\*\*Agent\*\*\n(.*?)(?=\n### |\Z)", text, re.S):
            flagged += find_unknown_names(block, CAT)
    assert flagged == []


@pytest.mark.parametrize("text", [
    "For senior leaders, the OPQ32r is the right instrument.",
    "Use OPQ32r and Verify G+.",
    "Add the Motivation Questionnaire (MQ) and the UCF and Leadership Reports.",
    "SHL Verify Interactive – Deductive Reasoning and Verify - Deductive Reasoning both work.",
    "A Personality Test plus a Java 8 (New) check.",
    "Here's a battery for a senior backend IC.",
    "SHL assessments only, no personality test.",
    "Updated. OPQ32r stays.",
])
def test_real_names_and_generic_text_pass(text):
    assert find_unknown_names(text, CAT) == []


@pytest.mark.parametrize("text, bad", [
    ("Try the OPQ99 Report.", "OPQ99 Report"),
    ("Verify Quantum Reasoning fits well.", "Verify Quantum Reasoning"),
    ("Rust (New) covers it.", "Rust (New)"),
    ("The Acme Cognitive Test is good.", "Acme Cognitive Test"),
    ("Add the Acme Leadership Report.", "Acme Leadership Report"),
    ("Consider the Motivation Questionnaire MQ9.", "Motivation Questionnaire MQ9"),
])
def test_invented_names_flagged(text, bad):
    flagged = find_unknown_names(text, CAT)
    assert any(bad in f for f in flagged), flagged


def test_urls_checked_against_catalog():
    real = CAT.items[0].url
    assert find_unknown_names(f"See {real}.", CAT) == []
    assert find_unknown_names("See https://example.com/test", CAT) == ["https://example.com/test"]
    tampered = real.rstrip("/") + "-v2/"
    assert find_unknown_names(f"See {tampered}", CAT) == [tampered]


def test_allowed_flags_real_item_outside_turn():
    text = "The OPQ32r would suit this role."
    assert find_unknown_names(text, CAT) == []
    assert find_unknown_names(text, CAT, allowed=[]) != []
    assert find_unknown_names(text, CAT, allowed=["Occupational Personality Questionnaire OPQ32r"]) == []


def test_checked_text_swaps_to_safe_template():
    assert checked_text("Try the OPQ99 Report.", CAT, has_shortlist=True) == SAFE_LEAD_IN
    assert checked_text("Try the OPQ99 Report.", CAT, has_shortlist=False) == SAFE_QUESTION
    assert checked_text("What level is the role?", CAT, has_shortlist=False) == "What level is the role?"


def test_compose_reply_keeps_code_built_shortlist():
    recs = _recs("Occupational Personality Questionnaire OPQ32r", "MQ Profile")
    reply = compose_reply(CAT, "Here's the OPQ99 Report bundle.", recs)
    assert reply.startswith(SAFE_LEAD_IN)
    assert reply.endswith(render_shortlist(recs))
    assert find_unknown_names(reply, CAT) == []


def test_compose_reply_without_shortlist_is_text_only():
    assert compose_reply(CAT, "  Which seniority level?  ", []) == "Which seniority level?"
