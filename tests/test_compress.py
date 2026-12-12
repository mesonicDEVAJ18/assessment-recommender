"""History compression and the user-input cap. Pure functions, no network."""

from app.catalog import get_catalog
from app.compress import (
    HISTORY_BUDGET_CHARS,
    RESCUE_MAX_CHARS,
    USER_MAX_CHARS,
    cap_user_message,
    clean_text,
    compress_history,
    prepare_user_text,
    shrink_assistant,
    strip_jd_boilerplate,
)
from app.schemas import Message

CATALOG = get_catalog()
OPQ = CATALOG.by_name("Occupational Personality Questionnaire OPQ32r")

JD = """Senior Backend Engineer

About Us:
We are a fast-growing fintech with offices in 12 countries and a great culture.
Health Insurance
Free lunches every Friday.

Responsibilities:
Design and build REST services in Java and Spring.
Own the SQL schema for payments.

Requirements:
5+ years of Java experience.
Strong SQL and AWS knowledge.

Benefits
Generous stock options.
Unlimited holidays.

We are an equal opportunity employer and value diversity.

How to apply
Send your CV to jobs@example.com.
"""


def user(t):
    return Message(role="user", content=t)


def bot(t):
    return Message(role="assistant", content=t)


def test_clean_text_strips_html_emoji_and_repeats():
    raw = "<p>Hiring  a <b>Java</b> dev 🚀🚀</p>\nMust know SQL\nMust know SQL\n\n\n\nRemote ok ✅"
    out = clean_text(raw)
    assert "<" not in out and "🚀" not in out and "✅" not in out
    assert out.count("Must know SQL") == 1
    assert "Hiring a Java dev" in out
    assert "\n\n\n" not in out


def test_jd_boilerplate_goes_requirements_stay():
    out = strip_jd_boilerplate(clean_text(JD))
    for kept in ("Java and Spring", "SQL schema", "5+ years of Java", "AWS knowledge", "Senior Backend Engineer"):
        assert kept in out
    for dropped in ("fast-growing fintech", "Health Insurance", "Free lunches", "stock options",
                    "equal opportunity", "jobs@example.com"):
        assert dropped not in out


def test_plain_message_without_headings_is_unchanged():
    msg = "Hiring a mid-level Java developer. Needs Spring and SQL."
    assert strip_jd_boilerplate(msg) == msg


def test_cap_keeps_head_and_tail():
    head, middle, tail = "H" * 3500, "M" * 15000, "Rust and Go required. Spanish only."
    out = cap_user_message(head + middle + tail)
    assert len(out) <= USER_MAX_CHARS + 20
    assert out.startswith("H" * 3000)
    assert out.endswith(tail)
    assert cap_user_message("short") == "short"


def test_cap_rescues_key_sentences_from_the_cut_middle():
    filler = "We have a lovely office with plants on every floor. " * 100
    out = cap_user_message(filler + "We need Java and Spring skills tested. Drop REST please. " + filler)
    assert "Java and Spring" in out and "Drop REST" in out
    assert len(out) <= USER_MAX_CHARS + RESCUE_MAX_CHARS + 20


def test_twenty_thousand_char_message_is_capped():
    out = prepare_user_text("word " * 4000)
    assert len(out) <= USER_MAX_CHARS + 20


def test_shrink_assistant_keeps_question_and_listed_names():
    reply = (
        "Here are assessments for a backend Java role.\n\n"
        f"1. {OPQ.name} (P): {OPQ.url}\n\n"
        "If this list works for you, just say so and I'll mark it done."
    )
    out = shrink_assistant(reply, CATALOG)
    assert OPQ.url not in out
    assert f"[listed: {OPQ.name}]" in out
    q = shrink_assistant("Great, thanks. Is this for selection or development? Let me know.", CATALOG)
    assert q == "Is this for selection or development?"


def test_history_is_fenced_and_latest_message_kept_whole():
    latest = "Actually make it under 30 minutes. " + "Extra context. " * 200
    msgs = [user("Hiring a Java developer"), bot("What seniority?"), user(latest)]
    out = compress_history(msgs, CATALOG)
    assert out.startswith("<user>Hiring a Java developer</user>")
    assert "<assistant>What seniority?</assistant>" in out
    assert prepare_user_text(latest) in out


def test_long_history_fits_budget_and_keeps_stated_facts():
    filler = "We have a lovely office with plants and a coffee machine on every floor. " * 60
    msgs = [
        user(filler + "We need Java and Spring skills tested. " + filler),
        bot("Got it. Is this senior or junior?"),
        user(filler + "Senior, 8 years of experience. Tests must be in Spanish. " + filler),
        bot("Any time limit?"),
        user(filler + "Keep each test under 30 minutes. " + filler),
        bot(f"Here you go.\n1. {OPQ.name} (P): {OPQ.url}"),
        user(filler + "Please drop REST and add a personality test. " + filler),
        bot("Done. Anything else?"),
        user("Looks good, one more thing: no cognitive tests."),
    ]
    out = compress_history(msgs, CATALOG)
    assert len(out) <= HISTORY_BUDGET_CHARS
    for fact in ("Java and Spring", "Spanish", "under 30 minutes", "drop REST",
                 "add a personality test", "Senior, 8 years", "no cognitive tests", OPQ.name):
        assert fact in out, fact


def test_older_edit_sentences_survive_even_the_hard_cut():
    # Key sentences alone exceed the budget, so level 2 must cut; edits still survive.
    key_filler = "The candidate needs strong Java skills for this senior role. " * 40
    msgs = []
    for i in range(7):
        msgs.append(user(key_filler + f"Drop item number {i} from the list."))
        msgs.append(bot("Noted."))
    msgs.append(user("Final answer please."))
    out = compress_history(msgs, CATALOG, budget_chars=6000)
    for i in range(7):
        assert f"Drop item number {i}" in out
    assert "<user>Final answer please.</user>" in out


def test_empty_history():
    assert compress_history([], CATALOG) == ""
