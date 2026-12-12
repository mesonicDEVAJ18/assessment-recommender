"""Clean, cap and compress the conversation before it goes to Haiku (spec section 10).

Plain rules, no learned compressor (those need a local model, which the contract bans).
The API never rejects a long message: text is cleaned, then cut. What is never dropped:
the latest user message (up to its cap), and every sentence in earlier user messages
that states a skill, level, language, test type, limit or edit.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import FrozenSet, List, Optional, Sequence

from app.catalog import Catalog, get_catalog
from app.prompts import fence
from app.schemas import Message
from app.search import tokenize

USER_MAX_CHARS = 4000
USER_HEAD_CHARS = 3000
USER_TAIL_CHARS = 1000
HISTORY_BUDGET_CHARS = 10_000
OLD_USER_MIN_CHARS = 600  # an older message is never cut below its key sentences, up to this
RESCUE_MAX_CHARS = 600  # key sentences kept from the middle of an over-long message

_TAG_RE = re.compile(r"</?[a-zA-Z][^<>]{0,200}>")
_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D\u2B50\u2B06\u2194-\u21AA]"
)
_SPACES_RE = re.compile(r"[ \t\u00a0]+")
_URL_RE = re.compile(r"https?://[^\s)\]>\"'<]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

# Job-description sections that never change which assessments fit.
_BOILERPLATE_HEADING = re.compile(
    r"^\W*(about\s+(us|the\s+(company|team|organi[sz]ation))|who\s+we\s+are|our\s+(story|mission|values|culture)"
    r"|benefits|perks|what\s+we\s+offer|why\s+(join|work\s+(with|for))\s+us|compensation|salary"
    r"|equal\s+(employment\s+)?opportunit|eeo|diversity|how\s+to\s+apply|to\s+apply|application\s+process)\b",
    re.I,
)
_EEO_SENTENCE = re.compile(
    r"equal\s+opportunity\s+employer|without\s+regard\s+to\s+(race|age|gender)|reasonable\s+accommodation", re.I
)

# Sentences worth keeping when an older message is cut down.
_LANGUAGES = (
    "english|spanish|french|german|portuguese|italian|dutch|chinese|mandarin|cantonese|japanese|korean"
    "|arabic|hindi|russian|polish|turkish|swedish|danish|norwegian|finnish|greek|czech|hungarian|romanian"
    "|thai|vietnamese|indonesian|malay|hebrew"
)
_KEY_RE = re.compile(
    rf"\b(add|adding|drop|remove|removing|replace|swap|instead|without|exclude|no|not|only|don'?t|avoid"
    rf"|minutes?|mins?|hours?|shorter|longer|under|max(imum)?|language|{_LANGUAGES}"
    rf"|junior|senior|mid|entry|graduate|intern|lead|principal|manager|director|executive|cxo|head"
    rf"|years?|experience|skills?|knowledge|proficien\w*|require\w*|must|need\w*|familiar"
    rf"|personality|cognitive|ability|aptitude|reasoning|numerical|verbal|situational|judg(e)?ment"
    rf"|simulation|knowledge|behaviou?r|competenc\w*|development|selection|hiring|remote|adaptive)\b",
    re.I,
)
_PRIORITY_RE = re.compile(
    rf"\b(add|drop|remove|replace|swap|instead|without|exclude|no|not|only|don'?t|avoid"
    rf"|minutes?|mins?|hours?|shorter|under|max(imum)?|language|{_LANGUAGES})\b",
    re.I,
)

# Catalog-name words too common to mark a skill.
_COMMON = frozenset(
    """new test tests assessment assessments report reports solution solutions questionnaire
    shl verify interactive general level advanced basic essentials essential entry the and of
    for with skills skill knowledge 2 0 1 365 v2 interview smart""".split()
)


def clean_text(text: str) -> str:
    """Strip HTML tags and emoji, collapse spaces, drop repeated lines and blank runs."""
    text = _TAG_RE.sub(" ", text)
    text = _EMOJI_RE.sub("", text)
    out: List[str] = []
    seen: set[str] = set()
    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = _SPACES_RE.sub(" ", raw).strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        key = line.casefold()
        if key in seen and len(line) > 3:
            continue
        seen.add(key)
        out.append(line)
    return "\n".join(out).strip()


_SECTION_HEADING = re.compile(
    r"^\W*(about\s+the\s+(role|job|position)|the\s+role|role\s+overview|overview|summary|responsibilities"
    r"|key\s+responsibilities|duties|what\s+you('|’)?ll\s+do|requirements|qualifications|skills"
    r"|experience|nice\s+to\s+have|preferred|must\s+have|essential|desirable|location)\b",
    re.I,
)


def _is_heading(line: str) -> bool:
    """A short line that starts a section: ends with ':', all caps, or a known section name."""
    words = line.split()
    if not 0 < len(words) <= 8:
        return False
    return (
        line.endswith(":")
        or (line.isupper() and any(c.isalpha() for c in line))
        or bool(_BOILERPLATE_HEADING.match(line))
        or bool(_SECTION_HEADING.match(line))
    )


def strip_jd_boilerplate(text: str) -> str:
    """Drop 'About us', 'Benefits', 'Equal opportunity', 'How to apply' sections and EEO lines.

    A section runs from its heading to the next heading; responsibilities and
    requirements stay.
    """
    out: List[str] = []
    skipping = False
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped and _is_heading(stripped):
            skipping = bool(_BOILERPLATE_HEADING.match(stripped))
            if skipping:
                continue
        if skipping:
            continue
        if stripped and _EEO_SENTENCE.search(stripped):
            continue
        out.append(line)
    result = "\n".join(out).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result or text.strip()


def cap_user_message(text: str, catalog: Optional[Catalog] = None) -> str:
    """Over USER_MAX_CHARS: keep the first 3,000 and last 1,000 characters.

    Key sentences (skills, limits, edits) from the cut middle are rescued, up to
    RESCUE_MAX_CHARS, so a skill stated mid-message is not lost.
    """
    if len(text) <= USER_MAX_CHARS:
        return text
    head, middle, tail = text[:USER_HEAD_CHARS], text[USER_HEAD_CHARS:-USER_TAIL_CHARS], text[-USER_TAIL_CHARS:]
    cat = catalog or get_catalog()
    rescued = key_sentences(middle, cat)
    rescued = _cut_keeping_priority(rescued, RESCUE_MAX_CHARS, cat, hard=True) if rescued else ""
    mid = f"\n[...] {rescued} [...]\n" if rescued else "\n[...]\n"
    return f"{head.rstrip()}{mid}{tail.lstrip()}"


def prepare_user_text(text: str, catalog: Optional[Catalog] = None) -> str:
    """Clean, strip boilerplate, cap. Used for every user message."""
    return cap_user_message(strip_jd_boilerplate(clean_text(text)), catalog)


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s and s.strip()]


def shrink_assistant(text: str, catalog: Catalog) -> str:
    """Our own past reply: its question (or first sentence) plus the names it listed."""
    names: List[str] = []
    for url in _URL_RE.findall(text):
        item = catalog.by_url(url.rstrip(".,;:"))
        if item is not None and item.name not in names:
            names.append(item.name)
    body = _URL_RE.sub(" ", text)
    sentences = [s for s in _sentences(body) if not re.match(r"^\d+\.\s", s)]
    question = next((s for s in sentences if s.endswith("?")), None)
    head = question or (sentences[0] if sentences else "")
    head = " ".join(head.split()[:40])
    if names:
        return f"{head} [listed: {'; '.join(names)}]".strip()
    return head


@lru_cache(maxsize=4)
def _skill_vocab(catalog: Catalog) -> FrozenSet[str]:
    """Distinctive words from catalog names (java, sql, excel, .net, opq32r...)."""
    words: set[str] = set()
    for a in catalog.items:
        words.update(t for t in tokenize(a.name) if t not in _COMMON and not t.isdigit() and len(t) > 1)
    return frozenset(words)


def _score(sentence: str, catalog: Catalog) -> int:
    """3: an edit or limit; 2: a skill, level, type or language; 1: a catalog word; 0: other."""
    if _PRIORITY_RE.search(sentence):
        return 3
    if _KEY_RE.search(sentence):
        return 2
    if _skill_vocab(catalog).intersection(tokenize(sentence)):
        return 1
    return 0


def _unique_sentences(text: str) -> List[str]:
    out: List[str] = []
    seen: set[str] = set()
    for s in _sentences(text):
        k = s.casefold()
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def key_sentences(text: str, catalog: Catalog) -> str:
    """Sentences that state skills, levels, languages, types, limits or edits, once each."""
    return " ".join(s for s in _unique_sentences(text) if _score(s, catalog) > 0)


def _render(parts: Sequence[tuple[str, str]]) -> str:
    return "\n".join(fence(role, text) for role, text in parts)


def compress_history(
    messages: Sequence[Message], catalog: Catalog, budget_chars: int = HISTORY_BUDGET_CHARS
) -> str:
    """The fenced conversation for the prompt, kept near budget_chars.

    The latest user message is kept whole (after cleaning and capping). Older turns
    shrink oldest-first: assistant replies to their question plus listed names, then
    user messages to their key sentences, then those cut to OLD_USER_MIN_CHARS.
    """
    if not messages:
        return ""
    last_user = max((i for i, m in enumerate(messages) if m.role == "user"), default=len(messages) - 1)
    parts: List[tuple[str, str]] = []
    for i, m in enumerate(messages):
        if m.role == "user":
            parts.append(("user", prepare_user_text(m.content, catalog)))
        else:
            parts.append(("assistant", shrink_assistant(m.content, catalog)))

    older_users = [i for i, (role, _) in enumerate(parts) if role == "user" and i != last_user]

    def total() -> int:
        return len(_render(parts))

    # Level 1: older user messages down to their key sentences (keep the text if none match).
    for i in older_users:
        if total() <= budget_chars:
            break
        reduced = key_sentences(parts[i][1], catalog)
        if reduced and len(reduced) < len(parts[i][1]):
            parts[i] = ("user", reduced)
    # Level 2: cut them further, oldest first; edits and limits go last, never to nothing.
    for i in older_users:
        if total() <= budget_chars:
            break
        if len(parts[i][1]) > OLD_USER_MIN_CHARS:
            parts[i] = ("user", _cut_keeping_priority(parts[i][1], OLD_USER_MIN_CHARS, catalog))
    return _render(parts)


def _cut_keeping_priority(text: str, limit: int, catalog: Catalog, hard: bool = False) -> str:
    """Whole sentences up to `limit` characters, highest score first, kept in original order.

    Edit and limit sentences (score 3) always survive, even past the limit, unless
    `hard`, where the limit holds.
    """
    sentences = _unique_sentences(text)
    order = sorted(range(len(sentences)), key=lambda i: (-_score(sentences[i], catalog), i))
    chosen: set[int] = set()
    used = 0
    for i in order:
        size = len(sentences[i]) + 1
        must = not hard and _score(sentences[i], catalog) == 3
        if must or used + size <= limit:
            chosen.add(i)
            used += size
    kept = " ".join(sentences[i] for i in sorted(chosen))
    return kept + (" [...]" if len(chosen) < len(sentences) else "")
