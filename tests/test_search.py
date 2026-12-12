"""Catalog search: BM25, aliases, RRF, embedding fallback. No network: embeddings are faked."""

import pytest

from app.catalog import ALIASES, find_aliases, get_catalog
from app.config import EMBED_QUERY_MAX_CHARS
from app.search import BM25Index, Searcher, build_query, rrf, tokenize

CATALOG = get_catalog()
OPQ = "Occupational Personality Questionnaire OPQ32r"


class FakeVectorIndex:
    def __init__(self, ids):
        self.ids = ids

    def query(self, vector, n=50):
        return self.ids[:n]


def make_searcher(vector_names=None, embed_ok=True):
    ids = [CATALOG.by_name(n).entity_id for n in (vector_names or [])]
    return Searcher(
        CATALOG,
        embed=(lambda text: [0.1, 0.2]) if embed_ok else (lambda text: None),
        vector_index_factory=lambda: FakeVectorIndex(ids),
    )


@pytest.fixture(scope="module")
def bm25():
    return BM25Index(CATALOG.items)


def names(candidates):
    return [c.item.name for c in candidates]


@pytest.mark.parametrize("alias,target", sorted(ALIASES.items()))
def test_every_alias_points_to_a_real_item(alias, target):
    assert CATALOG.by_name(target) is not None, f"{alias} -> {target!r} is not in the catalog"


def test_resolve_uses_aliases():
    assert CATALOG.resolve(name="OPQ").name == OPQ
    assert CATALOG.resolve(name="GSA").name == "Global Skills Assessment"


def test_find_aliases_respects_word_boundaries():
    assert [a.name for a in find_aliases("We use the OPQ and Verify G+", CATALOG)] == [
        OPQ,
        "SHL Verify Interactive G+",
    ]
    assert find_aliases("a gsauce opqr", CATALOG) == []


def test_tokenize_keeps_symbols():
    assert tokenize("C# and C++ with .NET, Node.js, G+.") == ["c#", "c++", ".net", "node.js", "g+"]


def test_bm25_separates_java_8_from_javascript(bm25):
    top = [a.name for a in bm25.rank("Java 8", 5)]
    assert top[0] == "Java 8 (New)"
    assert top.index("Java 8 (New)") < (top.index("JavaScript (New)") if "JavaScript (New)" in top else 99)


def test_alias_goes_first():
    assert names(make_searcher().search(["We want the OPQ"]))[0] == OPQ


def test_rrf_scores():
    s = rrf([["a", "b"], ["b", "c"]], k=60)
    assert s["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert s["a"] == pytest.approx(1 / 61)
    assert max(s, key=s.get) == "b"


def test_item_found_only_by_embeddings_makes_the_cut():
    # A vector-only top hit with no BM25 overlap still lands in the 20.
    target = "RemoteWorkQ"
    res = make_searcher([target]).search(["senior Java backend developer, Spring and SQL"])
    assert len(res) == 20
    assert target in names(res)
    hit = next(c for c in res if c.item.name == target)
    assert hit.vector_rank == 1


def test_embedding_failure_falls_back_to_bm25():
    res = make_searcher(["RemoteWorkQ"], embed_ok=False).search(["Java 8 developer"])
    assert res and res[0].item.name == "Java 8 (New)"
    assert all(c.vector_rank is None for c in res)


def test_vector_index_failure_falls_back_to_bm25():
    def boom():
        raise RuntimeError("no index")

    s = Searcher(CATALOG, embed=lambda t: [0.1], vector_index_factory=boom)
    assert names(s.search(["Java 8 developer"]))[0] == "Java 8 (New)"


def test_results_are_catalog_items():
    for c in make_searcher(["MS Excel (New)"]).search(["accountant who uses Excel"]):
        assert CATALOG.by_url(c.item.url) is c.item


def test_empty_input_returns_nothing():
    assert make_searcher().search(["   "]) == []


def test_build_query_newest_first_and_capped():
    old, new = "x" * 2000, "Hiring a Python developer"
    embed, parts = build_query([old, new])
    assert embed.startswith(new)
    assert len(embed) == EMBED_QUERY_MAX_CHARS
    assert parts[0] == (new, 1.0) and parts[1][1] < 1.0


def test_newer_message_outweighs_older():
    # Equally specific skills: the one in the newer message ranks first.
    top = names(make_searcher().search(["They use Docker", "They use Python"]))
    assert top.index("Python (New)") < top.index("Docker (New)")
    top = names(make_searcher().search(["They use Python", "They use Docker"]))
    assert top.index("Docker (New)") < top.index("Python (New)")


def test_skill_matches():
    assert make_searcher().skill_matches("Spring")[0].name == "Spring (New)"
    assert make_searcher().skill_matches("GSA")[0].name == "Global Skills Assessment"


# ---- filters (#14) ----

from app.search import SearchFilters, duration_minutes  # noqa: E402

JAVA8 = CATALOG.by_name("Java 8 (New)")
OPQ_ITEM = CATALOG.by_name(OPQ)


def test_duration_parsing():
    assert duration_minutes("10 minutes") == 10
    for raw in ("", "Untimed", "Variable", "TBC", "-", "N/A"):
        assert duration_minutes(raw) is None


def test_avoided_type_is_dropped():
    res = make_searcher().search(["personality questionnaire OPQ"], SearchFilters(avoid_types={"p"}))
    assert res and all("P" not in c.item.test_type.split(", ") for c in res)


def test_explicit_add_survives_type_ban():
    f = SearchFilters(avoid_types={"P"}, keep_urls={OPQ_ITEM.url})
    assert OPQ in names(make_searcher().search(["OPQ"], f))


def test_language_filter_matches_substring_and_keeps_unlisted():
    f = SearchFilters(language="spanish")
    res = make_searcher().search(["customer service contact center"], f, k=50)
    assert res
    for c in res:
        langs = c.item.languages
        assert not langs or any("spanish" in l.lower() for l in langs)


def test_language_filter_drops_items_not_offered():
    english_only = next(a for a in CATALOG.items if a.languages == ["English (USA)"])
    assert not SearchFilters(language="French").allows(english_only)
    no_langs = next(a for a in CATALOG.items if not a.languages)
    assert SearchFilters(language="French").allows(no_langs)


def test_max_duration_filter():
    f = SearchFilters(max_minutes=20)
    for c in make_searcher().search(["personality and reasoning tests"], f, k=50):
        m = duration_minutes(c.item.duration)
        assert m is None or m <= 20
    assert not f.allows(OPQ_ITEM)  # 25 minutes
    untimed = next(a for a in CATALOG.items if a.duration == "Untimed")
    assert f.allows(untimed)


def test_removed_item_never_returns_even_as_top_hit():
    f = SearchFilters(removed_urls={JAVA8.url})
    s = make_searcher(["Java 8 (New)"])
    assert "Java 8 (New)" not in names(s.search(["Java 8"], f))
    assert JAVA8 not in s.skill_matches("Java 8", f)
    # The ban beats an explicit add.
    assert not SearchFilters(removed_urls={JAVA8.url}, keep_urls={JAVA8.url}).allows(JAVA8)


def test_filters_run_before_the_cut():
    # The filtered top 20 equals the first 20 allowed items of the full ranking.
    vectors = [a.name for a in CATALOG.items if "P" not in a.test_type][:30]
    s, q, f = make_searcher(vectors), ["personality questionnaire"], SearchFilters(avoid_types={"P"})
    full = [c.item for c in s.search(q, k=10_000)]
    allowed = [a for a in full if f.allows(a)]
    assert len(allowed) > 20 and len(full) > len(allowed)
    assert [c.item for c in s.search(q, f)] == allowed[:20]
