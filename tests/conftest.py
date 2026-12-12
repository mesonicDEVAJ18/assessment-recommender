"""Every test runs offline: the LLM and embedding clients in app.llm fail at once.

A test that needs model output patches `app.llm.get_client` with a fake. This guard
makes sure nothing in the suite can reach the network or spend credit by accident.
"""

import pytest

from app import llm


class OfflineOpenAI:
    """Stands in for openai.OpenAI: records its settings; any API call raises."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __getattr__(self, name):
        return _Raiser()


class _Raiser:
    def __getattr__(self, name):
        return self

    def __call__(self, *args, **kwargs):
        raise ConnectionError("network disabled in tests")


_CACHED = (llm.get_client, llm.get_embed_client)  # the real lru-cached factories


@pytest.fixture(autouse=True)
def offline_llm(monkeypatch):
    for f in _CACHED:
        f.cache_clear()
    monkeypatch.setattr(llm, "OpenAI", OfflineOpenAI)
    yield
    for f in _CACHED:
        f.cache_clear()
