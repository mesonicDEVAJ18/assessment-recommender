"""Fake OpenAI-compatible chat client for tests: returns set content or raises."""

import json
from types import SimpleNamespace
from typing import Any, List, Optional


class FakeRaw:
    def __init__(self, resp, headers):
        self._resp = resp
        self.headers = headers

    def parse(self):
        return self._resp


class FakeCompletions:
    def __init__(self, content: Any = None, exc: Optional[BaseException] = None,
                 no_choices: bool = False, usage: Any = "default", headers: Optional[dict] = None):
        self.content = json.dumps(content) if isinstance(content, dict) else content
        self.exc = exc
        self.no_choices = no_choices
        self.usage = (
            SimpleNamespace(prompt_tokens=1200, completion_tokens=80,
                            prompt_tokens_details=SimpleNamespace(cached_tokens=1000))
            if usage == "default" else usage
        )
        self.headers = headers or {}
        self.calls: List[dict] = []

    @property
    def with_raw_response(self):
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        choices = [] if self.no_choices else [SimpleNamespace(message=SimpleNamespace(content=self.content))]
        return FakeRaw(SimpleNamespace(choices=choices, usage=self.usage), self.headers)


class FakeClient:
    def __init__(self, **kwargs):
        self.completions = FakeCompletions(**kwargs)
        self.chat = SimpleNamespace(completions=self.completions)


def use_fake(monkeypatch, **kwargs) -> FakeClient:
    """Patch app.llm.get_client to return a fake built from kwargs."""
    from app import llm

    fake = FakeClient(**kwargs)
    monkeypatch.setattr(llm, "get_client", lambda: fake)
    return fake
