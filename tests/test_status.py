"""GET /health/details and the 15 s live check. Probe, clock and index are faked: no network."""

import os

os.environ.setdefault("OPENAI_API_KEY", "dummy")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")

from fastapi.testclient import TestClient  # noqa: E402

import app.main as main  # noqa: E402
from app import status  # noqa: E402
from app.status import LiveStatus  # noqa: E402

client = TestClient(main.app)


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class Probe:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.fail:
            raise ConnectionError("down")


class FakeIndex:
    def count(self):
        return 377


class FakeSearcher:
    def __init__(self, index):
        self.index = index

    def vector_index(self):
        return self.index


def _wire(monkeypatch, probe, index=FakeIndex(), clock=None):
    live = LiveStatus(probe=probe, clock=clock or Clock())
    monkeypatch.setattr(main, "get_live_status", lambda: live)
    monkeypatch.setattr(main, "get_searcher", lambda: FakeSearcher(index))
    return live


def test_details_reachable(monkeypatch):
    monkeypatch.setattr(status, "_last_success", None)
    _wire(monkeypatch, Probe())
    body = client.get("/health/details").json()
    assert body["status"] == "ok"
    assert body["catalog"]["loaded"] and body["catalog"]["items"] > 300
    assert body["index"] == {"loaded": True, "vectors": 377}
    assert body["llm"]["reachable"] is True
    assert body["llm"]["error"] is None
    assert body["llm"]["last_check"] and body["llm"]["last_success"]


def test_details_unreachable_and_health_still_ok(monkeypatch):
    monkeypatch.setattr(status, "_last_success", None)
    _wire(monkeypatch, Probe(fail=True), index=None)
    r = client.get("/health/details")
    assert r.status_code == 200
    body = r.json()
    assert body["llm"]["reachable"] is False
    assert body["llm"]["error"] == "ConnectionError"
    assert body["llm"]["last_success"] is None
    assert body["llm"]["last_check"] is not None
    assert body["index"] == {"loaded": False, "vectors": 0}
    assert client.get("/health").json() == {"status": "ok"}


def test_index_error_reported_not_raised(monkeypatch):
    class Broken:
        def vector_index(self):
            raise RuntimeError("chroma")

    _wire(monkeypatch, Probe())
    monkeypatch.setattr(main, "get_searcher", lambda: Broken())
    r = client.get("/health/details")
    assert r.status_code == 200
    assert r.json()["index"] == {"loaded": False, "vectors": 0}


def test_check_cached_for_15_seconds():
    clock, probe = Clock(), Probe()
    live = LiveStatus(probe=probe, clock=clock)
    live.refresh()
    clock.t += 14.9
    live.refresh()
    assert probe.calls == 1
    clock.t += 0.2
    live.refresh()
    assert probe.calls == 2


def test_recovery_clears_error():
    clock, probe = Clock(), Probe(fail=True)
    live = LiveStatus(probe=probe, clock=clock)
    live.refresh()
    assert not live.reachable and live.error
    probe.fail = False
    clock.t += 15
    live.refresh()
    assert live.reachable and live.error is None


def test_no_probe_at_import():
    # Importing the app must not call the endpoint; the shared checker has never run.
    assert status.get_live_status().last_check is None


def test_iso():
    assert status.iso(None) is None
    assert status.iso(0).startswith("1970-01-01T00:00:00")
