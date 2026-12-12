"""Live status for GET /health/details (spec section 11). Never used by GET /health.

The LiteLLM check is the free list-models route, never a completion. It runs on demand
and is cached for 15 s, so nothing touches the network at import or startup.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from functools import lru_cache
from typing import Callable, Optional

from openai import OpenAI

from app.config import load_settings

log = logging.getLogger(__name__)

CHECK_INTERVAL_S = 15.0
PROBE_TIMEOUT_S = 3.0

_last_success: Optional[float] = None


def note_llm_success() -> None:
    """Stamp the time of the last successful call to the endpoint."""
    global _last_success
    _last_success = time.time()


def last_llm_success() -> Optional[float]:
    return _last_success


def iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="seconds")


@lru_cache(maxsize=1)
def _probe_client() -> OpenAI:
    s = load_settings()
    return OpenAI(
        api_key=s.openai_api_key or "missing",
        base_url=s.openai_base_url,
        timeout=PROBE_TIMEOUT_S,
        max_retries=0,
    )


def list_models_probe() -> None:
    """Raises if the endpoint can't list models."""
    _probe_client().models.list()


class LiveStatus:
    def __init__(
        self,
        probe: Callable[[], None] = list_models_probe,
        clock: Callable[[], float] = time.time,
        interval: float = CHECK_INTERVAL_S,
    ):
        self._probe = probe
        self._clock = clock
        self._interval = interval
        self._lock = threading.Lock()
        self.last_check: Optional[float] = None
        self.reachable = False
        self.error: Optional[str] = None

    def refresh(self) -> None:
        """Run the probe if the last check is older than the interval."""
        with self._lock:
            now = self._clock()
            if self.last_check is not None and now - self.last_check < self._interval:
                return
            try:
                self._probe()
                self.reachable, self.error = True, None
                note_llm_success()
            except Exception as exc:  # network, auth, timeout
                self.reachable, self.error = False, type(exc).__name__
                log.info("live check: endpoint unreachable (%s)", self.error)
            self.last_check = self._clock()


_live = LiveStatus()


def get_live_status() -> LiveStatus:
    return _live
