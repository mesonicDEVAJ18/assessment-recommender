"""Runtime configuration.

Per CONTRACT.md the container receives only OPENAI_API_KEY, OPENAI_BASE_URL and PORT.
Nothing else may be read from the environment.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = ROOT_DIR / "data" / "shl_product_catalog.json"

# Models enabled on the OPENAI_BASE_URL endpoint (see README).
CHAT_MODEL = "claude-haiku-5.5"
EMBEDDING_MODEL = "text-embedding-3-small"

# Limits from CONTRACT.md section 4.
CHAT_TIMEOUT_S = 30
LLM_TIMEOUT_S = 20  # leave headroom under the 30 s per-call budget
MAX_RECOMMENDATIONS = 10


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_base_url: str | None
    port: int


def load_settings() -> Settings:
    return Settings(
        openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        openai_base_url=os.environ.get("OPENAI_BASE_URL") or None,
        port=int(os.environ.get("PORT", "8000")),
    )
