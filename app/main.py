"""FastAPI service: GET /health and POST /chat (CONTRACT.md section 4)."""

from __future__ import annotations

import logging
import mimetypes
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import FALLBACK_REPLY, Agent
from app.catalog import get_catalog
from app.schemas import (
    CatalogStatus,
    ChatRequest,
    ChatResponse,
    HealthDetails,
    HealthResponse,
    IndexStatus,
    LLMStatus,
)
from app.search import get_searcher
from app.status import get_live_status, iso, last_llm_success

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

app = FastAPI(title="Assessment Recommender")

# Catalog is local data, so loading it never depends on the LLM being reachable.
_agent = Agent(get_catalog())
log.info("catalog loaded: %d items", len(_agent.catalog))


mimetypes.add_type("font/woff2", ".woff2")  # not in every platform's mimetypes table
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    # Minimal chat page (spec section 11). History lives in the browser; it only calls /chat.
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


def _index_status() -> IndexStatus:
    try:
        index = get_searcher().vector_index()
        if index is not None:
            return IndexStatus(loaded=True, vectors=index.count())
    except Exception as exc:
        log.warning("index status unavailable: %s", exc)
    return IndexStatus(loaded=False, vectors=0)


@app.get("/health/details", response_model=HealthDetails)
def health_details() -> HealthDetails:
    # Our monitoring route; the evaluator never calls it and /health never depends on it.
    live = get_live_status()
    try:
        live.refresh()
    except Exception:
        log.exception("live check failed")
    return HealthDetails(
        catalog=CatalogStatus(loaded=len(_agent.catalog) > 0, items=len(_agent.catalog)),
        index=_index_status(),
        llm=LLMStatus(
            reachable=live.reachable,
            last_check=iso(live.last_check),
            last_success=iso(last_llm_success()),
            error=live.error,
        ),
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # Sync handler: FastAPI runs it in a threadpool, so blocking LLM calls don't stall the loop.
    try:
        return _agent.respond(req.messages)
    except Exception:  # never let a failure break the response schema
        log.exception("agent failed")
        return ChatResponse(reply=FALLBACK_REPLY, recommendations=[], end_of_conversation=False)
