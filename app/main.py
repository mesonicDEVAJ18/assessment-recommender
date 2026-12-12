"""FastAPI service: GET /health and POST /chat (CONTRACT.md section 4)."""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.agent import FALLBACK_REPLY, Agent
from app.catalog import get_catalog
from app.schemas import ChatRequest, ChatResponse, HealthResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

app = FastAPI(title="Assessment Recommender")

# Catalog is local data, so loading it never depends on the LLM being reachable.
_agent = Agent(get_catalog())
log.info("catalog loaded: %d items", len(_agent.catalog))


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # Sync handler: FastAPI runs it in a threadpool, so blocking LLM calls don't stall the loop.
    try:
        return _agent.respond(req.messages)
    except Exception:  # never let a failure break the response schema
        log.exception("agent failed")
        return ChatResponse(reply=FALLBACK_REPLY, recommendations=[], end_of_conversation=False)
