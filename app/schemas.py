"""Request/response models. The response shape is fixed by CONTRACT.md section 4."""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: List[Message] = Field(min_length=1)


class Recommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reply: str
    recommendations: List[Recommendation] = Field(default_factory=list, max_length=10)
    end_of_conversation: bool = False


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class CatalogStatus(BaseModel):
    loaded: bool
    items: int


class IndexStatus(BaseModel):
    loaded: bool
    vectors: int


class LLMStatus(BaseModel):
    reachable: bool
    last_check: Optional[str] = None  # ISO-8601 UTC
    last_success: Optional[str] = None
    error: Optional[str] = None


class HealthDetails(BaseModel):
    """GET /health/details: our monitoring route. GET /health never depends on it."""

    status: Literal["ok"] = "ok"
    catalog: CatalogStatus
    index: IndexStatus
    llm: LLMStatus
