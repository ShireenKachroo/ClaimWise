"""Pydantic models for validated inputs and structured outputs."""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A citation tied to a retrieved chunk and its physical pages."""

    chunk_id: str
    page_refs: list[int] = Field(default_factory=list)


class AnswerResponse(BaseModel):
    """Structured grounded-answer response."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool
    limitations: list[str] = Field(default_factory=list)
    status: Literal[
        "completed",
        "insufficient_evidence",
        "completed_with_caveat",
        "failed",
    ]
    errors: list[str] = Field(default_factory=list)
