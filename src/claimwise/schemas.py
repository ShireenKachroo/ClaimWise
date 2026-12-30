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


class ModelCitation(BaseModel):
    """A citation as produced by the model, using a short evidence label."""

    evidence_id: str
    page_refs: list[int] = Field(default_factory=list)


class ModelAnswer(BaseModel):
    """Streaming response schema. ``answer`` is first so it streams first."""

    answer: str
    key_points: list[str] = Field(default_factory=list)
    citations: list[ModelCitation] = Field(default_factory=list)
    insufficient_evidence: bool
    limitations: list[str] = Field(default_factory=list)


class PolicyCitation(Citation):
    """A validated citation with details copied from the stored chunk."""

    document_id: str = ""
    section: str = ""
    excerpt: str = ""


class GroundedAnswer(AnswerResponse):
    """A validated answer ready for storage and display."""

    citations: list[PolicyCitation] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    evidence_level: Literal[
        "supported", "partial", "insufficient", "not_applicable"
    ] = "insufficient"
    request_id: str = ""