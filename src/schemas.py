"""Pydantic schemas for CrewAI structured output, Autogen review, and FastAPI."""

from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class PractoSupportResponse(BaseModel):
    """Structured response schema enforced on every CrewAI crew output (Task 9)."""

    answer: str = Field(..., description="Final patient-facing support response.")
    intent: Literal[
        "policy", "appointment_status", "combined", "out_of_scope", "blocked"
    ] = Field(..., description="Classified query intent.")
    appointment_record_id: Optional[str] = Field(
        default=None, description="Appointment ID if an appointment lookup occurred."
    )
    escalation_score: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Computed escalation score in [0, 1] when lookup occurred.",
    )
    recommend_escalation: Optional[bool] = Field(
        default=None,
        description="Whether the appointment exceeds the escalation threshold.",
    )
    sources: List[str] = Field(
        default_factory=list,
        description="Knowledge-base document IDs or record IDs supporting the answer.",
    )
    grounded: bool = Field(
        default=True,
        description="True when answer is strictly supported by retrieved context or dataset.",
    )
    guardrail_triggered: Optional[str] = Field(
        default=None,
        description="Name of guardrail that intervened, if any.",
    )


class ReviewVerdict(BaseModel):
    """Structured verdict produced by the Autogen Final-Editor agent (Task 14)."""

    approved: bool = Field(
        ..., description="True if the CrewAI draft passed compliance unchanged."
    )
    final_answer: str = Field(
        ..., description="Approved or compliance-revised answer."
    )
    reason: str = Field(
        ..., description="Short rationale explaining approval or revision."
    )


class AskRequest(BaseModel):
    """HTTP request model for POST /ask (Task 11)."""

    query: str = Field(..., min_length=1, description="Patient query text.")
    session_id: str = Field(
        default="default", description="Session identifier for conversational memory."
    )
    use_cache: bool = Field(
        default=True, description="Whether to consult the response cache."
    )


class AskResponse(BaseModel):
    """HTTP response model for POST /ask (Task 11)."""

    trace_id: str
    session_id: str
    masked_query: str
    crew_output: PractoSupportResponse
    review_verdict: ReviewVerdict
    cache_hit: bool
    latency_ms: float


class AddDocumentRequest(BaseModel):
    """HTTP request model for POST /add-document (Task 11)."""

    doc_id: str = Field(..., min_length=3)
    topic: str = Field(..., min_length=3)
    title: str = Field(..., min_length=3)
    content: str = Field(..., min_length=20)


class AddDocumentResponse(BaseModel):
    """HTTP response model for POST /add-document (Task 11)."""

    trace_id: str
    doc_id: str
    fixed_overlap_chunks_added: int
    sentence_chunks_added: int
    status: str = "indexed"
