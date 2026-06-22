"""Pydantic models for the web API.

Kept deliberately thin: validation of structure happens here, validation of
the actual identifier content lives in validation.py (so we can produce
better error messages than Pydantic's default).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SubmitRequest(BaseModel):
    emails: list[str] = Field(default_factory=list)
    usernames: list[str] = Field(default_factory=list)
    phones: list[str] = Field(default_factory=list)
    name: str = ""


class SubmitResponse(BaseModel):
    job_id: str


class PendingConfirmation(BaseModel):
    kind: Literal["email", "username"]
    value: str
    source: str


class RiskContributor(BaseModel):
    node_id: str       # e.g. "breach:shotbow"
    contribution: float


class RiskSummary(BaseModel):
    """Final propagated-risk score for the subject's PERSON node.

    ``score`` is in the 0..1 range; the frontend multiplies by 100 for the
    percentage display.  ``band`` is a coarse label derived from ``score``.
    """
    score: float
    band: Literal["Low", "Moderate", "High", "Critical"]
    target_node_id: str
    top_contributors: list[RiskContributor]


class JobStatus(BaseModel):
    job_id: str
    status: Literal[
        "PENDING",
        "RUNNING",
        "AWAITING_CONFIRMATION",
        "COMPLETED",
        "FAILED",
        "CANCELLED",
    ]
    message: str = ""
    pending_confirmation: PendingConfirmation | None = None
    pending_queue_size: int = 0
    graph_url: str | None = None
    risk: RiskSummary | None = None
    adviser_questions_used: int = 0
    error: str | None = None


class ConfirmRequest(BaseModel):
    kind: Literal["email", "username"]
    value: str
    accept: bool


class AdviserAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class AdviserTurn(BaseModel):
    role: Literal["initial", "user", "assistant"]
    content: str


class AdviserResponse(BaseModel):
    history: list[AdviserTurn]
    questions_used: int


class SystemStatus(BaseModel):
    state: Literal["IDLE", "BUSY", "COOLDOWN"]
    current_job_id: str | None = None
    cooldown_remaining_seconds: int = 0
