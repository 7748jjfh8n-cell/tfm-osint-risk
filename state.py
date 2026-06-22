"""State definitions and Pydantic models for the OSINT Risk Assessment Engine.

The AgentState drives the LangGraph workflow.  The Pydantic models define the
structured, machine-readable output schema that future versions will enforce
via ``with_structured_output``.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# LangGraph shared state
# ---------------------------------------------------------------------------

class AgentState(TypedDict):
    """State passed between every node in the graph.

    Identity inputs
    ---------------
    The pipeline can be seeded with multiple identifiers per kind.  ``email``
    and ``username`` keep the "primary" scalar values (first email, first
    username) for backward compatibility with downstream helpers that build
    canonical node IDs (e.g. ``person:{primary_email}``).  The full lists
    drive the multi-call ``tool_runner`` and the pivot bookkeeping.
    """

    messages: Annotated[list, add_messages]
    email: str                          # primary email (= emails[0])
    username: str                       # primary username (= usernames[0] or derived)
    emails: list[str]                   # all user-supplied emails (>= 1)
    usernames: list[str]                # all user-supplied usernames (>= 1)
    phones: list[str]                   # user-supplied phone numbers (may be empty)
    full_name: str                      # optional personal name
    osint_graph: dict[str, Any]         # serialized OSINTRiskGraph node-link payload
    graph_mutations: list[dict[str, Any]]  # optional audit log entries
    risk_assessment: dict[str, Any]     # scorer output
    findings: list[dict[str, Any]]      # LLM-classified findings (finding_analyst output)


# ---------------------------------------------------------------------------
# Structured output models (used by the report-generation layer)
# ---------------------------------------------------------------------------

class BreachExposure(BaseModel):
    """A single data-breach exposure finding."""

    breach_name: str = Field(description="Name of the breached service")
    date: str = Field(description="Date the breach became public")
    compromised_data: list[str] = Field(
        description="Types of data compromised (e.g. passwords, emails, IPs)"
    )
    severity: str = Field(
        description="Severity: critical | high | medium | low"
    )


class SocialMediaExposure(BaseModel):
    """A social-media or platform account discovered for the target."""

    platform: str = Field(description="Name of the platform / service")
    url: str = Field(default="", description="Profile URL if available")
    exists: bool = Field(
        default=True, description="Whether the account exists"
    )
    metadata: dict = Field(
        default_factory=dict,
        description="Extra data extracted (real name, bio, etc.)",
    )


class GoogleAccountInfo(BaseModel):
    """Intelligence gathered from a Google account."""

    gaia_id: str = Field(default="", description="Google GAIA ID")
    display_name: str = Field(default="", description="Public display name")
    profile_photo_url: str = Field(default="", description="Profile photo URL")
    linked_services: list[str] = Field(
        default_factory=list,
        description="Google services linked to the account",
    )
    youtube_channels: list[str] = Field(
        default_factory=list,
        description="YouTube channels associated with the account",
    )
    raw_data: dict = Field(
        default_factory=dict,
        description="Any additional raw data from GHunt",
    )


class RiskFactor(BaseModel):
    """An identified risk factor derived from the gathered intelligence."""

    category: str = Field(description="Risk category (e.g. credential reuse)")
    description: str = Field(description="Human-readable description")
    weight: float = Field(
        ge=0.0, le=1.0,
        description="Normalised risk weight (0.0–1.0)"
    )
    evidence: list[str] = Field(
        description="Supporting evidence from collected data"
    )


class RiskAssessment(BaseModel):
    """Top-level structured risk-assessment report.

    This schema is designed for machine-readable output so that downstream
    security platforms can ingest the results directly.
    """

    email: str
    username: str = Field(default="", description="Username investigated")
    overall_risk_score: float = Field(
        ge=0.0, le=10.0,
        description="Quantified risk score (0.0–10.0)"
    )
    risk_level: str = Field(
        description="CRITICAL | HIGH | MEDIUM | LOW | MINIMAL"
    )
    breach_exposures: list[BreachExposure] = Field(default_factory=list)
    social_media_exposures: list[SocialMediaExposure] = Field(default_factory=list)
    google_account: GoogleAccountInfo | None = Field(default=None)
    risk_factors: list[RiskFactor] = Field(default_factory=list)
    executive_summary: str = Field(description="Brief executive summary")
    recommendations: list[str] = Field(
        description="Actionable mitigation recommendations"
    )
