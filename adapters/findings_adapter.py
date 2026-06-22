"""Findings taxonomy and graph-mutation adapter.

Finding nodes represent LLM-inferred insights that CANNOT be derived
mechanically from the structured tool output.  They capture cross-source
reasoning, behavioral inference, and compound risk patterns — things no
adapter can produce deterministically.

Examples of valid findings
--------------------------
- "Three password-exposing breaches suggest high credential-reuse risk"
  (requires reasoning across multiple breaches)
- "TradingView + GitHub presence implies financial/crypto interest — high-value
  social-engineering target"  (requires domain knowledge)
- "Real name from Deezer + TikTok profile + location in Life360 breach enables
  full deanonymisation"  (cross-source correlation)

Examples of INVALID findings (already in the graph as structured nodes)
------------------------------------------------------------------------
- "Email found in Shotbow breach"  → already a BREACH node
- "Twitter account registered"      → already a SOCIAL_ACCOUNT node
- "Passwords exposed in HIBP"      → already a BREACH node with risk_weight

Graph conventions
-----------------
Each FINDING node is connected to the target PERSON with an EXPOSES edge.
Confidence and risk_weight are calibrated to inference strength, NOT data
sensitivity — an uncertain inference of a severe risk scores lower than a
well-evidenced one.
"""

from __future__ import annotations

import hashlib
from typing import Any

from adapters.common import slugify
from osint_risk_graph import EdgeType, NodeType

# ---------------------------------------------------------------------------
# Taxonomy — inferred insight categories (not raw data categories)
# ---------------------------------------------------------------------------

FINDING_TAXONOMY: dict[str, dict[str, Any]] = {
    "CREDENTIAL_REUSE_RISK": {
        "base_risk": 0.85,
        "label": "Credential reuse risk",
        "description": (
            "Multiple breaches with exposed passwords suggest a credential-reuse "
            "pattern across services."
        ),
    },
    "FINANCIAL_BEHAVIOR_INDICATOR": {
        "base_risk": 0.70,
        "label": "Financial / investment behavior indicator",
        "description": (
            "Presence on financial or investment platforms (e.g. TradingView, "
            "crypto forums) indicates interest in financial assets: a high-value "
            "social-engineering vector."
        ),
    },
    "IDENTITY_DEANONYMIZATION": {
        "base_risk": 0.80,
        "label": "Identity deanonymization risk",
        "description": (
            "Cross-correlating data from multiple sources (real name, username, "
            "photo, location) identifies the person with high confidence even "
            "when they use pseudonyms."
        ),
    },
    "LOCATION_INFERENCE": {
        "base_risk": 0.65,
        "label": "Physical location inference",
        "description": (
            "A combination of signals (location app, language, timezone, breaches "
            "with an address) allows the habitual location to be inferred."
        ),
    },
    "BEHAVIORAL_PROFILE": {
        "base_risk": 0.50,
        "label": "Inferred behavioral profile",
        "description": (
            "The set of platforms and activity suggests specific behavioral "
            "patterns (habits, hobbies, routines) exploitable in targeted attacks."
        ),
    },
    "SOCIAL_ENGINEERING_VECTOR": {
        "base_risk": 0.75,
        "label": "Identified social-engineering vector",
        "description": (
            "The combination of exposed data enables a concrete social-engineering "
            "vector (themed phishing, pretexting, spear-phishing)."
        ),
    },
    "DATA_AGGREGATION_RISK": {
        "base_risk": 0.60,
        "label": "Data aggregation risk",
        "description": (
            "Individually harmless data points that, combined across sources, form "
            "a risk profile greater than the sum of its parts."
        ),
    },
    "SENSITIVE_DOMAIN_INFERENCE": {
        "base_risk": 0.80,
        "label": "Sensitive-domain inference",
        "description": (
            "The breach or platform context implies exposure of specially "
            "protected categories: health, religion, sexual orientation, political "
            "opinion, ethnic origin."
        ),
    },
    "ACCOUNT_TAKEOVER_RISK": {
        "base_risk": 0.78,
        "label": "Account takeover risk",
        "description": (
            "A combination of leaked credentials plus verified presence on "
            "high-value platforms (email, cloud, banking) suggests a real "
            "account-takeover risk."
        ),
    },
    "REPUTATION_EXPOSURE_RISK": {
        "base_risk": 0.40,
        "label": "Reputation exposure risk",
        "description": (
            "Public activity (reviews, posts, forums) attributable to the target "
            "that could be used for reputational harm or extortion."
        ),
    },
}

_FALLBACK_BASE_RISK = 0.40

# Novelty parameters — see _compute_novelty.
_REDUNDANT_BASE_RISK_THRESHOLD = 0.7   # node ≥ this base_risk is already a seed
_REDUNDANT_NODE_TYPES = {"BREACH", "PASSWORD"}  # always count as redundant seeds
_NOVELTY_FLOOR = 0.20                   # an inference is never worth zero
_NOVELTY_DEFAULT_NO_EVIDENCE = 0.50     # no IDs cited / all invalid → moderate weight

# Specificity tier — instance-level severity. The LLM assigns the *label*
# (its job: reasoning/classification); the multiplier below is owned by this
# deterministic layer (the LLM never emits the number). This decouples how
# IMPORTANT a finding is from how CERTAIN it is (``confidence``): an obvious
# fact ("the target is from Spain") is true with high confidence yet must not
# inflate the score.
#
# What is justified is the ORDERING, not the exact decimal (which is calibrated
# and sensitivity-tested — see the thesis methodology). Rationale per tier:
#   GENERIC  obvious/expected inference (country from language/timezone) — low
#            marginal information.
#   PARTIAL  narrows the target without being directly actionable.
#   PRECISE  specific and actionable (city, reusable credential pattern, named
#            employer) — full instance severity.
# GENERIC is floored well above zero: an obvious-but-true inference is not
# worthless, and stacking several [0,1] factors must not crush the score range.
_SPECIFICITY_MULTIPLIERS = {
    "GENERIC": 0.30,
    "PARTIAL": 0.65,
    "PRECISE": 1.00,
}
_SPECIFICITY_DEFAULT = "PARTIAL"        # missing/unknown → neutral middle tier


# ---------------------------------------------------------------------------
# Finding node helpers
# ---------------------------------------------------------------------------

def finding_node_id(finding_type: str, description: str, source_tool: str) -> str:
    """Stable, deterministic node id for a classified finding."""
    key = f"{finding_type}|{source_tool}|{description}"
    short_hash = hashlib.sha1(key.encode()).hexdigest()[:8]
    type_slug = slugify(finding_type)
    return f"finding:{type_slug}:{short_hash}"


def _compute_novelty(graph, evidence_node_ids: list[str]) -> tuple[float, list[str]]:
    """Return ``(novelty, valid_ids)`` for the cited evidence.

    A finding's novelty is high when the nodes it cites are NOT themselves
    already strong sources of risk (breaches, exposed passwords, high-base
    seeds).  Conversely, a finding that only restates information already in
    the graph as seed nodes scores low — its marginal contribution is small.

    Rules
    -----
    - No graph available, or no IDs cited, or no cited ID actually exists in
      the graph: returns ``_NOVELTY_DEFAULT_NO_EVIDENCE``.
    - Otherwise: ``1 - (redundant / valid_count)`` floored at ``_NOVELTY_FLOOR``.
      A node counts as redundant if its ``type`` is BREACH/PASSWORD or its
      ``base_risk`` is ≥ ``_REDUNDANT_BASE_RISK_THRESHOLD``.
    """
    if graph is None or not evidence_node_ids:
        return _NOVELTY_DEFAULT_NO_EVIDENCE, []

    valid_ids: list[str] = []
    redundant_count = 0
    for nid in evidence_node_ids:
        node = graph.graph.nodes.get(nid)
        if node is None:
            continue
        valid_ids.append(nid)
        # ``type`` may be a NodeType enum or a string depending on whether the
        # graph was just-mutated (enum) or freshly deserialised (string).
        raw_type = node.get("type", "")
        node_type = getattr(raw_type, "value", str(raw_type))
        base_risk = float(node.get("base_risk", 0.0) or 0.0)
        if node_type in _REDUNDANT_NODE_TYPES or base_risk >= _REDUNDANT_BASE_RISK_THRESHOLD:
            redundant_count += 1

    if not valid_ids:
        return _NOVELTY_DEFAULT_NO_EVIDENCE, []

    novelty = 1.0 - (redundant_count / len(valid_ids))
    return max(novelty, _NOVELTY_FLOOR), valid_ids


# ---------------------------------------------------------------------------
# Mutation generator
# ---------------------------------------------------------------------------

def findings_result_to_mutations(
    findings: list[dict[str, Any]],
    *,
    person_id: str,
    graph: Any = None,
) -> list[dict[str, Any]]:
    """Convert a list of inferred FindingItem dicts into graph mutations.

    Parameters
    ----------
    findings:
        List of dicts with keys: finding_type, description, evidence,
        source_tool, confidence.
    person_id:
        The canonical PERSON node id for the current assessment target.
    """
    if not person_id:
        raise ValueError("person_id is required and cannot be empty")

    mutations: list[dict[str, Any]] = []

    for item in findings:
        finding_type = str(item.get("finding_type", "")).strip().upper()
        description = str(item.get("description", "")).strip()
        source_tool = str(item.get("source_tool", "llm_inference")).strip()
        evidence = str(item.get("evidence", "")).strip()
        confidence = float(item.get("confidence", 0.70))
        confidence = max(0.0, min(1.0, confidence))
        specificity = str(item.get("specificity", _SPECIFICITY_DEFAULT)).strip().upper()
        if specificity not in _SPECIFICITY_MULTIPLIERS:
            specificity = _SPECIFICITY_DEFAULT
        specificity_mult = _SPECIFICITY_MULTIPLIERS[specificity]
        raw_evidence_ids = item.get("evidence_node_ids") or []
        if not isinstance(raw_evidence_ids, list):
            raw_evidence_ids = []
        evidence_node_ids = [str(x).strip() for x in raw_evidence_ids if str(x).strip()]

        taxonomy_entry = FINDING_TAXONOMY.get(finding_type)
        if taxonomy_entry is None:
            import sys
            print(
                f"[WARN] finding_analyst: unknown finding_type '{finding_type}', "
                "using fallback risk.",
                file=sys.stderr,
            )
            taxonomy_base_risk = _FALLBACK_BASE_RISK
            label = finding_type or "Unknown"
        else:
            taxonomy_base_risk = float(taxonomy_entry["base_risk"])
            label = taxonomy_entry["label"]

        novelty, valid_evidence_ids = _compute_novelty(graph, evidence_node_ids)
        effective_base_risk = round(taxonomy_base_risk * specificity_mult * novelty, 4)

        node_id = finding_node_id(finding_type, description, source_tool)

        mutations.append(
            {
                "op": "add_entity",
                "node_id": node_id,
                "node_type": NodeType.FINDING.value,
                "base_risk": effective_base_risk,
                "attrs": {
                    "source": source_tool,
                    "finding_type": finding_type,
                    "label": label,
                    "description": description,
                    "evidence": evidence[:500],
                    "confidence": confidence,
                    "taxonomy_base_risk": taxonomy_base_risk,
                    "specificity": specificity,
                    "specificity_mult": specificity_mult,
                    "novelty": round(novelty, 4),
                    "evidence_node_ids": valid_evidence_ids,
                    "evidence_node_ids_raw": evidence_node_ids,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": node_id,
                "target_id": person_id,
                "edge_type": EdgeType.EXPOSES.value,
                # Confidence reflects inference certainty, NOT data sensitivity
                "confidence": confidence,
                # risk_weight is now modulated by both confidence AND novelty so
                # redundant findings have reduced propagation impact.
                "risk_weight": round(effective_base_risk * confidence, 4),
            }
        )

    return mutations
