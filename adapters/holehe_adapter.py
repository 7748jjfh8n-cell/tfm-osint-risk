"""Holehe to graph-mutation adapter.

Calibration notes
-----------------
``source_confidence`` is applied ONLY to ``social -> person`` (LINKED_TO) to
capture the identity uncertainty between the detected account and the target
person. The ``email -> social`` (CONTROLS) edge is left unmodulated because
Holehe actively verifies account existence via forgot-password flows, which
is high-certainty signal by construction.
"""

from __future__ import annotations

import json
from typing import Any

from adapters.common import normalize_platform_name, social_node_id
from osint_risk_graph import EdgeType, NodeType

EMAIL_BASE_RISK = 0.10
PERSON_BASE_RISK = 0.00

EMAIL_TO_PERSON_CONFIDENCE = 0.90
EMAIL_TO_PERSON_RISK_WEIGHT = 0.80

EMAIL_TO_SOCIAL_CONFIDENCE = 0.90
EMAIL_TO_SOCIAL_CONFIDENCE_RATE_LIMITED = 0.65
EMAIL_TO_SOCIAL_RISK_WEIGHT = 0.45

SOCIAL_TO_PERSON_CONFIDENCE = 0.80
SOCIAL_TO_PERSON_RISK_WEIGHT = 0.35

SOURCE_CONFIDENCE_HOLEHE = 0.80


def holehe_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
) -> list[dict[str, Any]]:
    """Convert Holehe output into graph mutation descriptors."""

    payload = _coerce_result_payload(result)

    email = str(payload.get("email", "")).strip().lower()
    if not email:
        raise ValueError("Holehe result must include non-empty 'email'")

    if person_id is None:
        raise ValueError("person_id is required and cannot be empty")
    person_node = str(person_id).strip()
    if not person_node:
        raise ValueError("person_id is required and cannot be empty")

    email_node = f"email:{email}"
    holehe_node = social_node_id("holehe")

    mutations: list[dict[str, Any]] = [
        {
            "op": "add_entity",
            "node_id": email_node,
            "node_type": NodeType.EMAIL.value,
            "base_risk": EMAIL_BASE_RISK,
            "attrs": {"source": "holehe"},
        },
        {
            "op": "add_entity",
            "node_id": person_node,
            "node_type": NodeType.PERSON.value,
            "base_risk": PERSON_BASE_RISK,
            "attrs": {"source": "holehe"},
        },
        {
            "op": "add_finding",
            "source_id": email_node,
            "target_id": person_node,
            "edge_type": EdgeType.CONTROLS.value,
            "confidence": EMAIL_TO_PERSON_CONFIDENCE,
            "risk_weight": EMAIL_TO_PERSON_RISK_WEIGHT,
        },
        # Hub node: all Holehe social accounts fan into this node, which
        # is the single connection point towards the person.
        {
            "op": "add_entity",
            "node_id": holehe_node,
            "node_type": NodeType.SOCIAL_ACCOUNT.value,
            "base_risk": 0.0,
            "attrs": {"source": "holehe", "platform": "holehe",
                      "source_confidence": SOURCE_CONFIDENCE_HOLEHE},
        },
        {
            "op": "add_finding",
            "source_id": holehe_node,
            "target_id": person_node,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": SOURCE_CONFIDENCE_HOLEHE,
            "risk_weight": round(SOURCE_CONFIDENCE_HOLEHE * SOCIAL_TO_PERSON_RISK_WEIGHT, 4),
        },
    ]

    platforms = payload.get("registered_platforms", [])
    if not isinstance(platforms, list):
        platforms = []

    for platform in platforms:
        if not isinstance(platform, dict):
            continue
        if not bool(platform.get("exists", False)):
            continue

        platform_name = str(platform.get("platform", "")).strip().lower()
        if not platform_name:
            continue

        canonical_platform = normalize_platform_name(platform_name)
        social_node = social_node_id(platform_name)
        rate_limited = bool(platform.get("rate_limited", False))

        mutations.append(
            {
                "op": "add_entity",
                "node_id": social_node,
                "node_type": NodeType.SOCIAL_ACCOUNT.value,
                "base_risk": 0.0,
                "attrs": {
                    "source": "holehe",
                    "platform": canonical_platform,
                    "exists": True,
                    "recovery_url": platform.get("recovery_url"),
                    "phone_recovery": platform.get("phone_recovery"),
                    "rate_limited": rate_limited,
                    "source_confidence": SOURCE_CONFIDENCE_HOLEHE,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": email_node,
                "target_id": social_node,
                "edge_type": EdgeType.CONTROLS.value,
                "confidence": (
                    EMAIL_TO_SOCIAL_CONFIDENCE_RATE_LIMITED
                    if rate_limited
                    else EMAIL_TO_SOCIAL_CONFIDENCE
                ),
                "risk_weight": EMAIL_TO_SOCIAL_RISK_WEIGHT,
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": social_node,
                "target_id": holehe_node,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": SOCIAL_TO_PERSON_CONFIDENCE,
                "risk_weight": SOCIAL_TO_PERSON_RISK_WEIGHT * SOURCE_CONFIDENCE_HOLEHE,
            }
        )

    return mutations


def _coerce_result_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        payload = json.loads(result)
        if not isinstance(payload, dict):
            raise ValueError("Holehe result JSON must decode to an object")
        return payload
    if isinstance(result, dict):
        return result
    raise ValueError("Holehe result must be a JSON string or dict")
