"""Maigret to graph-mutation adapter.

Calibration notes
-----------------
Both risk-bearing edges introduced by Maigret are modulated by a status-based
source_confidence:

* ``username -> social`` (SAME_AS): the username<->account match may be a
  false positive — someone else registered the same handle on that platform.
* ``social -> person``  (LINKED_TO): even a real account may not belong to the
  person under investigation.

Maigret's default status ``"Claimed"`` only asserts "this site reports the
username as taken"; it does NOT verify identity, which is why ``Claimed`` is
treated as moderate-low confidence (0.40) rather than high.

Domain nodes (``DOMAIN``) are intentionally NOT created: the SOCIAL_ACCOUNT
node already carries ``platform`` as an attribute, and a separate DOMAIN node
just absorbs risk flow during propagation without adding signal.

Low-popularity sites are filtered by Alexa rank (> MAIGRET_RANK_THRESHOLD).
"""

from __future__ import annotations

import json
from typing import Any

from adapters.common import normalize_platform_name, slugify, social_node_id
from osint_risk_graph import EdgeType, NodeType

USERNAME_BASE_RISK = 0.05
PERSON_BASE_RISK = 0.00

USERNAME_TO_SOCIAL_CONFIDENCE = 0.90
USERNAME_TO_SOCIAL_RISK_WEIGHT = 0.30

SOCIAL_TO_PERSON_CONFIDENCE = 0.75
SOCIAL_TO_PERSON_RISK_WEIGHT = 0.40

# Status-based source confidence.
SOURCE_CONFIDENCE_MAIGRET_HIGH = 0.85  # explicit "verified"
SOURCE_CONFIDENCE_MAIGRET_CLAIMED = 0.40  # existence confirmed, identity uncertain
SOURCE_CONFIDENCE_MAIGRET_DEFAULT = 0.50
SOURCE_CONFIDENCE_MAIGRET_LOW = 0.30  # guessed / uncertain

# Filter out low-popularity sites. sys.maxsize sentinels used by Maigret for
# sites without Alexa rank fall through this condition naturally.
MAIGRET_RANK_THRESHOLD = 1000

_UNCERTAIN_STATUS_TOKENS = (
    "guess",
    "possible",
    "suspected",
    "uncertain",
    "partial",
    "maybe",
)


def _status_source_confidence(status_label: str) -> float:
    """Map a Maigret status label to a source_confidence value.

    In Maigret, ``Claimed`` is the default status and only indicates that the
    site reports the username as existing. It does NOT verify that the account
    belongs to the target person — common usernames produce false positives.
    We therefore treat ``Claimed`` as moderate-low confidence (0.40) to reflect
    the identity-vs-existence gap documented in Maigret's own guidance.
    """

    label = slugify(status_label)
    if label == "verified":
        return SOURCE_CONFIDENCE_MAIGRET_HIGH
    if label == "claimed":
        return SOURCE_CONFIDENCE_MAIGRET_CLAIMED
    if any(token in label for token in _UNCERTAIN_STATUS_TOKENS):
        return SOURCE_CONFIDENCE_MAIGRET_LOW
    return SOURCE_CONFIDENCE_MAIGRET_DEFAULT


def maigret_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
) -> list[dict[str, Any]]:
    """Convert Maigret output into graph mutation descriptors."""

    payload = _coerce_result_payload(result)
    username = str(payload.get("username", "")).strip().lower()
    if not username:
        raise ValueError("Maigret result must include non-empty 'username'")

    if person_id is None:
        raise ValueError("person_id is required and cannot be empty")
    person_node = str(person_id).strip()
    if not person_node:
        raise ValueError("person_id is required and cannot be empty")

    username_node = f"username:{username}"
    maigret_node = social_node_id("maigret")

    mutations: list[dict[str, Any]] = [
        {
            "op": "add_entity",
            "node_id": username_node,
            "node_type": NodeType.USERNAME.value,
            "base_risk": USERNAME_BASE_RISK,
            "attrs": {"source": "maigret"},
        },
        {
            "op": "add_entity",
            "node_id": person_node,
            "node_type": NodeType.PERSON.value,
            "base_risk": PERSON_BASE_RISK,
            "attrs": {"source": "maigret"},
        },
        # Hub node: all Maigret social accounts fan into this node, which
        # is the single connection point towards the person.
        {
            "op": "add_entity",
            "node_id": maigret_node,
            "node_type": NodeType.SOCIAL_ACCOUNT.value,
            "base_risk": 0.0,
            "attrs": {"source": "maigret", "platform": "maigret",
                      "source_confidence": SOURCE_CONFIDENCE_MAIGRET_DEFAULT},
        },
        {
            "op": "add_finding",
            "source_id": maigret_node,
            "target_id": person_node,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": SOURCE_CONFIDENCE_MAIGRET_DEFAULT,
            "risk_weight": round(SOURCE_CONFIDENCE_MAIGRET_DEFAULT * SOCIAL_TO_PERSON_RISK_WEIGHT, 4),
        },
    ]

    accounts = payload.get("accounts_found", [])
    if not isinstance(accounts, list):
        accounts = []

    for account in accounts:
        if not isinstance(account, dict):
            continue

        rank = account.get("rank")
        # Drop low-reputation sites. The sys.maxsize sentinel Maigret uses for
        # sites without an Alexa rank is implicitly filtered by being > threshold;
        # popularity correlates with reputational impact and credential-reuse
        # probability, both of which feed the risk score calibration.
        if rank is not None and rank > MAIGRET_RANK_THRESHOLD:
            continue

        status = account.get("status", {})
        status_name = ""
        status_label = ""
        tags: list[str] = []
        if isinstance(status, dict):
            status_name = str(status.get("site_name", "")).strip()
            status_label = str(status.get("status", "")).strip()
            raw_tags = status.get("tags", [])
            if isinstance(raw_tags, list):
                tags = [str(tag) for tag in raw_tags]

        site_payload = account.get("site", {})
        if isinstance(site_payload, dict) and not tags:
            raw_tags = site_payload.get("tags", [])
            if isinstance(raw_tags, list):
                tags = [str(tag) for tag in raw_tags]

        site_name = status_name or _extract_site_name(site_payload)
        if not site_name:
            site_name = "unknown_site"

        url = str(account.get("url", "")).strip()
        if not url and isinstance(status, dict):
            url = str(status.get("url", "")).strip()

        platform_slug = normalize_platform_name(site_name)
        social_node = social_node_id(site_name)
        source_confidence = _status_source_confidence(status_label)

        mutations.append(
            {
                "op": "add_entity",
                "node_id": social_node,
                "node_type": NodeType.SOCIAL_ACCOUNT.value,
                "base_risk": 0.0,
                "attrs": {
                    "source": "maigret",
                    "platform": platform_slug,
                    "url": url,
                    "status": status_label,
                    "rank": rank,
                    "tags": tags,
                    "source_confidence": source_confidence,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": username_node,
                "target_id": social_node,
                "edge_type": EdgeType.SAME_AS.value,
                "confidence": USERNAME_TO_SOCIAL_CONFIDENCE,
                "risk_weight": USERNAME_TO_SOCIAL_RISK_WEIGHT * source_confidence,
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": social_node,
                "target_id": maigret_node,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": SOCIAL_TO_PERSON_CONFIDENCE,
                "risk_weight": SOCIAL_TO_PERSON_RISK_WEIGHT * source_confidence,
            }
        )

    return mutations


def _coerce_result_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        payload = json.loads(result)
        if not isinstance(payload, dict):
            raise ValueError("Maigret result JSON must decode to an object")
        return payload
    if isinstance(result, dict):
        return result
    raise ValueError("Maigret result must be a JSON string or dict")


def _extract_site_name(site_payload: Any) -> str:
    if isinstance(site_payload, str):
        return site_payload.strip()
    if isinstance(site_payload, dict):
        url_main = str(site_payload.get("urlMain", "")).strip()
        if url_main:
            from urllib.parse import urlparse

            parsed = urlparse(url_main)
            domain = parsed.netloc.strip().lower()
            if domain.startswith("www."):
                domain = domain[4:]
            if domain:
                return domain
        return str(site_payload.get("source", "")).strip()
    return ""
