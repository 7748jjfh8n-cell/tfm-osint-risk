"""HIBP to graph-mutation adapter.

This module converts HaveIBeenPwned results into graph mutations while
following the compromise-flow convention used by OSINTRiskGraph:

- Edges point from potential compromise source to impacted target.
- Example: breach -> email -> person.

Important modeling rule:
- REUSES is reserved for evidence-backed credential reuse and is never inferred
  from HIBP membership alone.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict

from adapters.common import slugify as _slugify
from osint_risk_graph import EdgeType, NodeType, OSINTRiskGraph

# ---------------------------------------------------------------------------
# Tunable risk-weight table
# ---------------------------------------------------------------------------

RISK_WEIGHT_CRITICAL = 0.95
RISK_WEIGHT_HIGH = 0.75
RISK_WEIGHT_MEDIUM = 0.55
RISK_WEIGHT_LOW = 0.35

_CRITICAL_DATA_CLASSES = {
    "passwords",
    "password hints",
    "password hashes",
    "authentication tokens",
    "auth tokens",
    "credit cards",
    "bank account numbers",
    "social security numbers",
    "passport numbers",
}

_HIGH_DATA_CLASSES = {
    "phone numbers",
    "dates of birth",
    "physical addresses",
    "names",
    "geographic locations",
}

_MEDIUM_DATA_CLASSES = {
    "email addresses",
    "usernames",
    "ip addresses",
    "device information",
    "genders",
    "spoken languages",
}

# Conservative defaults for person/account pivot edges.
EMAIL_BASE_RISK = 0.10
PERSON_BASE_RISK = 0.00
EMAIL_TO_PERSON_CONFIDENCE = 0.90
EMAIL_TO_PERSON_RISK_WEIGHT = 0.80

# Breach-node base-risk defaults: certainty that the breach actually occurred
# ("did this breach happen?"). This is the breach NODE's base_risk, kept
# separate from both the edge membership confidence (below) and the edge
# risk_weight (severity), so the occurrence certainty enters propagation exactly
# once (through the node) and is not double-counted on the LEAKED_IN edge.
BREACH_CERTAINTY_VERIFIED = 1.00
BREACH_CERTAINTY_UNVERIFIED = 0.75
BREACH_CERTAINTY_FABRICATED = 0.10
BREACH_CERTAINTY_RETIRED = 0.60

# Membership confidence for the breach -> email LEAKED_IN edge: "is this email
# in this breach?". HIBP is a membership index, so when it returns a breach for
# a queried address it asserts membership by construction; we model that belief
# as ~1.0. This is deliberately decoupled from the breach node's base_risk
# above ("is the breach real?"): the occurrence certainty belongs to the node,
# the membership belief belongs to the edge. Tunable (e.g. lower it to leave
# headroom for index noise) without re-touching the certainty/severity axes.
BREACH_MEMBERSHIP_CONFIDENCE = 1.00


class AddEntityMutation(TypedDict):
    """Descriptor for adding/updating a graph node."""

    op: Literal["add_entity"]
    node_id: str
    node_type: str
    base_risk: float
    attrs: dict[str, Any]


class AddFindingMutation(TypedDict):
    """Descriptor for adding/updating a graph edge."""

    op: Literal["add_finding"]
    source_id: str
    target_id: str
    edge_type: str
    confidence: float
    risk_weight: float


GraphMutation = AddEntityMutation | AddFindingMutation


def compute_breach_risk_weight(data_classes: list[str], flags: dict[str, Any]) -> float:
    """Map HIBP breach classes and flags to a tunable edge risk weight.

    Priority order:
    1) Critical data classes or stealer/malware context -> CRITICAL.
    2) High-sensitivity PII classes -> HIGH.
    3) Medium classes (identity correlation surface) -> MEDIUM.
    4) Otherwise -> LOW.

    Parameters
    ----------
    data_classes:
        HIBP DataClasses list.
    flags:
        Breach metadata flags (for example IsStealerLog, IsMalware, IsSensitive).

    Returns
    -------
    float
        Risk weight in [0, 1].
    """

    normalized = {_normalize_data_class(item) for item in data_classes}

    if flags.get("IsStealerLog") or flags.get("IsMalware"):
        return RISK_WEIGHT_CRITICAL

    if normalized & _CRITICAL_DATA_CLASSES:
        return RISK_WEIGHT_CRITICAL
    if normalized & _HIGH_DATA_CLASSES:
        return RISK_WEIGHT_HIGH
    if normalized & _MEDIUM_DATA_CLASSES:
        return RISK_WEIGHT_MEDIUM

    if flags.get("IsSensitive"):
        return RISK_WEIGHT_HIGH

    return RISK_WEIGHT_LOW


def compute_breach_base_risk(flags: dict[str, Any]) -> float:
    """Derive breach-node base risk from certainty-of-occurrence flags.

    This is the breach node's occurrence certainty ("did this breach happen?").
    It is one of three deliberately separate axes in the model:

    - occurrence certainty -> breach node ``base_risk`` (this function),
    - membership belief     -> LEAKED_IN edge ``confidence``
      (``BREACH_MEMBERSHIP_CONFIDENCE``, ~1.0; HIBP asserts membership),
    - downstream severity   -> LEAKED_IN edge ``risk_weight``
      (``compute_breach_risk_weight``).

    Keeping occurrence certainty on the node (and out of the edge confidence)
    is what stops the certainty from being squared in propagation, while the
    attack-path scorer reinjects it once at the head of each chain.
    """

    if flags.get("IsFabricated"):
        return BREACH_CERTAINTY_FABRICATED
    if flags.get("IsRetired") and not flags.get("IsVerified"):
        return BREACH_CERTAINTY_RETIRED
    if flags.get("IsVerified"):
        return BREACH_CERTAINTY_VERIFIED
    return BREACH_CERTAINTY_UNVERIFIED


def hibp_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
) -> list[GraphMutation]:
    """Convert a HIBP result payload into graph mutation descriptors.

    The output is deterministic and side-effect free so it can be unit-tested
    independently from graph state updates.
    """

    payload = _coerce_result_payload(result)

    email = str(payload.get("email", "")).strip().lower()
    if not email:
        raise ValueError("HIBP result must include non-empty 'email'")

    email_node = f"email:{email}"
    if person_id is None:
        raise ValueError("person_id is required and cannot be empty")

    person_node = str(person_id).strip()
    if not person_node:
        raise ValueError("person_id is required and cannot be empty")

    breaches = payload.get("breaches", [])
    if not isinstance(breaches, list):
        breaches = []

    # Only claim "hibp" provenance for the email/person nodes when HIBP actually
    # found a breach. A clean lookup on an email that another tool discovered
    # (e.g. a GitHub commit-author address) must NOT overwrite that tool's
    # provenance, or the graph would mis-colour the node as "breach exposure"
    # despite there being no breach. With no breach we still emit the nodes/edge
    # (idempotent, keeps the email->person link) but omit "source", so the node
    # merge preserves whatever provenance was already there.
    node_attrs: dict[str, Any] = {"source": "hibp"} if breaches else {}

    mutations: list[GraphMutation] = [
        {
            "op": "add_entity",
            "node_id": email_node,
            "node_type": NodeType.EMAIL.value,
            "base_risk": EMAIL_BASE_RISK,
            "attrs": dict(node_attrs),
        },
        {
            "op": "add_entity",
            "node_id": person_node,
            "node_type": NodeType.PERSON.value,
            "base_risk": PERSON_BASE_RISK,
            "attrs": dict(node_attrs),
        },
        {
            "op": "add_finding",
            "source_id": email_node,
            "target_id": person_node,
            "edge_type": EdgeType.CONTROLS.value,
            "confidence": EMAIL_TO_PERSON_CONFIDENCE,
            "risk_weight": EMAIL_TO_PERSON_RISK_WEIGHT,
        },
    ]

    for breach in breaches:
        if not isinstance(breach, dict):
            continue

        breach_name = str(
            breach.get("Name")
            or breach.get("Title")
            or breach.get("Domain")
            or "unknown_breach"
        )
        breach_slug = _slugify(breach_name)
        breach_node = f"breach:{breach_slug}"

        raw_data_classes = breach.get("DataClasses", [])
        data_classes = [str(item) for item in raw_data_classes if isinstance(item, str)]

        flags = {
            "IsVerified": bool(breach.get("IsVerified", False)),
            "IsFabricated": bool(breach.get("IsFabricated", False)),
            "IsRetired": bool(breach.get("IsRetired", False)),
            "IsSensitive": bool(breach.get("IsSensitive", False)),
            "IsStealerLog": bool(breach.get("IsStealerLog", False)),
            "IsMalware": bool(breach.get("IsMalware", False)),
        }

        breach_base_risk = compute_breach_base_risk(flags)
        breach_risk_weight = compute_breach_risk_weight(data_classes, flags)

        mutations.append(
            {
                "op": "add_entity",
                "node_id": breach_node,
                "node_type": NodeType.BREACH.value,
                "base_risk": breach_base_risk,
                "attrs": {
                    "source": "hibp",
                    "name": breach_name,
                    "domain": breach.get("Domain", ""),
                    "breach_date": breach.get("BreachDate", ""),
                    "data_classes": data_classes,
                    **flags,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": breach_node,
                "target_id": email_node,
                "edge_type": EdgeType.LEAKED_IN.value,
                # Membership belief ("is this email in this breach?"), asserted
                # by the HIBP index. Decoupled from the breach's occurrence
                # certainty (the node base_risk) so certainty is not squared in
                # propagation; the attack-path scorer reinjects node certainty.
                "confidence": BREACH_MEMBERSHIP_CONFIDENCE,
                "risk_weight": breach_risk_weight,
            }
        )

    return mutations


def apply_mutations(graph: OSINTRiskGraph, mutations: list[GraphMutation]) -> None:
    """Apply mutation descriptors to a concrete OSINTRiskGraph instance.

    When an ``add_entity`` mutation targets a node that already exists, the
    ``source`` attribute is unioned into a ``sources`` list so we keep
    provenance from every tool that independently surfaced the same entity.
    Edge corroboration (probabilistic OR on confidence) is handled inside
    :meth:`OSINTRiskGraph.add_finding`.
    """

    for mutation in mutations:
        op = mutation.get("op")

        if op == "add_entity":
            attrs = dict(mutation.get("attrs", {}))
            node_id = mutation["node_id"]

            # Multi-source provenance: append the new source to any
            # existing ``sources`` list on the node (case-insensitive dedup).
            new_source = attrs.get("source")
            if new_source:
                existing = graph.graph.nodes.get(node_id, {}) or {}
                existing_sources = existing.get("sources") or []
                if not isinstance(existing_sources, list):
                    existing_sources = [existing_sources]
                # Seed the list with whatever was there + any previous singular source.
                pool: list[str] = list(existing_sources)
                prior_single = existing.get("source")
                if prior_single and prior_single not in pool:
                    pool.append(prior_single)
                if new_source not in pool:
                    pool.append(new_source)
                attrs["sources"] = pool

            graph.add_entity(
                node_id=node_id,
                node_type=NodeType(mutation["node_type"]),
                base_risk=float(mutation["base_risk"]),
                **attrs,
            )
            continue

        if op == "add_finding":
            graph.add_finding(
                source_id=mutation["source_id"],
                target_id=mutation["target_id"],
                edge_type=EdgeType(mutation["edge_type"]),
                confidence=float(mutation["confidence"]),
                risk_weight=float(mutation["risk_weight"]),
            )
            continue

        raise ValueError(f"Unsupported mutation operation: {op}")


def _coerce_result_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        parsed = json.loads(result)
        if not isinstance(parsed, dict):
            raise ValueError("HIBP result JSON must decode to an object")
        return parsed

    if isinstance(result, dict):
        return result

    raise ValueError("HIBP result must be a JSON string or dict")


def _normalize_data_class(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())
