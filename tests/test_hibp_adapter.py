from __future__ import annotations

import json
from pathlib import Path

import networkx as nx
import pytest

from adapters.hibp_adapter import (
    BREACH_CERTAINTY_FABRICATED,
    BREACH_CERTAINTY_RETIRED,
    BREACH_CERTAINTY_UNVERIFIED,
    BREACH_CERTAINTY_VERIFIED,
    BREACH_MEMBERSHIP_CONFIDENCE,
    RISK_WEIGHT_CRITICAL,
    RISK_WEIGHT_HIGH,
    RISK_WEIGHT_LOW,
    RISK_WEIGHT_MEDIUM,
    apply_mutations,
    compute_breach_base_risk,
    compute_breach_risk_weight,
    hibp_result_to_mutations,
)
from osint_risk_graph import EdgeType, NodeType, OSINTRiskGraph


def _load_fixture() -> dict:
    fixture_path = Path(__file__).parent / "fixtures" / "hibp_response.json"
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def test_compute_breach_risk_weight_table() -> None:
    assert compute_breach_risk_weight(["Passwords"], {}) == RISK_WEIGHT_CRITICAL
    assert compute_breach_risk_weight(["Phone numbers"], {}) == RISK_WEIGHT_HIGH
    assert compute_breach_risk_weight(["Usernames"], {}) == RISK_WEIGHT_MEDIUM
    assert compute_breach_risk_weight([], {}) == RISK_WEIGHT_LOW

    assert compute_breach_risk_weight(["Usernames"], {"IsStealerLog": True}) == RISK_WEIGHT_CRITICAL


def test_compute_breach_base_risk_table() -> None:
    assert compute_breach_base_risk({"IsVerified": True}) == BREACH_CERTAINTY_VERIFIED
    assert compute_breach_base_risk({"IsVerified": False, "IsFabricated": False}) == BREACH_CERTAINTY_UNVERIFIED
    assert compute_breach_base_risk({"IsVerified": False, "IsRetired": True}) == BREACH_CERTAINTY_RETIRED
    assert compute_breach_base_risk({"IsFabricated": True}) == BREACH_CERTAINTY_FABRICATED


def test_breach_membership_confidence_decoupled_from_occurrence_certainty() -> None:
    # Regression guard for the double-counting fix: for an unverified breach the
    # node carries reduced occurrence certainty (0.75), while the LEAKED_IN edge
    # asserts membership at full belief. The two axes must NOT collapse to the
    # same value (the old bug had certainty riding both the node and the edge,
    # so it was squared in propagation).
    payload = {
        "email": "victim@example.com",
        "breaches": [
            {
                "Name": "UnverifiedCorp",
                "DataClasses": ["Email addresses", "Usernames"],
                "IsVerified": False,
                "IsFabricated": False,
                "IsRetired": False,
            }
        ],
    }
    person_node = "person:victim@example.com"
    email_node = "email:victim@example.com"

    graph = OSINTRiskGraph()
    apply_mutations(graph, hibp_result_to_mutations(payload, person_id=person_node))

    breach_nodes = [
        n for n, d in graph.graph.nodes(data=True) if d.get("type") == NodeType.BREACH
    ]
    assert len(breach_nodes) == 1
    breach = breach_nodes[0]

    # Occurrence certainty lives on the node.
    assert graph.graph.nodes[breach]["base_risk"] == BREACH_CERTAINTY_UNVERIFIED
    # Membership belief lives on the edge, decoupled from that certainty.
    edge = graph.graph[breach][email_node]
    assert edge["type"] == EdgeType.LEAKED_IN
    assert edge["confidence"] == BREACH_MEMBERSHIP_CONFIDENCE
    assert edge["confidence"] != graph.graph.nodes[breach]["base_risk"]


def test_hibp_result_to_mutations_is_pure_and_directional() -> None:
    payload = _load_fixture()
    email = str(payload["email"]).strip().lower()
    email_node = f"email:{email}"
    person_node = "person:target"

    mutations_from_dict = hibp_result_to_mutations(payload, person_id=person_node)
    mutations_from_json = hibp_result_to_mutations(
        json.dumps(payload),
        person_id=person_node,
    )

    assert mutations_from_dict == mutations_from_json

    add_entity = [m for m in mutations_from_dict if m["op"] == "add_entity"]
    add_finding = [m for m in mutations_from_dict if m["op"] == "add_finding"]

    assert any(
        m["node_id"] == email_node and m["node_type"] == NodeType.EMAIL.value
        for m in add_entity
    )
    assert any(
        m["node_id"] == person_node and m["node_type"] == NodeType.PERSON.value
        for m in add_entity
    )
    breach_entities = [
        m
        for m in add_entity
        if m["node_id"].startswith("breach:") and m["node_type"] == NodeType.BREACH.value
    ]
    assert breach_entities
    # Fixture breaches are verified; certainty base risk should be maximal.
    assert all(m["base_risk"] == 1.0 for m in breach_entities)

    # HIBP must not create PASSWORD nodes; those are reserved for sources with
    # actual recovered material.
    assert all(m["node_type"] != NodeType.PASSWORD.value for m in add_entity)

    # Core compromise-flow semantics.
    leaked_edges = [
        m
        for m in add_finding
        if m["source_id"].startswith("breach:")
        and m["target_id"] == email_node
        and m["edge_type"] == EdgeType.LEAKED_IN.value
    ]
    assert leaked_edges
    assert any(m["risk_weight"] == RISK_WEIGHT_CRITICAL for m in leaked_edges)
    assert any(
        m["source_id"] == email_node
        and m["target_id"] == person_node
        and m["edge_type"] == EdgeType.CONTROLS.value
        for m in add_finding
    )

    # Never infer REUSES from HIBP membership alone.
    assert all(m["edge_type"] != EdgeType.REUSES.value for m in add_finding)


def test_hibp_result_to_mutations_requires_person_id() -> None:
    payload = _load_fixture()

    with pytest.raises(ValueError, match="person_id"):
        hibp_result_to_mutations(payload)

    with pytest.raises(ValueError, match="person_id"):
        hibp_result_to_mutations(payload, person_id="   ")


def test_apply_mutations_builds_graph() -> None:
    payload = _load_fixture()
    email = str(payload["email"]).strip().lower()
    email_node = f"email:{email}"
    person_node = "person:target"
    mutations = hibp_result_to_mutations(payload, person_id=person_node)

    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    assert graph.graph.number_of_nodes() > 0
    assert graph.graph.number_of_edges() > 0

    assert graph.graph.nodes[email_node]["type"] == NodeType.EMAIL
    assert graph.graph.nodes[person_node]["type"] == NodeType.PERSON

    assert graph.graph[email_node][person_node]["type"] == EdgeType.CONTROLS

    breach_nodes = [n for n, d in graph.graph.nodes(data=True) if d.get("type") == NodeType.BREACH]
    assert breach_nodes
    assert all(graph.graph.nodes[node_id]["base_risk"] == 1.0 for node_id in breach_nodes)

    password_nodes = [n for n, d in graph.graph.nodes(data=True) if d.get("type") == NodeType.PASSWORD]
    assert not password_nodes

    # At least one breach should reach the person through the graph.
    assert any(nx.has_path(graph.graph, breach, person_node) for breach in breach_nodes)

    propagated = graph.calculate_propagated_risk()
    assert propagated[person_node]["propagated_risk"] > 0.05
