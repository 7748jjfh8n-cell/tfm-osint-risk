from __future__ import annotations

import json

import pytest

from osint_risk_graph import (
    EdgeType,
    NodeNotFoundError,
    NodeType,
    OSINTRiskGraph,
)


def test_linear_chain_propagation() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("breach:x", NodeType.BREACH, base_risk=0.9)
    graph.add_entity("email:a", NodeType.EMAIL, base_risk=0.0)
    graph.add_entity("person:t", NodeType.PERSON, base_risk=0.0)

    graph.add_finding("breach:x", "email:a", EdgeType.LEAKED_IN, confidence=1.0, risk_weight=1.0)
    graph.add_finding("email:a", "person:t", EdgeType.CONTROLS, confidence=1.0, risk_weight=1.0)

    result = graph.calculate_propagated_risk(decay_factor=0.5, epsilon=1e-10)

    assert result["breach:x"]["propagated_risk"] == pytest.approx(0.9, rel=1e-6)
    assert result["email:a"]["propagated_risk"] == pytest.approx(0.45, rel=1e-6)
    assert result["person:t"]["propagated_risk"] == pytest.approx(0.225, rel=1e-6)


def test_multiple_predecessors_probabilistic_combination() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("u1", NodeType.USERNAME, base_risk=0.5)
    graph.add_entity("u2", NodeType.USERNAME, base_risk=0.4)
    graph.add_entity("person:t", NodeType.PERSON, base_risk=0.1)

    graph.add_finding("u1", "person:t", EdgeType.LINKED_TO, confidence=1.0, risk_weight=1.0)
    graph.add_finding("u2", "person:t", EdgeType.LINKED_TO, confidence=1.0, risk_weight=0.5)

    result = graph.calculate_propagated_risk(decay_factor=1.0, epsilon=1e-10)

    # 1 - (1-0.1)*(1-0.5)*(1-0.2) = 0.64
    assert result["person:t"]["propagated_risk"] == pytest.approx(0.64, rel=1e-6)

    contributors = result["person:t"]["top_contributors"]
    assert contributors[0][0] == "u1"
    assert contributors[1][0] == "u2"
    assert contributors[0][1] > contributors[1][1]


def test_cycle_converges_to_fixed_point() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("email:a", NodeType.EMAIL, base_risk=0.2)
    graph.add_entity("password:p", NodeType.PASSWORD, base_risk=0.0)

    graph.add_finding("email:a", "password:p", EdgeType.LINKED_TO, confidence=1.0, risk_weight=1.0)
    graph.add_finding("password:p", "email:a", EdgeType.CONTROLS, confidence=1.0, risk_weight=1.0)

    result = graph.calculate_propagated_risk(decay_factor=0.6, epsilon=1e-12, max_iterations=500)

    # Fixed point from:
    # b = 0.6*a
    # a = 1 - (1-0.2)*(1-0.6*b)
    assert result["email:a"]["propagated_risk"] == pytest.approx(0.2808988764, rel=1e-6)
    assert result["password:p"]["propagated_risk"] == pytest.approx(0.1685393258, rel=1e-6)


def test_critical_attack_paths_ranked_by_probability() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("seed1", NodeType.PASSWORD, base_risk=1.0)
    graph.add_entity("seed2", NodeType.USERNAME, base_risk=1.0)
    graph.add_entity("email", NodeType.EMAIL)
    graph.add_entity("social", NodeType.SOCIAL_ACCOUNT)
    graph.add_entity("person", NodeType.PERSON)

    graph.add_finding("seed1", "email", EdgeType.LINKED_TO, confidence=0.9, risk_weight=0.9)  # 0.81
    graph.add_finding("email", "person", EdgeType.CONTROLS, confidence=0.8, risk_weight=0.9)   # 0.72
    graph.add_finding("seed1", "person", EdgeType.LINKED_TO, confidence=0.4, risk_weight=0.8)   # 0.32

    graph.add_finding("seed2", "social", EdgeType.LINKED_TO, confidence=0.95, risk_weight=0.9)  # 0.855
    graph.add_finding("social", "person", EdgeType.CONTROLS, confidence=0.7, risk_weight=0.8)   # 0.56
    graph.add_finding("seed2", "person", EdgeType.LINKED_TO, confidence=0.0, risk_weight=1.0)   # blocked

    paths = graph.get_critical_attack_paths(["seed1", "seed2"], target_id="person", k=2)

    assert len(paths) == 2
    assert paths[0]["path"] == ["seed1", "email", "person"]
    assert paths[0]["total_probability"] == pytest.approx(0.81 * 0.72, rel=1e-6)

    assert paths[1]["path"] == ["seed2", "social", "person"]
    assert paths[1]["total_probability"] == pytest.approx(0.855 * 0.56, rel=1e-6)


def test_attack_path_probability_scales_with_head_certainty() -> None:
    # Two breaches with identical LEAKED_IN edges but different occurrence
    # certainty (node base_risk). Path probability must scale linearly with the
    # head certainty: it is reinjected once at the head, NOT carried by the edge
    # confidence (which would double-count it in propagation).
    graph = OSINTRiskGraph()
    graph.add_entity("breach:verified", NodeType.BREACH, base_risk=1.0)
    graph.add_entity("breach:unverified", NodeType.BREACH, base_risk=0.5)
    graph.add_entity("email", NodeType.EMAIL, base_risk=0.1)
    graph.add_entity("person", NodeType.PERSON)

    graph.add_finding("breach:verified", "email", EdgeType.LEAKED_IN, confidence=1.0, risk_weight=0.9)
    graph.add_finding("breach:unverified", "email", EdgeType.LEAKED_IN, confidence=1.0, risk_weight=0.9)
    graph.add_finding("email", "person", EdgeType.CONTROLS, confidence=0.9, risk_weight=0.8)

    paths = graph.get_critical_attack_paths(
        ["breach:verified", "breach:unverified"], target_id="person", k=2
    )
    by_head = {p["path"][0]: p["total_probability"] for p in paths}
    assert set(by_head) == {"breach:verified", "breach:unverified"}

    edge_chain = (1.0 * 0.9) * (0.9 * 0.8)
    assert by_head["breach:verified"] == pytest.approx(1.0 * edge_chain, rel=1e-6)
    assert by_head["breach:unverified"] == pytest.approx(0.5 * edge_chain, rel=1e-6)
    # The verified breach must outrank the otherwise-identical unverified one.
    assert paths[0]["path"][0] == "breach:verified"


def test_add_finding_raises_for_missing_nodes() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("email", NodeType.EMAIL)

    with pytest.raises(NodeNotFoundError):
        graph.add_finding(
            source_id="email",
            target_id="missing",
            edge_type=EdgeType.LINKED_TO,
            confidence=0.8,
            risk_weight=0.8,
        )


def test_state_dict_round_trip() -> None:
    graph = OSINTRiskGraph()
    graph.add_entity("breach:shotbow", NodeType.BREACH, base_risk=0.85, source="hibp")
    graph.add_entity("email:alice@example.com", NodeType.EMAIL, base_risk=0.2)
    graph.add_entity("person:alice@example.com", NodeType.PERSON, base_risk=0.1)

    graph.add_finding(
        "breach:shotbow",
        "email:alice@example.com",
        EdgeType.LEAKED_IN,
        confidence=1.0,
        risk_weight=0.9,
    )
    graph.add_finding(
        "email:alice@example.com",
        "person:alice@example.com",
        EdgeType.CONTROLS,
        confidence=0.9,
        risk_weight=0.8,
    )

    payload = graph.to_state_dict()

    # Checkpoint/debug payload must be JSON serializable.
    json.dumps(payload)

    rebuilt = OSINTRiskGraph.from_state_dict(payload)

    assert set(rebuilt.graph.nodes) == set(graph.graph.nodes)
    assert set(rebuilt.graph.edges) == set(graph.graph.edges)

    assert rebuilt.graph.nodes["breach:shotbow"]["type"] == NodeType.BREACH
    assert rebuilt.graph.nodes["breach:shotbow"]["base_risk"] == pytest.approx(0.85)
    assert rebuilt.graph.nodes["breach:shotbow"]["source"] == "hibp"

    assert rebuilt.graph["email:alice@example.com"]["person:alice@example.com"]["type"] == EdgeType.CONTROLS
    assert rebuilt.graph["email:alice@example.com"]["person:alice@example.com"]["confidence"] == pytest.approx(0.9)
    assert rebuilt.graph["email:alice@example.com"]["person:alice@example.com"]["risk_weight"] == pytest.approx(0.8)
