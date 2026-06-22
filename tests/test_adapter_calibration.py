"""Calibration tests for OSINT tool adapters.

Cover:
- Maigret status-based source_confidence mapping.
- Maigret Alexa-rank filter.
- Removal of DOMAIN nodes from Maigret output.
- Edge directionality (compromise-flow) across all adapters.
- Cross-adapter deduplication of SOCIAL_ACCOUNT nodes on the same platform.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.ghunt_adapter import ghunt_result_to_mutations
from adapters.hibp_adapter import apply_mutations
from adapters.holehe_adapter import holehe_result_to_mutations
from adapters.maigret_adapter import (
    MAIGRET_RANK_THRESHOLD,
    SOURCE_CONFIDENCE_MAIGRET_CLAIMED,
    SOURCE_CONFIDENCE_MAIGRET_DEFAULT,
    SOURCE_CONFIDENCE_MAIGRET_HIGH,
    SOURCE_CONFIDENCE_MAIGRET_LOW,
    _status_source_confidence,
    maigret_result_to_mutations,
)
from osint_risk_graph import EdgeType, NodeType, OSINTRiskGraph

FIXTURES = Path(__file__).parent / "fixtures"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Task 6: status-based source_confidence for Maigret
# ---------------------------------------------------------------------------

def test_maigret_claimed_is_low_confidence() -> None:
    assert _status_source_confidence("Claimed") == SOURCE_CONFIDENCE_MAIGRET_CLAIMED
    assert _status_source_confidence("Claimed") == 0.40


def test_maigret_verified_is_high_confidence() -> None:
    assert _status_source_confidence("Verified") == SOURCE_CONFIDENCE_MAIGRET_HIGH
    assert _status_source_confidence("Verified") == 0.85


def test_maigret_guess_like_labels_are_low() -> None:
    for label in ("Possible", "suspected", "Uncertain", "guessed", "maybe"):
        assert _status_source_confidence(label) == SOURCE_CONFIDENCE_MAIGRET_LOW


def test_maigret_unknown_label_is_default() -> None:
    assert _status_source_confidence("Something else") == SOURCE_CONFIDENCE_MAIGRET_DEFAULT


# ---------------------------------------------------------------------------
# No DOMAIN nodes from Maigret on the real payload
# ---------------------------------------------------------------------------

def test_maigret_real_payload_produces_no_domain_nodes() -> None:
    payload = _load("maigret_response.json")
    mutations = maigret_result_to_mutations(payload, person_id="person:test")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    domain_nodes = [
        nid
        for nid, data in graph.graph.nodes(data=True)
        if data.get("type") == NodeType.DOMAIN
    ]
    assert domain_nodes == []


# ---------------------------------------------------------------------------
# Rank-based filter
# ---------------------------------------------------------------------------

def test_maigret_rank_filter_reduces_social_accounts() -> None:
    payload = _load("maigret_response.json")
    mutations = maigret_result_to_mutations(payload, person_id="person:test")

    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    socials = [
        (nid, data)
        for nid, data in graph.graph.nodes(data=True)
        if data.get("type") == NodeType.SOCIAL_ACCOUNT and data.get("source") == "maigret"
    ]
    # Real payload has 8 accounts; rank > 1000 drops Minecraft (1635),
    # Vivino (14969), and 2 sys.maxsize sentinels — leaves 4.
    assert 3 <= len(socials) <= 5

    for _, data in socials:
        rank = data.get("rank")
        if rank is not None:
            assert rank <= MAIGRET_RANK_THRESHOLD


# ---------------------------------------------------------------------------
# Edge directionality (compromise flow)
# ---------------------------------------------------------------------------

def test_maigret_edge_directionality() -> None:
    payload = _load("maigret_response.json")
    mutations = maigret_result_to_mutations(payload, person_id="person:test")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    username_node = f"username:{payload['username'].lower()}"
    assert username_node in graph.graph.nodes

    for src, dst, data in graph.graph.edges(data=True):
        edge_type = data["type"]
        if edge_type == EdgeType.SAME_AS:
            # username -> social
            assert src == username_node
            assert graph.graph.nodes[dst]["type"] == NodeType.SOCIAL_ACCOUNT
        elif edge_type == EdgeType.LINKED_TO:
            # social -> maigret hub, or maigret hub -> person
            assert graph.graph.nodes[src]["type"] == NodeType.SOCIAL_ACCOUNT
            assert graph.graph.nodes[dst]["type"] in (NodeType.SOCIAL_ACCOUNT, NodeType.PERSON)


def test_holehe_edge_directionality() -> None:
    payload = _load("holehe_response.json")
    mutations = holehe_result_to_mutations(payload, person_id="person:test")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    email_node = f"email:{payload['email'].lower()}"
    for src, dst, data in graph.graph.edges(data=True):
        edge_type = data["type"]
        if edge_type == EdgeType.CONTROLS:
            # email -> social OR email -> person
            assert src == email_node
            assert graph.graph.nodes[dst]["type"] in (
                NodeType.SOCIAL_ACCOUNT,
                NodeType.PERSON,
            )
        elif edge_type == EdgeType.LINKED_TO:
            # social -> holehe hub, or holehe hub -> person
            assert graph.graph.nodes[src]["type"] == NodeType.SOCIAL_ACCOUNT
            assert graph.graph.nodes[dst]["type"] in (NodeType.SOCIAL_ACCOUNT, NodeType.PERSON)


def test_ghunt_edge_directionality() -> None:
    payload = {
        "email": "target@example.com",
        "summary": {"has_data": True},
        "google_account": {"linked_services": ["YouTube"]},
    }
    mutations = ghunt_result_to_mutations(payload, person_id="person:test")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    email_node = "email:target@example.com"
    google_node = "social:google"

    # email -> google (CONTROLS), email -> person (CONTROLS), google -> person (LINKED_TO)
    # google -> service (CONTROLS), service -> person (LINKED_TO)
    assert graph.graph.has_edge(email_node, google_node)
    assert graph.graph[email_node][google_node]["type"] == EdgeType.CONTROLS
    assert graph.graph.has_edge(google_node, "person:test")
    assert graph.graph[google_node]["person:test"]["type"] == EdgeType.LINKED_TO
    assert graph.graph.has_edge(google_node, "social:google-youtube")
    assert graph.graph[google_node]["social:google-youtube"]["type"] == EdgeType.CONTROLS
    assert graph.graph.has_edge("social:google-youtube", "person:test")


# ---------------------------------------------------------------------------
# Cross-adapter deduplication on the same platform
# ---------------------------------------------------------------------------

def test_github_dedup_across_maigret_and_holehe() -> None:
    maigret_payload = {
        "username": "testuser",
        "accounts_found": [
            {
                "url": "https://github.com/testuser",
                "status": {"site_name": "GitHub", "status": "Claimed"},
                "rank": 10,
            }
        ],
    }
    holehe_payload = {
        "email": "test@example.com",
        "registered_platforms": [
            {
                "platform": "github",
                "exists": True,
                "rate_limited": False,
            }
        ],
    }

    graph = OSINTRiskGraph()
    apply_mutations(graph, maigret_result_to_mutations(maigret_payload, person_id="person:x"))
    apply_mutations(graph, holehe_result_to_mutations(holehe_payload, person_id="person:x"))

    github_nodes = [
        nid for nid in graph.graph.nodes if nid.startswith("social:github")
    ]
    # Exactly one node social:github — no social:github:* variants.
    assert github_nodes == ["social:github"]

    # Both username and email have edges into the single github node.
    assert graph.graph.has_edge("username:testuser", "social:github")
    assert graph.graph.has_edge("email:test@example.com", "social:github")
