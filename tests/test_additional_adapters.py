from __future__ import annotations

from adapters.ghunt_adapter import ghunt_result_to_mutations
from adapters.hibp_adapter import apply_mutations
from adapters.holehe_adapter import holehe_result_to_mutations
from adapters.maigret_adapter import maigret_result_to_mutations
from osint_risk_graph import NodeType, OSINTRiskGraph


def test_holehe_adapter_creates_social_nodes_and_links() -> None:
    payload = {
        "email": "target@example.com",
        "registered_platforms": [
            {
                "platform": "Twitter",
                "exists": True,
                "rate_limited": False,
                "recovery_url": "https://twitter.com/account/begin_password_reset",
            },
            {
                "platform": "GitHub",
                "exists": False,
                "rate_limited": False,
            },
        ],
    }

    mutations = holehe_result_to_mutations(payload, person_id="person:target")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    assert "email:target@example.com" in graph.graph.nodes
    assert "social:twitter" in graph.graph.nodes
    assert "social:github" not in graph.graph.nodes
    assert graph.graph.has_edge("email:target@example.com", "social:twitter")
    assert graph.graph.has_edge("social:twitter", "social:holehe")
    assert graph.graph.has_edge("social:holehe", "person:target")


def test_maigret_adapter_creates_username_and_social_links() -> None:
    payload = {
        "username": "TargetUser",
        "accounts_found": [
            {
                "url": "https://github.com/TargetUser",
                "status": {
                    "site_name": "GitHub",
                    "status": "Claimed",
                    "tags": ["dev"],
                },
                "rank": 1,
            }
        ],
    }

    mutations = maigret_result_to_mutations(payload, person_id="person:target")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    assert "username:targetuser" in graph.graph.nodes
    assert "social:github" in graph.graph.nodes
    assert not any(
        data.get("type") == NodeType.DOMAIN
        for _, data in graph.graph.nodes(data=True)
    )
    assert graph.graph.has_edge("username:targetuser", "social:github")
    assert graph.graph.has_edge("social:github", "social:maigret")
    assert graph.graph.has_edge("social:maigret", "person:target")


def test_ghunt_adapter_creates_google_and_service_links() -> None:
    payload = {
        "email": "target@example.com",
        "summary": {"has_data": True},
        "google_account": {
            "gaia_id": "123456789",
            "display_name": "Target",
            "linked_services": ["YouTube", "Maps"],
        },
    }

    mutations = ghunt_result_to_mutations(payload, person_id="person:target")
    graph = OSINTRiskGraph()
    apply_mutations(graph, mutations)

    assert "social:google" in graph.graph.nodes
    assert "social:google-youtube" in graph.graph.nodes
    assert "social:google-maps" in graph.graph.nodes
    assert graph.graph.has_edge("email:target@example.com", "social:google")
    assert graph.graph.has_edge("social:google", "person:target")
