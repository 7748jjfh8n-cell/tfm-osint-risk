"""Multi-tool integration tests: HIBP + Holehe + Maigret + GHunt.

The test applies all four adapters against the real payloads captured from
a live run and asserts structural properties of the resulting graph plus the
propagated-risk scoring on the PERSON node.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adapters.ghunt_adapter import ghunt_result_to_mutations
from adapters.hibp_adapter import apply_mutations, hibp_result_to_mutations
from adapters.holehe_adapter import holehe_result_to_mutations
from adapters.maigret_adapter import maigret_result_to_mutations
from osint_risk_graph import NodeType, OSINTRiskGraph

FIXTURES = Path(__file__).parent / "fixtures"
PERSON_ID = "person:anonymous@gmail.com"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _build_full_graph() -> OSINTRiskGraph:
    graph = OSINTRiskGraph()
    apply_mutations(graph, hibp_result_to_mutations(_load("hibp_response_real.json"), person_id=PERSON_ID))
    apply_mutations(graph, holehe_result_to_mutations(_load("holehe_response.json"), person_id=PERSON_ID))
    apply_mutations(graph, maigret_result_to_mutations(_load("maigret_response.json"), person_id=PERSON_ID))
    apply_mutations(graph, ghunt_result_to_mutations(_load("ghunt_response.json"), person_id=PERSON_ID))
    return graph


def test_no_domain_nodes_in_full_graph() -> None:
    graph = _build_full_graph()
    domain_nodes = [
        nid for nid, data in graph.graph.nodes(data=True) if data.get("type") == NodeType.DOMAIN
    ]
    assert domain_nodes == []


def test_no_social_duplication_after_dedup() -> None:
    graph = _build_full_graph()
    social_ids = [
        nid for nid, data in graph.graph.nodes(data=True)
        if data.get("type") == NodeType.SOCIAL_ACCOUNT
    ]
    # All social ids must match exactly the canonical pattern social:<slug>
    # with no trailing username/email suffix.
    for nid in social_ids:
        parts = nid.split(":")
        assert len(parts) == 2, f"duplicated/suffixed social id detected: {nid}"
        assert parts[0] == "social"

    # And they must be unique.
    assert len(set(social_ids)) == len(social_ids)


def test_person_propagated_risk_in_calibrated_range() -> None:
    graph = _build_full_graph()
    risks = graph.calculate_propagated_risk()
    person_risk = risks[PERSON_ID]["propagated_risk"]
    # Baseline before calibration was 0.53 with mis-weighted Maigret "Claimed".
    # After source_confidence + rank filter + dedup, we expect [0.35, 0.55].
    assert 0.35 <= person_risk <= 0.55, f"person_risk={person_risk}"


def test_social_vs_email_contribution_ratio_is_reduced() -> None:
    """Email must dominate social contributions in top-contributors of PERSON.

    We compute the marginal contributions of all predecessors of the PERSON
    node (email:*, social:*) and assert that the social/email ratio is below
    a defensible threshold. Prior to calibration, Maigret injected 8 Claimed
    sites with an inflated source_confidence, inflating the social share.
    """

    graph = _build_full_graph()
    risks = graph.calculate_propagated_risk()

    decay = 0.6  # default used in risk_scorer_node
    base = float(graph.graph.nodes[PERSON_ID]["base_risk"])

    predecessors = list(graph.graph.predecessors(PERSON_ID))
    assert predecessors, "PERSON node has no predecessors"

    channel_terms: dict[str, float] = {}
    for pred in predecessors:
        edge = graph.graph[pred][PERSON_ID]
        term = (
            decay
            * risks[pred]["propagated_risk"]
            * float(edge["confidence"])
            * float(edge["risk_weight"])
        )
        channel_terms[pred] = max(0.0, min(1.0, term))

    combined_survival = 1.0 - base
    for term in channel_terms.values():
        combined_survival *= 1.0 - term
    combined_risk = 1.0 - combined_survival

    def marginal(pred: str) -> float:
        survival_without = 1.0 - base
        for other, term in channel_terms.items():
            if other == pred:
                continue
            survival_without *= 1.0 - term
        return max(0.0, combined_risk - (1.0 - survival_without))

    email_contrib = sum(marginal(p) for p in predecessors if p.startswith("email:"))
    social_contrib = sum(marginal(p) for p in predecessors if p.startswith("social:"))

    assert email_contrib > 0
    ratio = social_contrib / email_contrib
    # After calibration, social channel must not dominate: the 0.5 bound is
    # intentionally generous and still far from the pre-fix regime.
    assert ratio < 0.5, f"social/email contribution ratio too high: {ratio}"


def test_top_attack_path_starts_at_source_ends_at_person() -> None:
    graph = _build_full_graph()

    seeds = []
    for nid, data in graph.graph.nodes(data=True):
        if data.get("type") in (NodeType.BREACH, NodeType.USERNAME, NodeType.EMAIL):
            seeds.append(nid)

    paths = graph.get_critical_attack_paths(compromised_seeds=seeds, target_id=PERSON_ID, k=3)
    assert paths, "expected at least one attack path"

    top = paths[0]
    assert top["path"][-1] == PERSON_ID
    head = top["path"][0]
    assert (
        head.startswith("breach:")
        or head.startswith("username:")
        or head.startswith("email:")
    ), f"unexpected head of top attack path: {head}"


# ---------------------------------------------------------------------------
# Task 8 — discrimination / minimal case
# ---------------------------------------------------------------------------

def test_minimal_clean_case_has_low_person_risk() -> None:
    clean_person = "person:clean@test.com"

    clean_hibp = {"email": "clean@test.com", "breaches": []}
    clean_holehe = {"email": "clean@test.com", "registered_platforms": []}
    clean_maigret = {"username": "unique-usr-xyz123", "accounts_found": []}
    clean_ghunt = {
        "email": "clean@test.com",
        "summary": {"has_data": False},
        "google_account": {},
    }

    graph = OSINTRiskGraph()
    apply_mutations(graph, hibp_result_to_mutations(clean_hibp, person_id=clean_person))
    apply_mutations(graph, holehe_result_to_mutations(clean_holehe, person_id=clean_person))
    apply_mutations(graph, maigret_result_to_mutations(clean_maigret, person_id=clean_person))
    apply_mutations(graph, ghunt_result_to_mutations(clean_ghunt, person_id=clean_person))

    risks = graph.calculate_propagated_risk()
    person_risk = risks[clean_person]["propagated_risk"]
    assert person_risk < 0.15, f"clean profile person_risk too high: {person_risk}"
