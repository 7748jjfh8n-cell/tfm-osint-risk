"""Mayssamadjen67@gmail.com Smoke test for the OSINT adapter calibration.

Not a pytest file. Runs directly:

    python tests/smoke_test_adapters.py

Prints counts, per-adapter op/node/edge distribution, calibration constants,
propagated risks on the key nodes and the social/email contribution ratio
on the PERSON node.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.ghunt_adapter import ghunt_result_to_mutations  # noqa: E402
from adapters.hibp_adapter import apply_mutations, hibp_result_to_mutations  # noqa: E402
from adapters.holehe_adapter import holehe_result_to_mutations  # noqa: E402
from adapters.maigret_adapter import (  # noqa: E402
    _status_source_confidence,
    maigret_result_to_mutations,
)
from osint_risk_graph import NodeType, OSINTRiskGraph  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"
PERSON_ID = "person:anonymous@gmail.com"


def _load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _summarize_mutations(label: str, mutations: list[dict]) -> None:
    op_node_counter: Counter = Counter()
    op_edge_counter: Counter = Counter()
    for m in mutations:
        op = m.get("op")
        if op == "add_entity":
            op_node_counter[(op, m.get("node_type"))] += 1
        elif op == "add_finding":
            op_edge_counter[(op, m.get("edge_type"))] += 1

    print(f"[{label}] nodes by type: {dict(op_node_counter)}")
    print(f"[{label}] edges by type: {dict(op_edge_counter)}")


def main() -> None:
    print("=" * 72)
    print("OSINT ADAPTER SMOKE TEST")
    print("=" * 72)

    hibp_payload = _load("hibp_response_real.json")
    holehe_payload = _load("holehe_response.json")
    maigret_payload = _load("maigret_response.json")
    ghunt_payload = _load("ghunt_response.json")

    hibp_mut = hibp_result_to_mutations(hibp_payload, person_id=PERSON_ID)
    holehe_mut = holehe_result_to_mutations(holehe_payload, person_id=PERSON_ID)
    maigret_mut = maigret_result_to_mutations(maigret_payload, person_id=PERSON_ID)
    ghunt_mut = ghunt_result_to_mutations(ghunt_payload, person_id=PERSON_ID)

    _summarize_mutations("HIBP", hibp_mut)
    _summarize_mutations("Holehe", holehe_mut)
    _summarize_mutations("Maigret", maigret_mut)
    _summarize_mutations("GHunt", ghunt_mut)

    graph = OSINTRiskGraph()
    apply_mutations(graph, hibp_mut)
    apply_mutations(graph, holehe_mut)
    apply_mutations(graph, maigret_mut)
    apply_mutations(graph, ghunt_mut)

    print()
    print("-" * 72)
    print("GRAPH SUMMARY")
    print("-" * 72)

    node_type_counter: Counter = Counter()
    for _, data in graph.graph.nodes(data=True):
        node_type_counter[data.get("type")] += 1
    print(f"Total nodes: {graph.graph.number_of_nodes()}")
    print(f"Total edges: {graph.graph.number_of_edges()}")
    for nt, count in node_type_counter.items():
        label = nt.name if hasattr(nt, "name") else str(nt)
        print(f"  {label}: {count}")
    print(f"DOMAIN count: {node_type_counter.get(NodeType.DOMAIN, 0)}  (expected 0)")

    print()
    print("-" * 72)
    print("SOCIAL ACCOUNTS AFTER CALIBRATION")
    print("-" * 72)
    rank_buckets = {"0-100": 0, "100-500": 0, "500-1000": 0, "unranked": 0}
    for nid, data in graph.graph.nodes(data=True):
        if data.get("type") != NodeType.SOCIAL_ACCOUNT:
            continue
        rank = data.get("rank")
        if rank is None:
            bucket = "unranked"
        elif rank <= 100:
            bucket = "0-100"
        elif rank <= 500:
            bucket = "100-500"
        else:
            bucket = "500-1000"
        rank_buckets[bucket] += 1
        print(
            f"  {nid:<30} source={data.get('source'):<8} "
            f"rank={rank!s:<6} source_confidence={data.get('source_confidence')}"
        )
    print(f"Rank buckets (social_account only): {rank_buckets}")

    print()
    print("-" * 72)
    print("CALIBRATION CONSTANTS")
    print("-" * 72)
    print(f"_status_source_confidence('Claimed')  = {_status_source_confidence('Claimed')}")
    print(f"_status_source_confidence('Verified') = {_status_source_confidence('Verified')}")
    print(f"_status_source_confidence('Possible') = {_status_source_confidence('Possible')}")

    print()
    print("-" * 72)
    print("PROPAGATED RISK")
    print("-" * 72)
    risks = graph.calculate_propagated_risk()
    email_node = "email:anonymous@gmail.com"
    print(f"  email    {email_node}: {risks[email_node]['propagated_risk']:.6f}")
    print(f"  person   {PERSON_ID}: {risks[PERSON_ID]['propagated_risk']:.6f}")

    print()
    print("  Top 3 contributors of person (marginal):")
    for pred, contrib in risks[PERSON_ID]["top_contributors"]:
        print(f"    {pred:<40} {contrib:.6f}")

    # Full social-vs-email ratio across all PERSON predecessors.
    decay = 0.6
    base = float(graph.graph.nodes[PERSON_ID]["base_risk"])
    predecessors = list(graph.graph.predecessors(PERSON_ID))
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
    ratio = social_contrib / email_contrib if email_contrib else float("inf")
    print()
    print(f"  email contribution (all predecessors): {email_contrib:.6f}")
    print(f"  social contribution (all predecessors): {social_contrib:.6f}")
    print(f"  ratio social/email: {ratio:.6f}")

    print()
    print("=" * 72)
    print("SMOKE TEST COMPLETE")
    print("=" * 72)


if __name__ == "__main__":
    main()
