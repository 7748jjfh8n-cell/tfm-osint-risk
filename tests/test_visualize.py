from __future__ import annotations

import json

from osint_risk_graph import EdgeType, NodeType, OSINTRiskGraph
from visualize import render_graph


def _build_sample_graph_state() -> tuple[dict, dict]:
    graph = OSINTRiskGraph()
    graph.add_entity("breach:sample", NodeType.BREACH, base_risk=1.0)
    graph.add_entity("email:sample@example.com", NodeType.EMAIL, base_risk=0.1)
    graph.add_entity("person:sample", NodeType.PERSON, base_risk=0.0)

    graph.add_finding(
        "breach:sample",
        "email:sample@example.com",
        EdgeType.LEAKED_IN,
        confidence=1.0,
        risk_weight=0.9,
    )
    graph.add_finding(
        "email:sample@example.com",
        "person:sample",
        EdgeType.CONTROLS,
        confidence=0.9,
        risk_weight=0.8,
    )

    propagated = graph.calculate_propagated_risk()
    attack_paths = graph.get_critical_attack_paths(
        compromised_seeds=["breach:sample"],
        target_id="person:sample",
        k=1,
    )

    risk_assessment = {
        "propagated_risks": propagated,
        "attack_paths": attack_paths,
    }
    return graph.to_state_dict(), risk_assessment


def test_render_graph_from_dict_creates_outputs(tmp_path) -> None:
    state_dict, risk_assessment = _build_sample_graph_state()
    png_path = tmp_path / "graph_dict.png"
    html_path = tmp_path / "graph_dict.html"

    result = render_graph(
        state_dict,
        risk_assessment=risk_assessment,
        png_output_path=png_path,
        html_output_path=html_path,
    )

    assert png_path.exists()
    assert html_path.exists()
    assert png_path.stat().st_size > 0
    assert html_path.stat().st_size > 0
    assert result["node_count"] == 3
    assert result["edge_count"] == 2


def test_render_graph_from_file_creates_outputs(tmp_path) -> None:
    state_dict, risk_assessment = _build_sample_graph_state()
    graph_file = tmp_path / "last_osint_graph.json"
    risk_file = tmp_path / "last_risk_assessment.json"
    png_path = tmp_path / "graph_file.png"
    html_path = tmp_path / "graph_file.html"

    graph_file.write_text(json.dumps(state_dict), encoding="utf-8")
    risk_file.write_text(json.dumps(risk_assessment), encoding="utf-8")

    render_graph(
        graph_file,
        risk_assessment=risk_file,
        png_output_path=png_path,
        html_output_path=html_path,
    )

    assert png_path.exists()
    assert html_path.exists()
    assert png_path.stat().st_size > 0
    assert html_path.stat().st_size > 0
