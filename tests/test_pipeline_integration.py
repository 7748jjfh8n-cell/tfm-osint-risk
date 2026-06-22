from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage

import agents
from graph import build_graph
from osint_risk_graph import NodeType, OSINTRiskGraph


class _FakeMainLLM:
    def __init__(self, email: str) -> None:
        self._email = email
        self._calls = 0

    def invoke(self, _messages):
        self._calls += 1
        if self._calls == 1:
            return AIMessage(
                content="Collecting tool evidence.",
                tool_calls=[
                    {
                        "id": "hibp-call-1",
                        "name": "check_haveibeenpwned",
                        "args": {"email": self._email},
                    },
                    {
                        "id": "hibp-call-2",
                        "name": "check_haveibeenpwned",
                        "args": {"email": self._email},
                    },
                ],
            )
        return AIMessage(content="Final deterministic report.")


class _FakeIntermediateLLM:
    def invoke(self, _messages):
        return AIMessage(content="Deterministic intermediate analysis.")


class _FakeHIBPTool:
    name = "check_haveibeenpwned"

    def __init__(self, fixture_json: str) -> None:
        self._fixture_json = fixture_json

    def invoke(self, _args):
        return self._fixture_json


def _load_hibp_fixture() -> dict:
    fixture_path = Path(__file__).parent / "fixtures" / "hibp_response.json"
    return json.loads(fixture_path.read_text(encoding="utf-8"))


def test_pipeline_updates_graph_and_scores_risk(monkeypatch) -> None:
    fixture_payload = _load_hibp_fixture()
    fixture_json = json.dumps(fixture_payload)
    email = str(fixture_payload["email"]).strip().lower()

    fake_main = _FakeMainLLM(email)
    fake_intermediate = _FakeIntermediateLLM()

    monkeypatch.setattr(agents, "_get_main_llm", lambda: fake_main)
    monkeypatch.setattr(agents, "_get_intermediate_llm", lambda: fake_intermediate)
    monkeypatch.setattr(agents, "TOOLS", [_FakeHIBPTool(fixture_json)])
    monkeypatch.setattr(agents, "_dump_debug", lambda _filename, _content: None)

    app = build_graph()
    result = app.invoke(
        {
            "messages": [HumanMessage(content="Start deterministic OSINT run")],
            "email": email,
            "username": email.split("@")[0],
            "osint_graph": {},
            "graph_mutations": [],
            "risk_assessment": {},
        }
    )

    serialized_graph = result["osint_graph"]
    assert serialized_graph

    rebuilt_graph = OSINTRiskGraph.from_state_dict(serialized_graph)
    assert rebuilt_graph.graph.number_of_nodes() > 0
    assert rebuilt_graph.graph.number_of_edges() > 0

    round_trip = rebuilt_graph.to_state_dict()
    assert round_trip["schema_version"] == serialized_graph["schema_version"]
    assert round_trip["graph_format"] == serialized_graph["graph_format"]

    person_nodes = [
        node_id
        for node_id, data in rebuilt_graph.graph.nodes(data=True)
        if data.get("type") == NodeType.PERSON
    ]
    assert len(person_nodes) == 1
    person_node = person_nodes[0]

    risk_assessment = result["risk_assessment"]
    propagated_risks = risk_assessment["propagated_risks"]
    assert person_node in propagated_risks
    assert propagated_risks[person_node]["propagated_risk"] > 0.0

    attack_paths = risk_assessment["attack_paths"]
    assert attack_paths
    assert any(
        path["path"][0].startswith("breach:") and path["path"][-1] == person_node
        for path in attack_paths
    )

    hibp_mutation_entries = [
        entry
        for entry in result["graph_mutations"]
        if entry.get("tool_name") == "check_haveibeenpwned"
        and entry.get("status") == "applied"
    ]
    # Both tool calls from one tool_executor round must be processed.
    assert len(hibp_mutation_entries) == 2
