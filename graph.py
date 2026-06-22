"""LangGraph workflow for the OSINT Risk Assessment Engine.

Graph topology
--------------

    START → tool_runner → graph_updater → pivot_researcher → finding_analyst → risk_scorer → END

tool_runner:        Calls every initial OSINT tool directly (no LLM).
graph_updater:      Applies tool-adapter mutations from initial tools to the knowledge graph.
pivot_researcher:   LLM node — reasons over initial results and makes follow-up tool calls
                    (e.g. GitHub API → HIBP on discovered secondary emails).  Applies
                    adapter mutations for each pivot result immediately.
finding_analyst:    LLM node — classifies ALL tool outputs (initial + pivot) into typed
                    FINDING nodes using the fixed taxonomy, then adds them to the graph.
risk_scorer:        Propagates and scores risk; extracts critical attack paths.

The --only-graph mode skips tool_runner and pivot_researcher (uses cached tool JSONs).
"""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from agents import (
    finding_analyst_node,
    graph_updater_node,
    pivot_researcher_node,
    risk_scorer_node,
    tool_runner_node,
)
from state import AgentState


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    """Compile and return the full LangGraph pipeline (with pivot_researcher)."""
    wf = StateGraph(AgentState)

    wf.add_node("tool_runner", tool_runner_node)
    wf.add_node("graph_updater", graph_updater_node)
    wf.add_node("pivot_researcher", pivot_researcher_node)
    wf.add_node("finding_analyst", finding_analyst_node)
    wf.add_node("risk_scorer", risk_scorer_node)

    wf.set_entry_point("tool_runner")
    wf.add_edge("tool_runner", "graph_updater")
    wf.add_edge("graph_updater", "pivot_researcher")
    wf.add_edge("pivot_researcher", "finding_analyst")
    wf.add_edge("finding_analyst", "risk_scorer")
    wf.add_edge("risk_scorer", END)

    return wf.compile()


def build_graph_only():
    """Compile pipeline that skips tool_runner and pivot_researcher.

    Reads pre-loaded ToolMessages from state (populated by main.py from cached
    debug_output/ JSONs).  GitHub results are included if the cache file exists.
    """
    wf = StateGraph(AgentState)
    wf.add_node("graph_updater", graph_updater_node)
    wf.add_node("finding_analyst", finding_analyst_node)
    wf.add_node("risk_scorer", risk_scorer_node)
    wf.set_entry_point("graph_updater")
    wf.add_edge("graph_updater", "finding_analyst")
    wf.add_edge("finding_analyst", "risk_scorer")
    wf.add_edge("risk_scorer", END)
    return wf.compile()
