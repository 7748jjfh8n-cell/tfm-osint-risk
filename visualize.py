#!/usr/bin/env python3
"""Standalone graph visualization utility for OSINT risk graphs.

Usage:
    python visualize.py debug_output/last_osint_graph.json
    python visualize.py debug_output/last_osint_graph.json \
        --risk-assessment debug_output/last_risk_assessment.json

Programmatic usage:
    from visualize import render_graph
    render_graph(graph_state_dict, risk_assessment=risk_assessment_dict)
"""

from __future__ import annotations

import argparse
import html as _html
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

# Use a non-interactive backend so rendering works in CI/headless environments.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import networkx as nx
from pyvis.network import Network

from osint_risk_graph import NodeType, OSINTRiskGraph

NODE_TYPE_COLORS: dict[str, str] = {
    NodeType.PERSON.value: "#1f3b73",
    NodeType.EMAIL.value: "#4ea8de",
    NodeType.USERNAME.value: "#5e60ce",
    NodeType.PASSWORD.value: "#f4a261",
    NodeType.BREACH.value: "#9d4edd",
    NodeType.DOMAIN.value: "#adb5bd",
    NodeType.SOCIAL_ACCOUNT.value: "#2d6a8f",
    NodeType.PHONE.value: "#e9c46a",
    NodeType.IP_ADDRESS.value: "#6c757d",
    NodeType.FINDING.value: "#e63946",     # red — only "alert" colour in the palette
    NodeType.COUNTRY.value: "#52796f",
    NodeType.LOCATION.value: "#84a98c",
    NodeType.INSTITUTION.value: "#bc6c25",
}

DEFAULT_NODE_COLOR = "#8d99ae"
BASE_EDGE_COLOR = "#8d99ae"
HIGHLIGHT_EDGE_COLOR = "#ff9f1c"

# Maigret and Holehe are breadth-enumeration tools that fan their many low-signal
# "account exists on platform X" hits into a single self-referential hub node
# (``social:holehe`` / ``social:maigret``, base_risk 0) which then links to the
# person. The hub is a deliberate AGGREGATION node — it keeps dozens of weak hits
# from each propagating to the person, and because base_risk is 0 it never shows
# up as a top contributor. Higher-signal tools (HIBP, GHunt, PhoneInfoga) get NO
# hub on purpose: a hub aggregating high-base_risk breaches/findings WOULD hijack
# the contribution ranking (see notes/17). We keep the hubs (untouched scoring)
# but render them as box "(aggregated)" roll-ups, not as peer accounts.
TOOL_HUB_PLATFORMS = {"holehe", "maigret"}

# Provenance palette — every node is coloured by the OSINT tool that produced it
# (its ``source`` attribute), so the graph reads as "where did each piece of
# evidence come from?". Uniform across all tools, needs no per-tool hub node.
# PERSON is the exception: it is the analysis target, not a discovered entity, so
# it keeps a fixed prominent colour.
SOURCE_TOOL_COLORS = {
    "user_input":    "#6c757d",  # grey  — the seeds you provided
    "hibp":          "#d62728",  # red   — breach exposure
    "holehe":        "#1f77b4",  # blue
    "maigret":       "#ff7f0e",  # orange
    "ghunt":         "#2ca02c",  # green
    "github":        "#9467bd",  # purple
    "web_search":    "#17becf",  # cyan
    "phoneinfoga":   "#e377c2",  # pink
    "llm_inference": "#8c564b",  # brown — AI-inferred findings
}
SOURCE_OTHER_COLOR = "#bdbdbd"
SOURCE_LABELS = {
    "user_input": "Your input", "hibp": "HIBP (breaches)", "holehe": "Holehe",
    "maigret": "Maigret", "ghunt": "GHunt", "github": "GitHub",
    "web_search": "Web search", "phoneinfoga": "PhoneInfoga",
    "llm_inference": "AI inference", "other": "Other",
}
SOURCE_DISPLAY_ORDER = [
    "user_input", "hibp", "holehe", "maigret", "ghunt", "github",
    "web_search", "phoneinfoga", "llm_inference", "other",
]
PERSON_FILL_COLOR = NODE_TYPE_COLORS[NodeType.PERSON.value]  # fixed; the target


def render_graph(
    graph_source: str | Path | Mapping[str, Any],
    *,
    risk_assessment: str | Path | Mapping[str, Any] | None = None,
    png_output_path: str | Path = "debug_output/graph_static.png",
    html_output_path: str | Path = "debug_output/graph_interactive.html",
) -> dict[str, Any]:
    """Render static and interactive visualizations from a serialized graph.

    Parameters
    ----------
    graph_source:
        Either a path to ``last_osint_graph.json`` or a graph-state dict
        compatible with ``OSINTRiskGraph.from_state_dict``.
    risk_assessment:
        Optional risk-assessment dict or JSON path. If provided, node sizes are
        scaled by propagated risk and top attack path edges are highlighted.
    png_output_path:
        Output path for static PNG rendering.
    html_output_path:
        Output path for interactive PyVis HTML rendering.
    """

    graph_state = _coerce_mapping_source(graph_source, source_name="graph_source")
    graph = OSINTRiskGraph.from_state_dict(graph_state)
    assessment = _coerce_mapping_source(
        risk_assessment,
        source_name="risk_assessment",
        allow_none=True,
    )

    png_path = Path(png_output_path)
    html_path = Path(html_output_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    _render_static_png(graph, assessment, png_path)
    _render_interactive_html(graph, assessment, html_path)

    return {
        "png_path": str(png_path),
        "html_path": str(html_path),
        "node_count": graph.graph.number_of_nodes(),
        "edge_count": graph.graph.number_of_edges(),
    }


def _render_static_png(
    graph: OSINTRiskGraph,
    risk_assessment: Mapping[str, Any],
    output_path: Path,
) -> None:
    g = graph.graph
    if g.number_of_nodes() == 0:
        raise ValueError("Cannot render an empty graph")

    pos = _compute_layout(g)
    highlighted_edges = _extract_top_path_edges(risk_assessment)

    node_colors: list[str] = []
    node_sizes: list[float] = []
    labels: dict[str, str] = {}
    tool_hub_ids: set[str] = set()
    present_sources: set[str] = set()
    has_person = False

    for node_id, attrs in g.nodes(data=True):
        node_type = _node_type_name(attrs.get("type"))
        is_tool = _is_tool_hub(node_type, attrs)
        node_colors.append(_node_fill_color(node_type, attrs))
        node_sizes.append(_node_size(node_id, risk_assessment, for_pyvis=False))
        label = _display_label(node_id, attrs)
        labels[node_id] = f"{label} (aggregated)" if is_tool else label
        if is_tool:
            tool_hub_ids.add(node_id)
        if node_type == NodeType.PERSON.value:
            has_person = True
        else:
            present_sources.add(_source_tool(attrs))

    fig, ax = plt.subplots(figsize=(15, 10))
    ax.set_title("OSINT Compromise Graph", fontsize=15, pad=18)
    fig.text(
        0.5,
        0.935,
        "Arrows show compromise propagation direction",
        ha="center",
        fontsize=10,
        color="#495057",
    )

    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        linewidths=1.0,
        edgecolors="#2b2d42",
    )

    base_edges = [edge for edge in g.edges() if edge not in highlighted_edges]
    base_widths = [_edge_width(g[src][dst]) for src, dst in base_edges]
    if base_edges:
        nx.draw_networkx_edges(
            g,
            pos,
            ax=ax,
            edgelist=base_edges,
            edge_color=BASE_EDGE_COLOR,
            width=base_widths,
            alpha=0.8,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=16,
            connectionstyle="arc3,rad=0.03",
        )

    if highlighted_edges:
        highlighted_widths = [_edge_width(g[src][dst]) + 1.5 for src, dst in highlighted_edges]
        nx.draw_networkx_edges(
            g,
            pos,
            ax=ax,
            edgelist=list(highlighted_edges),
            edge_color=HIGHLIGHT_EDGE_COLOR,
            width=highlighted_widths,
            alpha=0.95,
            arrows=True,
            arrowstyle="-|>",
            arrowsize=18,
            connectionstyle="arc3,rad=0.03",
        )

    # Draw the regular labels first, then the tool-hub "(aggregated)" labels on
    # top (high zorder + a white plate) so they are never hidden behind other
    # nodes or labels in dense clusters.
    other_labels = {n: l for n, l in labels.items() if n not in tool_hub_ids}
    nx.draw_networkx_labels(g, pos, ax=ax, labels=other_labels, font_size=8)
    if tool_hub_ids:
        hub_labels = {n: labels[n] for n in tool_hub_ids if n in labels}
        hub_texts = nx.draw_networkx_labels(
            g, pos, ax=ax, labels=hub_labels, font_size=8, font_weight="bold",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#2b2d42",
                      lw=0.6, alpha=0.9),
        )
        for text in hub_texts.values():
            text.set_zorder(1000)

    legend_handles = []
    if has_person:
        legend_handles.append(Patch(facecolor=PERSON_FILL_COLOR, label="Target (subject)"))
    for key in SOURCE_DISPLAY_ORDER:
        if key in present_sources:
            legend_handles.append(
                Patch(facecolor=SOURCE_TOOL_COLORS.get(key, SOURCE_OTHER_COLOR),
                      label=SOURCE_LABELS.get(key, key))
            )
    if legend_handles:
        ax.legend(
            handles=legend_handles,
            title="Found by",
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            frameon=False,
        )

    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _render_interactive_html(
    graph: OSINTRiskGraph,
    risk_assessment: Mapping[str, Any],
    output_path: Path,
) -> None:
    g = graph.graph
    highlighted_edges = _extract_top_path_edges(risk_assessment)

    # pyvis emits its ``heading`` twice in the template (known upstream
    # quirk).  We pass an empty string and inject a custom legend overlay
    # via post-processing instead, see _inject_legend_overlay() below.
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#ffffff",
        font_color="#212529",
        heading="",
    )

    node_details: dict[str, str] = {}
    has_tool_node = False
    has_person = False
    present_sources: set[str] = set()
    for node_id, attrs in g.nodes(data=True):
        node_type = _node_type_name(attrs.get("type"))
        is_tool = _is_tool_hub(node_type, attrs)
        has_tool_node = has_tool_node or is_tool
        color = _node_fill_color(node_type, attrs)
        size = _node_size(node_id, risk_assessment, for_pyvis=True)
        if node_type == NodeType.PERSON.value:
            has_person = True
        else:
            present_sources.add(_source_tool(attrs))

        # Hubs read as a tool roll-up, not a peer account.
        label = _display_label(node_id, attrs)
        if is_tool:
            label = f"{label} (aggregated)"

        detail_attrs = dict(attrs)
        detail_attrs["type"] = node_type
        propagated = _propagated_risk(node_id, risk_assessment)
        if propagated is not None:
            detail_attrs["propagated_risk"] = propagated
        # Full detail goes to a click-to-open side panel (see _inject_detail_panel);
        # we deliberately set NO ``title`` so vis.js shows no truncated tooltip.
        node_details[str(node_id)] = _node_detail_html(
            node_id, node_type, detail_attrs, is_tool=is_tool
        )

        net.add_node(
            str(node_id),
            label=label,
            color=color,
            shape="box" if is_tool else "dot",
            size=size,
        )

    edge_details: dict[str, str] = {}
    for i, (src, dst, attrs) in enumerate(g.edges(data=True)):
        confidence = _safe_float(attrs.get("confidence"), default=0.0)
        risk_weight = _safe_float(attrs.get("risk_weight"), default=0.0)
        edge_type = _node_type_name(attrs.get("type"))
        edge_id = f"e{i}"
        edge_details[edge_id] = _edge_detail_html(
            str(src), str(dst), edge_type, confidence, risk_weight
        )

        net.add_edge(
            str(src),
            str(dst),
            id=edge_id,
            width=_edge_width(attrs),
            color=HIGHLIGHT_EDGE_COLOR if (src, dst) in highlighted_edges else BASE_EDGE_COLOR,
            arrows="to",
        )

    net.set_options(
        """
        {
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "tooltipDelay": 999999
          },
          "nodes": {
            "font": {
              "size": 18,
              "face": "Segoe UI, Roboto, Helvetica, sans-serif",
              "color": "#212529",
              "strokeWidth": 4,
              "strokeColor": "#ffffff"
            }
          },
          "physics": {
            "enabled": true,
            "stabilization": {
              "iterations": 250
            }
          }
        }
        """
    )
    net.write_html(str(output_path), notebook=False, open_browser=False)
    _inject_legend_overlay(
        output_path,
        present_sources=present_sources,
        has_highlighted=bool(highlighted_edges),
        has_tool=has_tool_node,
        has_person=has_person,
    )
    _inject_detail_panel(output_path, node_details, edge_details)


def _inject_legend_overlay(
    output_path: Path,
    *,
    present_sources: set[str],
    has_highlighted: bool,
    has_tool: bool = False,
    has_person: bool = False,
) -> None:
    """Post-process the pyvis-generated HTML to add a fixed-position legend.

    Node colour encodes PROVENANCE — the OSINT tool that produced each node (its
    ``source``). Only the sources actually present are listed. PERSON keeps a
    fixed colour as the analysis target rather than a tool colour.
    """
    rows = []
    if has_person:
        rows.append(
            '      <div class="legend-row">'
            f'<span class="legend-swatch" style="background:{PERSON_FILL_COLOR}"></span>'
            'Target (subject)</div>'
        )
    for key in SOURCE_DISPLAY_ORDER:
        if key not in present_sources:
            continue
        rows.append(
            '      <div class="legend-row">'
            f'<span class="legend-swatch" style="background:{SOURCE_TOOL_COLORS.get(key, SOURCE_OTHER_COLOR)}"></span>'
            f'{SOURCE_LABELS.get(key, key)}</div>'
        )
    node_rows = "\n".join(rows)

    edge_rows = (
        f'      <div class="legend-row">'
        f'<span class="legend-edge" style="background:{BASE_EDGE_COLOR}"></span>'
        f'Risk propagation</div>'
    )
    if has_highlighted:
        edge_rows += (
            f'\n      <div class="legend-row">'
            f'<span class="legend-edge" style="background:{HIGHLIGHT_EDGE_COLOR}"></span>'
            f'Top attack path</div>'
        )

    overlay = (
        '<style>\n'
        '.legend-overlay { position: fixed; top: 12px; left: 12px;\n'
        '  background: rgba(255,255,255,0.95); border: 1px solid #dee2e6;\n'
        '  border-radius: 6px; padding: 10px 12px;\n'
        '  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;\n'
        '  font-size: 12px; box-shadow: 0 2px 6px rgba(0,0,0,0.12);\n'
        '  z-index: 1000; max-width: 220px; }\n'
        '.legend-overlay h4 { margin: 0 0 6px 0; font-size: 12px;\n'
        '  text-transform: uppercase; letter-spacing: 0.04em; color: #495057; }\n'
        '.legend-overlay h4:not(:first-child) { margin-top: 10px; }\n'
        '.legend-overlay .legend-row { display: flex; align-items: center;\n'
        '  gap: 8px; margin: 3px 0; color: #212529; }\n'
        '.legend-overlay .legend-swatch { width: 13px; height: 13px;\n'
        '  border-radius: 50%; flex-shrink: 0; border: 1px solid rgba(0,0,0,0.1); }\n'
        '.legend-overlay .legend-swatch.square { border-radius: 2px; }\n'
        '.legend-overlay .legend-edge { width: 22px; height: 3px;\n'
        '  flex-shrink: 0; border-radius: 2px; }\n'
        '.legend-overlay .legend-note { color: #6c757d; margin-top: 8px;\n'
        '  font-size: 11px; line-height: 1.35; }\n'
        '</style>\n'
        '<div class="legend-overlay">\n'
        '  <h4>Found by</h4>\n'
        f'{node_rows}\n'
        '  <h4>Edges</h4>\n'
        f'{edge_rows}\n'
        '  <div class="legend-note">Node colour = the tool that found it; '
        'node size = propagated risk; arrows show compromise-propagation direction.'
        + (" Box nodes are a tool's aggregated roll-up, not an account." if has_tool else '')
        + ' Click any node or edge for full details.</div>\n'
        '</div>\n'
    )

    html = output_path.read_text(encoding="utf-8")
    # Strip pyvis's empty-heading remnant (the duplicated ``<h1></h1>`` it
    # leaves even when ``heading=""``).
    html = html.replace("<center>\n<h1></h1>\n</center>", "")
    html = html.replace("<h1></h1>", "")
    # Inject the overlay right before </body> so it sits above the network.
    html = html.replace("</body>", overlay + "</body>")
    output_path.write_text(html, encoding="utf-8")


def _compute_layout(graph: nx.DiGraph) -> dict[str, tuple[float, float]]:
    try:
        return nx.kamada_kawai_layout(graph)
    except Exception:
        return nx.spring_layout(graph, seed=42)


def _extract_top_path_edges(risk_assessment: Mapping[str, Any]) -> set[tuple[str, str]]:
    paths = risk_assessment.get("attack_paths", [])
    if not isinstance(paths, list) or not paths:
        return set()

    top = paths[0]
    if not isinstance(top, Mapping):
        return set()

    node_path = top.get("path", [])
    if not isinstance(node_path, list) or len(node_path) < 2:
        return set()

    return {
        (str(src), str(dst))
        for src, dst in zip(node_path, node_path[1:])
    }


def _node_size(node_id: str, risk_assessment: Mapping[str, Any], *, for_pyvis: bool) -> float:
    propagated = _propagated_risk(node_id, risk_assessment)
    if propagated is None:
        return 18.0 if for_pyvis else 1100.0

    if for_pyvis:
        return 18.0 + (propagated * 34.0)
    return 900.0 + (propagated * 2200.0)


def _propagated_risk(node_id: str, risk_assessment: Mapping[str, Any]) -> float | None:
    entries = risk_assessment.get("propagated_risks", {})
    if not isinstance(entries, Mapping):
        return None
    payload = entries.get(str(node_id))
    if not isinstance(payload, Mapping):
        return None

    value = _safe_float(payload.get("propagated_risk"), default=0.0)
    return max(0.0, min(1.0, value))


def _edge_width(attrs: Mapping[str, Any]) -> float:
    confidence = _safe_float(attrs.get("confidence"), default=0.0)
    risk_weight = _safe_float(attrs.get("risk_weight"), default=0.0)
    strength = max(0.0, min(1.0, confidence * risk_weight))
    return 0.8 + (4.2 * strength)


def _safe_float(value: Any, *, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _node_type_name(node_type: Any) -> str:
    if isinstance(node_type, NodeType):
        return node_type.value
    return str(node_type)


def _truncate(label: str, max_len: int = 30) -> str:
    if len(label) <= max_len:
        return label
    return f"{label[:max_len - 3]}..."


def _is_tool_hub(node_type: str, attrs: Mapping[str, Any]) -> bool:
    """True for the OSINT-tool provenance hubs (e.g. ``social:holehe`` /
    ``social:maigret``): SOCIAL_ACCOUNT-typed nodes that stand for the collector
    tool itself rather than a discovered account."""
    if node_type != NodeType.SOCIAL_ACCOUNT.value:
        return False
    return str(attrs.get("platform", "")).strip().lower() in TOOL_HUB_PLATFORMS


def _source_tool(attrs: Mapping[str, Any]) -> str:
    """Canonical OSINT-tool key for a node's provenance, used for colouring.

    Colour reflects WHERE THE NODE WAS FIRST DISCOVERED, not the last tool that
    happened to touch it. ``apply_mutations`` accumulates every tool that
    surfaced a node into ``sources`` (discovery order preserved), whereas the
    singular ``source`` attribute is last-writer-wins and therefore unreliable
    for provenance: a seed email (user_input) re-checked by HIBP/GHunt would
    otherwise be coloured as a breach/Google node. We read the first ``sources``
    entry (the discoverer) and fall back to ``source`` only when no list exists.
    Variants (GitHub commit authors, phone lookups) collapse onto one tool per
    palette entry; unknown sources fall back to ``other``."""
    sources = attrs.get("sources")
    if isinstance(sources, (list, tuple)) and sources:
        raw = sources[0]
    else:
        raw = attrs.get("source", "")
    s = str(raw or "").strip().lower()
    if s.startswith("commit") or s in ("github", "github_api"):
        return "github"
    if s in ("phoneinfoga", "lookup_phone"):
        return "phoneinfoga"
    if s in SOURCE_TOOL_COLORS:
        return s
    return "other"


def _node_fill_color(node_type: str, attrs: Mapping[str, Any]) -> str:
    """Fill colour = the tool that produced the node (provenance). PERSON is the
    analysis target, not a discovered entity, so it keeps a fixed colour."""
    if node_type == NodeType.PERSON.value:
        return PERSON_FILL_COLOR
    return SOURCE_TOOL_COLORS.get(_source_tool(attrs), SOURCE_OTHER_COLOR)


def _display_label(node_id: str, attrs: Mapping[str, Any], max_len: int = 28) -> str:
    """Human-legible node label: findings/persons carry a descriptive
    ``label``/``name``; everything else drops the ``type:`` id prefix so the
    label reads as ``spotify`` rather than ``social:spotify``."""
    text = attrs.get("label") or attrs.get("name")
    if not text:
        text = str(node_id)
        if ":" in text:
            text = text.split(":", 1)[1]
    return _truncate(str(text), max_len)


def _detail_rows(items: Mapping[str, Any], *, skip: set[str] = frozenset()) -> str:
    rows = []
    for key, value in items.items():
        if key in skip:
            continue
        rows.append(
            '<div class="odp-row">'
            f'<span class="odp-key">{_html.escape(str(key))}</span>'
            f'<span class="odp-val">{_html.escape(str(value))}</span></div>'
        )
    return "".join(rows)


def _node_detail_html(
    node_id: str, node_type: str, attrs: Mapping[str, Any], *, is_tool: bool
) -> str:
    """Full, HTML-escaped node description for the click-to-open side panel
    (replaces the truncated native hover tooltip)."""
    title = _display_label(node_id, attrs, max_len=90)
    kind = "OSINT tool (data source)" if is_tool else node_type
    return (
        f'<div class="odp-title">{_html.escape(title)}</div>'
        f'<div class="odp-kind">{_html.escape(kind)}</div>'
        f'<div class="odp-idline">{_html.escape(str(node_id))}</div>'
        + _detail_rows(attrs, skip={"type", "label", "name"})
    )


def _edge_detail_html(
    src: str, dst: str, edge_type: str, confidence: float, risk_weight: float
) -> str:
    strength = max(0.0, min(1.0, confidence * risk_weight))
    rows = {
        "type": edge_type,
        "from": src,
        "to": dst,
        "confidence": f"{confidence:.3f}",
        "risk_weight": f"{risk_weight:.3f}",
        "strength": f"{strength:.3f}",
    }
    return (
        '<div class="odp-title">Edge</div>'
        '<div class="odp-kind">risk propagation</div>'
        + _detail_rows(rows)
    )


def _inject_detail_panel(
    output_path: Path,
    node_details: Mapping[str, str],
    edge_details: Mapping[str, str],
) -> None:
    """Post-process the pyvis HTML to add a right-hand detail panel that opens on
    click. pyvis 0.3.2 exposes ``network`` as a global, so we attach a click
    listener once it exists. Native tooltips are disabled (no node/edge titles),
    so this panel is the single, untruncated place to read full attributes."""
    # json.dumps is valid JS; guard against a literal </script> breaking out.
    nodes_json = json.dumps(dict(node_details)).replace("</", "<\\/")
    edges_json = json.dumps(dict(edge_details)).replace("</", "<\\/")

    panel = (
        '<style>\n'
        '#osint-detail-panel { position: fixed; top: 0; right: 0; height: 100%;\n'
        '  width: 320px; max-width: 86vw; background: #ffffff;\n'
        '  border-left: 1px solid #dee2e6; box-shadow: -2px 0 10px rgba(0,0,0,0.12);\n'
        '  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;\n'
        '  z-index: 1100; transform: translateX(100%); transition: transform 0.18s ease;\n'
        '  display: flex; flex-direction: column; }\n'
        '#osint-detail-panel.open { transform: translateX(0); }\n'
        '#odp-head { display: flex; align-items: center; justify-content: space-between;\n'
        '  padding: 10px 14px; border-bottom: 1px solid #eee; background: #f8f9fa; }\n'
        '#odp-head span { font-size: 12px; text-transform: uppercase;\n'
        '  letter-spacing: 0.05em; color: #495057; font-weight: 600; }\n'
        '#odp-close { border: none; background: none; font-size: 22px; line-height: 1;\n'
        '  cursor: pointer; color: #868e96; padding: 0 4px; }\n'
        '#odp-close:hover { color: #212529; }\n'
        '#odp-body { padding: 14px; overflow-y: auto; font-size: 13px; color: #212529; }\n'
        '#odp-body .odp-title { font-size: 15px; font-weight: 600; word-break: break-word; }\n'
        '#odp-body .odp-kind { display: inline-block; margin: 6px 0 4px; padding: 2px 8px;\n'
        '  border-radius: 10px; background: #edf2ff; color: #364fc7; font-size: 11px;\n'
        '  text-transform: uppercase; letter-spacing: 0.04em; }\n'
        '#odp-body .odp-idline { color: #868e96; font-size: 11px; word-break: break-all;\n'
        '  margin-bottom: 10px; }\n'
        '#odp-body .odp-row { display: flex; gap: 8px; padding: 5px 0;\n'
        '  border-top: 1px solid #f1f3f5; }\n'
        '#odp-body .odp-key { flex: 0 0 38%; color: #868e96; word-break: break-word; }\n'
        '#odp-body .odp-val { flex: 1; word-break: break-word; white-space: pre-wrap; }\n'
        '</style>\n'
        '<div id="osint-detail-panel">\n'
        '  <div id="odp-head"><span>Details</span>'
        '<button id="odp-close" title="Close">&times;</button></div>\n'
        '  <div id="odp-body"></div>\n'
        '</div>\n'
        '<script type="text/javascript">\n'
        '(function() {\n'
        f'  var NODE_DETAILS = {nodes_json};\n'
        f'  var EDGE_DETAILS = {edges_json};\n'
        '  var panel = document.getElementById("osint-detail-panel");\n'
        '  var body = document.getElementById("odp-body");\n'
        '  document.getElementById("odp-close").addEventListener("click", function() {\n'
        '    panel.classList.remove("open"); });\n'
        '  function show(htmlStr) { body.innerHTML = htmlStr; panel.classList.add("open"); }\n'
        '  function attach() {\n'
        '    if (typeof network === "undefined" || !network) { setTimeout(attach, 120); return; }\n'
        '    network.on("click", function(params) {\n'
        '      if (params.nodes && params.nodes.length) {\n'
        '        show(NODE_DETAILS[params.nodes[0]] || "No details available.");\n'
        '      } else if (params.edges && params.edges.length) {\n'
        '        show(EDGE_DETAILS[params.edges[0]] || "No details available.");\n'
        '      } else { panel.classList.remove("open"); }\n'
        '    });\n'
        '  }\n'
        '  attach();\n'
        '})();\n'
        '</script>\n'
    )

    html = output_path.read_text(encoding="utf-8")
    html = html.replace("</body>", panel + "</body>")
    output_path.write_text(html, encoding="utf-8")


def _coerce_mapping_source(
    source: str | Path | Mapping[str, Any] | None,
    *,
    source_name: str,
    allow_none: bool = False,
) -> Mapping[str, Any]:
    if source is None:
        if allow_none:
            return {}
        raise ValueError(f"{source_name} cannot be None")

    if isinstance(source, Mapping):
        return source

    if isinstance(source, (str, Path)):
        path = Path(source)
        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, Mapping):
            raise ValueError(f"{source_name} JSON must decode to an object")
        return payload

    raise TypeError(
        f"{source_name} must be a mapping, str path, or Path object"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render OSINT graph visualizations")
    parser.add_argument(
        "graph_source",
        help="Path to serialized graph JSON (e.g. debug_output/last_osint_graph.json)",
    )
    parser.add_argument(
        "--risk-assessment",
        dest="risk_assessment",
        default=None,
        help="Optional path to risk assessment JSON for node sizing/path highlighting",
    )
    parser.add_argument(
        "--png-output",
        dest="png_output",
        default="debug_output/graph_static.png",
        help="Output PNG path",
    )
    parser.add_argument(
        "--html-output",
        dest="html_output",
        default="debug_output/graph_interactive.html",
        help="Output interactive HTML path",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    risk_assessment_source: str | Path | None = args.risk_assessment
    if risk_assessment_source is None:
        candidate = Path(args.graph_source).with_name("last_risk_assessment.json")
        if candidate.exists():
            risk_assessment_source = candidate

    outputs = render_graph(
        args.graph_source,
        risk_assessment=risk_assessment_source,
        png_output_path=args.png_output,
        html_output_path=args.html_output,
    )

    print(f"PNG: {outputs['png_path']}")
    print(f"HTML: {outputs['html_path']}")
    print(f"Nodes: {outputs['node_count']} | Edges: {outputs['edge_count']}")


if __name__ == "__main__":
    main()
