#!/usr/bin/env python3
"""Personal cybersecurity adviser — interactive post-run module.

Loads the OSINT artefacts persisted by ``main.py`` (graph, risk assessment,
findings and identity confirmations) and:

1. Generates a personalised narrative risk assessment with an LLM.
2. Drops the user into a REPL where they can ask follow-up questions.
3. Saves the running conversation to
   ``debug_output/last_adviser_conversation.json`` after every turn
   (a single rolling session — re-running this script overwrites it).

Usage
-----
    python main.py <email>     # run the OSINT pipeline first
    python adviser.py          # then chat about the results
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

import config

DEFAULT_DEBUG_DIR = "debug_output"
CONVERSATION_FILENAME = "last_adviser_conversation.json"


def _conversation_path(debug_dir: str) -> str:
    return os.path.join(debug_dir, CONVERSATION_FILENAME)

# Max user/assistant turns kept in the LLM context window (2 messages per turn).
HISTORY_LIMIT_TURNS = 20

# Allow overriding the adviser model via env; otherwise reuse the analyst model.
ADVISER_MODEL = os.getenv("ADVISER_MODEL", config.ANALYST_MODEL)


# ---------------------------------------------------------------------------
# Context loading
# ---------------------------------------------------------------------------

def _load_json(path: str) -> Any:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[!] Could not load {path}: {exc}", file=sys.stderr)
        return None


def _load_context(debug_dir: str = DEFAULT_DEBUG_DIR) -> dict:
    graph = _load_json(os.path.join(debug_dir, "last_osint_graph.json"))
    assessment = _load_json(os.path.join(debug_dir, "last_risk_assessment.json"))
    findings = _load_json(os.path.join(debug_dir, "last_findings.json"))
    confirmations = _load_json(
        os.path.join(debug_dir, "last_identity_confirmations.json")
    )
    inputs = _load_json(os.path.join(debug_dir, "last_inputs.json"))

    if not graph or not assessment:
        raise RuntimeError(
            f"Missing OSINT artefacts in {debug_dir}/. "
            "Run `python main.py <email>` first to populate them."
        )

    return {
        "graph": graph,
        "assessment": assessment,
        "findings": findings or [],
        "confirmations": confirmations or {},
        "inputs": inputs or {},
    }


# ---------------------------------------------------------------------------
# Context formatting
# ---------------------------------------------------------------------------

def _summarize_graph(graph: dict, top_n_risk: int = 25) -> str:
    """Compact human-readable summary of the OSINT graph.

    Accepts the persisted envelope ``{schema_version, graph_format, graph: {...}}``
    as well as a raw node-link dict.
    """
    inner = graph.get("graph") if isinstance(graph.get("graph"), dict) else graph
    nodes = inner.get("nodes", []) or []
    edges = inner.get("edges") or inner.get("links") or []

    by_type: dict[str, list[dict]] = {}
    for node in nodes:
        t = str(node.get("type", "UNKNOWN"))
        by_type.setdefault(t, []).append(node)

    lines = [f"Graph: {len(nodes)} nodes, {len(edges)} edges"]
    for t, ns in sorted(by_type.items()):
        sample = ", ".join(str(n.get("id", "?")) for n in ns[:5])
        more = f", +{len(ns) - 5} more" if len(ns) > 5 else ""
        lines.append(f"  {t} ({len(ns)}): {sample}{more}")

    nodes_sorted = sorted(
        nodes,
        key=lambda n: float(n.get("base_risk", 0.0) or 0.0),
        reverse=True,
    )
    top = [n for n in nodes_sorted if float(n.get("base_risk", 0.0) or 0.0) > 0][:top_n_risk]
    if top:
        lines.append("\nHighest base_risk nodes:")
        for n in top:
            attrs = n.get("attrs", {}) or {}
            extra = ""
            if isinstance(attrs, dict):
                for k in ("platform", "name", "breach_name", "source"):
                    if attrs.get(k):
                        extra = f" [{k}={attrs[k]}]"
                        break
            lines.append(
                f"  - {n.get('id')} (type={n.get('type')}, "
                f"base_risk={float(n.get('base_risk', 0.0) or 0.0):.2f}){extra}"
            )
    return "\n".join(lines)


def _summarize_assessment(assessment: dict) -> str:
    lines: list[str] = []
    target = assessment.get("target_person_node")
    if target:
        lines.append(f"Target node: {target}")

    seeds = assessment.get("compromised_seeds", []) or []
    if seeds:
        lines.append(f"\nCompromised seeds ({len(seeds)}):")
        for s in seeds[:20]:
            lines.append(f"  - {s}")
        if len(seeds) > 20:
            lines.append(f"  ... +{len(seeds) - 20} more")

    paths = assessment.get("attack_paths", []) or []
    if paths:
        lines.append(f"\nCritical attack paths ({len(paths)}):")
        for i, p in enumerate(paths, 1):
            if isinstance(p, dict):
                lines.append(f"  {i}. {json.dumps(p, default=str)}")
            else:
                lines.append(f"  {i}. {p}")

    propagated = assessment.get("propagated_risks", {}) or {}
    if propagated:
        def _risk_value(v: Any) -> float:
            if isinstance(v, dict):
                return float(v.get("propagated_risk", 0.0) or 0.0)
            try:
                return float(v or 0.0)
            except (TypeError, ValueError):
                return 0.0

        top = sorted(
            propagated.items(),
            key=lambda kv: _risk_value(kv[1]),
            reverse=True,
        )[:15]
        lines.append("\nTop propagated risks:")
        for nid, payload in top:
            risk = _risk_value(payload)
            base = 0.0
            contributors: list = []
            if isinstance(payload, dict):
                base = float(payload.get("base_risk", 0.0) or 0.0)
                contributors = payload.get("top_contributors", []) or []
            extra = f", base={base:.2f}" if base else ""
            lines.append(f"  - {nid}: risk={risk:.3f}{extra}")
            for item in contributors[:3]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    lines.append(f"      via {item[0]} ({float(item[1] or 0.0):.3f})")

    warnings = assessment.get("warnings", []) or []
    if warnings:
        lines.append("\nScorer warnings:")
        for w in warnings:
            lines.append(f"  - {w}")

    return "\n".join(lines) if lines else "(no assessment data)"


def _summarize_findings(findings: list[dict]) -> str:
    if not findings:
        return "(no LLM findings recorded)"

    by_type: dict[str, list[dict]] = {}
    for f in findings:
        by_type.setdefault(str(f.get("finding_type", "UNKNOWN")), []).append(f)

    lines = [f"Findings ({len(findings)} total):"]
    for ft, items in sorted(by_type.items()):
        lines.append(f"\n[{ft}] ({len(items)})")
        for it in items:
            conf = float(it.get("confidence", 0.0) or 0.0)
            src = it.get("source_tool", "?")
            lines.append(f"  - (conf={conf:.2f}, src={src}) {it.get('description', '')}")
            ev = str(it.get("evidence", "") or "")
            if ev:
                lines.append(f"      evidence: {ev[:240]}")
    return "\n".join(lines)


def _summarize_inputs(inputs: dict) -> str:
    """Format the user-supplied identity inputs into a readable block."""
    if not inputs:
        return "(no input metadata recorded)"
    emails = inputs.get("emails") or []
    usernames = inputs.get("usernames") or []
    phones = inputs.get("phones") or []
    full_name = (inputs.get("full_name") or "").strip()

    parts = []
    if full_name:
        parts.append(f"  Name: {full_name}")
    if emails:
        parts.append(f"  Emails ({len(emails)}): {', '.join(emails)}")
    if usernames:
        parts.append(f"  Usernames ({len(usernames)}): {', '.join(usernames)}")
    if phones:
        parts.append(f"  Phones ({len(phones)}): {', '.join(phones)}")
    return "\n".join(parts) if parts else "(no inputs)"


def _build_system_prompt(ctx: dict) -> str:
    confirmations = ctx.get("confirmations", {}) or {}
    confirmed = [k for k, v in confirmations.items() if v in ("yes", "auto")]
    denied = [k for k, v in confirmations.items() if v == "no"]
    inputs = ctx.get("inputs", {}) or {}

    return (
        "You are a personal cybersecurity adviser speaking directly to the "
        "user whose identity was investigated. You have access to an OSINT "
        "report on this user (knowledge graph, risk assessment, findings). "
        "Use ONLY that data to answer; do not invent facts or sources. If a "
        "question cannot be answered from the provided context, say so plainly.\n\n"
        "Style: practical, specific, actionable. Tie every recommendation to "
        "concrete data points from the report (breach names, accounts, finding "
        "IDs). Avoid generic advice such as 'use a strong password' unless you "
        "can attach it to a specific finding. Respond in the same language "
        "the user writes in.\n"
        "Be accurate about certainty, so the user can trust the assessment: "
        "the user-supplied and confirmed identifiers are definitely theirs, but "
        "accounts or attributes found only through a shared username or name "
        "are likely-but-unconfirmed leads — present them as such rather than as "
        "'verified' facts, and respect each finding's confidence. Stick to what "
        "the data shows: don't assert specific attributes (a profile photo, a "
        "current carrier, a city) that aren't in it, and state what each "
        "exposure actually reveals and its limits (e.g. a phone country code "
        "places the user in a country, not a city). Keep the tone of a helpful "
        "personal adviser; just match the level of concern to how specific and "
        "actionable the evidence really is.\n\n"
        "=== User-supplied identifiers (ground truth — these are the user) ===\n"
        f"{_summarize_inputs(inputs)}\n\n"
        "Pivot-discovered identifiers the user confirmed as theirs:\n"
        f"  {', '.join(confirmed) if confirmed else '(none recorded)'}\n\n"
        "Pivot-discovered identifiers the user explicitly DENIED — do NOT "
        "attribute these to them, do NOT base advice on them:\n"
        f"  {', '.join(denied) if denied else '(none)'}\n\n"
        "=== OSINT knowledge graph ===\n"
        f"{_summarize_graph(ctx['graph'])}\n\n"
        "=== Risk assessment (scorer output) ===\n"
        f"{_summarize_assessment(ctx['assessment'])}\n\n"
        "=== Classified findings ===\n"
        f"{_summarize_findings(ctx['findings'])}\n"
    )


# ---------------------------------------------------------------------------
# Chat plumbing
# ---------------------------------------------------------------------------

def _extract_text(content: Any) -> str:
    """Normalize the ``content`` returned by ChatGoogleGenerativeAI.

    Newer Gemini responses arrive as a list of structured blocks, e.g.
    ``[{"type": "text", "text": "...", "extras": {...}}]``.  Older / simpler
    responses come back as plain strings.  This helper concatenates all
    text blocks and ignores any thinking-signature / extras payload.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content)


def _new_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=ADVISER_MODEL,
        google_api_key=config.GOOGLE_API_KEY,
        temperature=0.3,
        timeout=90,
    )


def _save_conversation(
    system_prompt: str,
    history: list,
    debug_dir: str = DEFAULT_DEBUG_DIR,
) -> None:
    payload = {
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model": ADVISER_MODEL,
        "system_prompt": system_prompt,
        "messages": [
            {"role": m.__class__.__name__, "content": _extract_text(m.content)}
            for m in history
        ],
    }
    os.makedirs(debug_dir, exist_ok=True)
    path = _conversation_path(debug_dir)
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, default=str)
    except OSError as exc:
        print(f"[!] Could not save conversation: {exc}", file=sys.stderr)


def _generate_initial_assessment(llm: ChatGoogleGenerativeAI, system_prompt: str) -> str:
    request = HumanMessage(content=(
        "Based on the OSINT data provided in your system prompt, write a "
        "personalised cybersecurity risk briefing for me. Structure it as:\n"
        "  1) Top concerns (3-5 bullets, most critical first, each tied to "
        "specific evidence in the report).\n"
        "  2) Likely attacker playbooks against this profile (2-3 short "
        "paragraphs explaining how someone could exploit the findings).\n"
        "  3) Things to do TODAY (prioritised list, concrete actions).\n"
        "  4) Things to do over the next 30 days (prioritised list).\n\n"
        "Reference specific breaches, accounts and findings by name. Aim "
        "for 400-700 words. Do not include disclaimers."
    ))
    response = llm.invoke([SystemMessage(content=system_prompt), request])
    return _extract_text(response.content)


def _truncate_history(history: list) -> list:
    """Keep only the most recent HISTORY_LIMIT_TURNS user/assistant exchanges."""
    keep = HISTORY_LIMIT_TURNS * 2
    return history[-keep:] if len(history) > keep else history


def _print_banner(model: str) -> None:
    bar = "=" * 72
    print(bar)
    print("  Personal Cybersecurity Adviser — interactive session")
    print(f"  Model: {model}")
    print(bar)


def _print_repl_help() -> None:
    bar = "=" * 72
    print("\n" + bar)
    print("Ask me anything about your risk profile.")
    print("Commands: /exit (quit), /clear (reset history), /save (force save)")
    print(bar + "\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="adviser.py",
        description="Interactive cybersecurity adviser over saved OSINT artefacts.",
    )
    parser.add_argument(
        "--debug-dir",
        default=DEFAULT_DEBUG_DIR,
        help="Directory containing the last_*.json artefacts produced by main.py.",
    )
    args = parser.parse_args()
    debug_dir = args.debug_dir

    config.validate_config()

    try:
        ctx = _load_context(debug_dir)
    except RuntimeError as exc:
        print(f"[!] {exc}", file=sys.stderr)
        sys.exit(1)

    system_prompt = _build_system_prompt(ctx)
    llm = _new_llm()
    history: list = []

    _print_banner(ADVISER_MODEL)
    print("\nGenerating personalised risk assessment, please wait...\n", flush=True)

    try:
        initial = _generate_initial_assessment(llm, system_prompt)
    except Exception as exc:
        print(f"[!] LLM call failed while generating assessment: {exc}", file=sys.stderr)
        sys.exit(1)

    # Seed the history so the initial assessment stays in conversational context.
    history.append(HumanMessage(content="Give me my personalised risk assessment."))
    history.append(AIMessage(content=initial))
    _save_conversation(system_prompt, history, debug_dir)

    print(initial)
    _print_repl_help()

    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue
        if user_input in ("/exit", "/quit", ":q"):
            print("Bye.")
            break
        if user_input == "/clear":
            history = []
            _save_conversation(system_prompt, history, debug_dir)
            print("[history cleared]")
            continue
        if user_input == "/save":
            _save_conversation(system_prompt, history, debug_dir)
            print(f"[saved to {_conversation_path(debug_dir)}]")
            continue

        history.append(HumanMessage(content=user_input))
        try:
            response = llm.invoke(
                [SystemMessage(content=system_prompt), *_truncate_history(history)]
            )
        except Exception as exc:
            print(f"[!] LLM call failed: {exc}", file=sys.stderr)
            history.pop()  # rollback the user turn so retries make sense
            continue

        assistant_text = _extract_text(response.content)
        history.append(AIMessage(content=assistant_text))
        _save_conversation(system_prompt, history, debug_dir)
        print(f"\n{assistant_text}\n")


if __name__ == "__main__":
    main()
