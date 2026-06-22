#!/usr/bin/env python3
"""OSINT Risk Assessment Engine — entry point.

Usage
-----
    # Minimal — single email (backward compatible)
    python main.py user@example.com

    # Multiple identifiers (any kind, repeatable)
    python main.py --email a@x.com --email b@x.com \
                   --username alice --username alice_dev \
                   --phone +34600000000 \
                   --name "Alice Example"

    # Bulk input from files (one value per line, '#' = comment)
    python main.py --emails-file emails.txt --usernames-file users.txt

    # Flags
    python main.py user@x.com --verbose
    python main.py user@x.com --auto-yes              # auto-confirm pivot prompts
    python main.py user@x.com --only-graph --auto-yes # rerun on cached tool outputs

Pivot-discovered emails and usernames are confirmed interactively with the
user before being added to the graph.  Use ``--auto-yes`` to skip those
prompts (required for ``--only-graph`` automation, or for non-interactive
runs).  User-supplied identifiers are always trusted (no prompt).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

from langchain_core.messages import ToolMessage

import agents
from config import validate_config
from graph import build_graph, build_graph_only
from user_confirmation import IdentityConfirmationStore, StdinIdentityConfirmationStore

# (tool_name, tool_call_id, filename) — initial tools first, pivot tools after.
# Pivot tool files are written by pivot_researcher_node during a full run;
# they are optional for --only-graph.
_CACHED_TOOL_SPECS: list[tuple[str, str, str]] = [
    ("check_haveibeenpwned",       "hibp",    "tool_check_haveibeenpwned.json"),
    ("search_username_maigret",    "maigret", "tool_search_username_maigret.json"),
    ("check_email_holehe",         "holehe",  "tool_check_email_holehe.json"),
    ("check_google_account_ghunt", "ghunt",   "tool_check_google_account_ghunt.json"),
    ("check_github_account",       "github",  "tool_check_github_account.json"),
    ("lookup_phone",               "phone",   "tool_lookup_phone.json"),
]


# ---------------------------------------------------------------------------
# Identity loading
# ---------------------------------------------------------------------------

def _load_lines(path: str) -> list[str]:
    """Read one identifier per line from a .txt file, skipping blanks and '# …' comments."""
    out: list[str] = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line)
    return out


def _dedup_preserve_order(values: list[str], *, lower: bool = True) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for v in values:
        v = v.strip()
        if not v:
            continue
        key = v.lower() if lower else v
        if key in seen:
            continue
        seen.add(key)
        out.append(v)
    return out


def _collect_identities(args: argparse.Namespace) -> tuple[list[str], list[str], list[str], str]:
    """Merge positional / repeated CLI flags / bulk .txt files into deduped lists.

    Returns (emails, usernames, phones, full_name).
    Raises SystemExit if the resulting email list is empty.
    """
    emails_raw: list[str] = []
    if args.email_positional:
        emails_raw.append(args.email_positional)
    emails_raw.extend(args.email or [])
    if args.emails_file:
        emails_raw.extend(_load_lines(args.emails_file))

    usernames_raw: list[str] = list(args.username or [])
    if args.usernames_file:
        usernames_raw.extend(_load_lines(args.usernames_file))

    phones_raw: list[str] = list(args.phone or [])
    if args.phones_file:
        phones_raw.extend(_load_lines(args.phones_file))

    emails = [e for e in _dedup_preserve_order(emails_raw) if "@" in e]
    usernames = _dedup_preserve_order(usernames_raw)
    phones = _dedup_preserve_order(phones_raw, lower=False)
    full_name = (args.name or "").strip()

    if not emails:
        print(
            "Error: please provide at least one email address "
            "(positional, --email, or --emails-file).",
            file=sys.stderr,
        )
        sys.exit(1)

    # If no username supplied, derive one from the local-part of the primary email.
    if not usernames:
        usernames = [emails[0].split("@", 1)[0]]

    return emails, usernames, phones, full_name


# ---------------------------------------------------------------------------
# Core execution
# ---------------------------------------------------------------------------

def run_assessment(
    emails: list[str],
    usernames: list[str],
    *,
    phones: list[str] | None = None,
    full_name: str = "",
    verbose: bool = False,
    auto_yes: bool = False,
    output_dir: str = "debug_output",
    confirmation_store: IdentityConfirmationStore | None = None,
) -> dict:
    """Run the full OSINT data-collection and risk-scoring pipeline.

    Parameters
    ----------
    emails:
        Target email addresses (at least one).  ``emails[0]`` becomes the
        canonical PERSON node id (``person:{emails[0].lower()}``).
    usernames:
        Target usernames / handles.  ``usernames[0]`` is the primary one.
    phones:
        Optional phone numbers.  Stored as PHONE nodes; not yet consumed by
        any tool, but available to the adviser and any future tools.
    full_name:
        Optional real name; attached as an attribute on the PERSON node.
    verbose:
        Print per-node banners to stderr while running.
    auto_yes:
        Auto-accept pivot-discovered identifier prompts.  Ignored when
        ``confirmation_store`` is supplied (the store decides on its own).
    output_dir:
        Directory where per-tool debug JSONs and state snapshots are written.
        Defaults to ``"debug_output"`` (legacy CLI behaviour).  The web
        backend passes a per-run subdirectory.
    confirmation_store:
        Optional pre-built confirmation store.  When ``None`` (CLI path) a
        ``StdinIdentityConfirmationStore`` is created with ``auto_yes``.
        The web backend supplies its own subclass.
    """
    validate_config()
    print("[DEBUG] Config validated.", file=sys.stderr)

    agents.set_verbose(verbose)
    agents.set_output_dir(output_dir)

    if confirmation_store is None:
        confirmation_store = StdinIdentityConfirmationStore(auto_yes=auto_yes)
    agents.set_confirmation_store(confirmation_store)
    if auto_yes:
        print("[DEBUG] --auto-yes: pivot prompts will be auto-accepted.", file=sys.stderr)

    phones = phones or []
    primary_email = emails[0]
    primary_username = usernames[0]

    print(
        f"[DEBUG] Target: emails={emails}, usernames={usernames}, "
        f"phones={phones}, name={full_name!r}",
        file=sys.stderr,
    )

    graph = build_graph()
    print("[DEBUG] Graph built. Starting invoke...", file=sys.stderr)

    initial_state = {
        "messages": [],
        "email": primary_email,
        "username": primary_username,
        "emails": emails,
        "usernames": usernames,
        "phones": phones,
        "full_name": full_name,
        "osint_graph": {},
        "graph_mutations": [],
        "risk_assessment": {},
        "findings": [],
    }

    if verbose:
        _log(
            f"Starting OSINT collection for "
            f"{len(emails)} email(s), {len(usernames)} username(s), "
            f"{len(phones)} phone(s), name={full_name or '-'}"
        )
        _log("Running pipeline: tool_runner → graph_updater → pivot_researcher → "
             "finding_analyst → risk_scorer …")

    print("[DEBUG] Invoking pipeline (this may take several minutes)...", file=sys.stderr)
    result = graph.invoke(initial_state)
    print("[DEBUG] Pipeline finished.", file=sys.stderr)

    if verbose:
        mutations = result.get("graph_mutations", [])
        applied = sum(1 for m in mutations if m.get("status") == "applied")
        n_findings = len(result.get("findings", []))
        _log(
            f"Pipeline complete — {applied}/{len(mutations)} adapters applied mutations, "
            f"{n_findings} findings classified."
        )

    _save_debug_state_artifacts(result, output_dir=output_dir)
    _save_confirmation_store(confirmation_store, output_dir=output_dir)

    return {
        "risk_assessment": result.get("risk_assessment", {}),
        "osint_graph": result.get("osint_graph", {}),
        "graph_mutations": result.get("graph_mutations", []),
        "findings": result.get("findings", []),
        "identity_confirmations": confirmation_store.to_dict(),
        "inputs": {
            "emails": emails,
            "usernames": usernames,
            "phones": phones,
            "full_name": full_name,
        },
    }


def _load_cached_messages(debug_dir: str = "debug_output") -> list[ToolMessage]:
    """Build ToolMessages from the last saved tool-output JSONs in ``debug_output/``.

    Loads the fixed initial + GitHub pivot files first, then dynamically scans
    for any per-identifier or pivot files written during a previous full run.
    """
    messages: list[ToolMessage] = []
    for name, call_id, filename in _CACHED_TOOL_SPECS:
        path = os.path.join(debug_dir, filename)
        if not os.path.exists(path):
            print(f"[WARN] --only-graph: cache file not found, skipping: {path}", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as fh:
            content = fh.read()
        messages.append(ToolMessage(content=content, tool_call_id=call_id, name=name))
        print(f"[DEBUG] --only-graph: loaded {filename}", file=sys.stderr)

    # Dynamic per-identifier + pivot files.  Filenames produced by tool_runner /
    # pivot_researcher follow the convention tool_{name}_{slug}.json and
    # tool_pivot_{name}_{slug}.json respectively.
    _DYNAMIC_PREFIXES: list[tuple[str, str, str]] = [
        ("check_haveibeenpwned",       "tool_check_haveibeenpwned_",       "hibp"),
        ("search_username_maigret",    "tool_search_username_maigret_",    "maigret"),
        ("check_email_holehe",         "tool_check_email_holehe_",         "holehe"),
        ("check_google_account_ghunt", "tool_check_google_account_ghunt_", "ghunt"),
        ("lookup_phone",               "tool_lookup_phone_",               "phone"),
        ("search_username_maigret",    "tool_pivot_search_username_maigret_", "maigret"),
        ("check_email_holehe",         "tool_pivot_check_email_holehe_",      "holehe"),
        ("check_haveibeenpwned",       "tool_pivot_check_haveibeenpwned_",    "hibp"),
        ("check_github_account",       "tool_pivot_check_github_account_",    "github"),
        ("web_search",                 "tool_pivot_web_search_",              "web"),
    ]
    try:
        existing = sorted(os.listdir(debug_dir))
    except OSError:
        existing = []
    for tool_name, prefix, kind in _DYNAMIC_PREFIXES:
        for fname in existing:
            if not (fname.startswith(prefix) and fname.endswith(".json")):
                continue
            # Skip the canonical (non-suffixed) files already loaded above.
            if fname in {f for _, _, f in _CACHED_TOOL_SPECS}:
                continue
            path = os.path.join(debug_dir, fname)
            safe_id = fname[len(prefix):-len(".json")]
            with open(path, encoding="utf-8") as fh:
                content = fh.read()
            messages.append(
                ToolMessage(
                    content=content,
                    tool_call_id=f"{kind}_{safe_id}",
                    name=tool_name,
                )
            )
            print(f"[DEBUG] --only-graph: loaded {fname}", file=sys.stderr)

    return messages


def run_assessment_only_graph(
    emails: list[str],
    usernames: list[str],
    *,
    phones: list[str] | None = None,
    full_name: str = "",
    verbose: bool = False,
    auto_yes: bool = False,
    output_dir: str = "debug_output",
) -> dict:
    """Re-run graph + scoring pipeline using cached tool JSONs from ``output_dir``.

    Identical to ``run_assessment()`` but skips ``tool_runner`` and
    ``pivot_researcher``, so no OSINT tools are called and no prompts fire.
    The ``auto_yes`` argument is accepted for CLI symmetry but has no effect.
    """
    validate_config()
    agents.set_verbose(verbose)
    agents.set_output_dir(output_dir)

    confirmation_store = IdentityConfirmationStore(auto_yes=True)
    agents.set_confirmation_store(confirmation_store)

    phones = phones or []
    primary_email = emails[0]
    primary_username = usernames[0]

    cached_messages = _load_cached_messages(debug_dir=output_dir)
    if not cached_messages:
        raise RuntimeError(
            f"No cached tool results found in {output_dir}/. "
            "Run without --only-graph first to populate the cache."
        )

    graph = build_graph_only()
    initial_state = {
        "messages": cached_messages,
        "email": primary_email,
        "username": primary_username,
        "emails": emails,
        "usernames": usernames,
        "phones": phones,
        "full_name": full_name,
        "osint_graph": {},
        "graph_mutations": [],
        "risk_assessment": {},
        "findings": [],
    }

    print("[DEBUG] --only-graph: invoking graph_updater → finding_analyst → risk_scorer …", file=sys.stderr)
    result = graph.invoke(initial_state)
    print("[DEBUG] --only-graph: pipeline finished.", file=sys.stderr)

    _save_debug_state_artifacts(result, output_dir=output_dir)
    return {
        "risk_assessment": result.get("risk_assessment", {}),
        "osint_graph": result.get("osint_graph", {}),
        "graph_mutations": result.get("graph_mutations", []),
        "findings": result.get("findings", []),
        "inputs": {
            "emails": emails,
            "usernames": usernames,
            "phones": phones,
            "full_name": full_name,
        },
    }


def _save_debug_state_artifacts(result: dict, *, output_dir: str = "debug_output") -> None:
    """Save final graph/scoring state snapshots to ``<output_dir>/*.json``."""
    os.makedirs(output_dir, exist_ok=True)

    artifacts = {
        "last_osint_graph.json": result.get("osint_graph", {}),
        "last_graph_mutations.json": result.get("graph_mutations", []),
        "last_risk_assessment.json": result.get("risk_assessment", {}),
        "last_findings.json": result.get("findings", []),
        "last_inputs.json": {
            "emails": result.get("emails") or [],
            "usernames": result.get("usernames") or [],
            "phones": result.get("phones") or [],
            "full_name": result.get("full_name") or "",
        },
    }

    for filename, payload in artifacts.items():
        path = os.path.join(output_dir, filename)
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, default=str)
        except OSError as exc:
            print(f"[DEBUG] Could not write debug artifact {path}: {exc}", file=sys.stderr)


def _save_confirmation_store(
    store: IdentityConfirmationStore,
    *,
    output_dir: str = "debug_output",
) -> None:
    """Persist the user's identity-confirmation decisions for the adviser module."""
    path = os.path.join(output_dir, "last_identity_confirmations.json")
    try:
        store.save(path)
        print(
            f"[DEBUG] Saved identity confirmations ({len(store.to_dict())} entries) to {path}.",
            file=sys.stderr,
        )
    except OSError as exc:
        print(f"[DEBUG] Could not write {path}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _log(msg: str) -> None:
    """Print a timestamped progress line to stderr."""
    print(f"[*] {msg}", file=sys.stderr)


def _format_report(primary_email: str, data: dict) -> str:
    """Format the structured risk-assessment data as a readable text report."""
    assessment = data.get("risk_assessment", {})
    mutations = data.get("graph_mutations", [])
    findings = data.get("findings", [])
    inputs = data.get("inputs", {})

    lines: list[str] = [
        f"# OSINT Risk Assessment — {primary_email}",
        "",
        "## Inputs",
        f"  emails:    {inputs.get('emails', [primary_email])}",
        f"  usernames: {inputs.get('usernames', [])}",
        f"  phones:    {inputs.get('phones', [])}",
        f"  name:      {inputs.get('full_name', '') or '-'}",
        "",
        "## Pipeline Summary",
    ]

    for m in mutations:
        status = m.get("status", "?")
        tool = m.get("tool_name", "?")
        count = m.get("mutation_count", 0)
        if status == "applied":
            lines.append(f"  ✓  {tool}: {count} graph mutations applied")
        elif status == "error":
            lines.append(f"  ✗  {tool}: ERROR — {m.get('error', '')}")
        elif status == "skipped":
            lines.append(f"  -  {tool}: skipped ({m.get('reason', '')})")

    if findings:
        lines += ["", f"## Findings Classified ({len(findings)} total)"]
        by_type: dict[str, list[dict]] = {}
        for f in findings:
            ft = f.get("finding_type", "UNKNOWN")
            by_type.setdefault(ft, []).append(f)
        for ftype, items in sorted(by_type.items()):
            lines.append(f"\n### {ftype} ({len(items)} finding{'s' if len(items) != 1 else ''})")
            for item in items:
                conf = item.get("confidence", 0)
                src = item.get("source_tool", "?")
                desc = item.get("description", "")
                lines.append(f"  [{src}] (conf={conf:.2f}) {desc}")

    lines += ["", "## Risk Assessment (Structured)", ""]
    lines.append("```json")
    lines.append(json.dumps(assessment, indent=2, default=str))
    lines.append("```")

    warnings = assessment.get("warnings", [])
    if warnings:
        lines += ["", "## Warnings"]
        for w in warnings:
            lines.append(f"  ⚠  {w}")

    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="OSINT Risk Assessment Engine.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "email_positional",
        nargs="?",
        default="",
        metavar="EMAIL",
        help="Primary email (backward-compatible positional form).",
    )
    parser.add_argument(
        "--email", action="append", default=[], metavar="ADDR",
        help="Add an email to investigate (repeatable).",
    )
    parser.add_argument(
        "--emails-file", default="", metavar="PATH",
        help="Read emails from a .txt file (one per line, '#' = comment).",
    )
    parser.add_argument(
        "-u", "--username", action="append", default=[], metavar="HANDLE",
        help="Add a username to investigate (repeatable).",
    )
    parser.add_argument(
        "--usernames-file", default="", metavar="PATH",
        help="Read usernames from a .txt file.",
    )
    parser.add_argument(
        "--phone", action="append", default=[], metavar="NUMBER",
        help="Add a phone number (repeatable). Not yet consumed by any tool.",
    )
    parser.add_argument(
        "--phones-file", default="", metavar="PATH",
        help="Read phone numbers from a .txt file.",
    )
    parser.add_argument(
        "--name", default="", metavar="\"Full Name\"",
        help="Personal name; attached to the PERSON node attributes.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Print per-node progress to stderr.",
    )
    parser.add_argument(
        "-y", "--auto-yes", action="store_true",
        help="Auto-accept every pivot-identity confirmation prompt.",
    )
    parser.add_argument(
        "--only-graph", action="store_true",
        help="Skip tool calls and pivot; rebuild graph from cached debug_output/ JSONs.",
    )
    return parser


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()

    emails, usernames, phones, full_name = _collect_identities(args)

    try:
        if args.only_graph:
            data = run_assessment_only_graph(
                emails, usernames,
                phones=phones, full_name=full_name,
                verbose=args.verbose, auto_yes=args.auto_yes,
            )
        else:
            data = run_assessment(
                emails, usernames,
                phones=phones, full_name=full_name,
                verbose=args.verbose, auto_yes=args.auto_yes,
            )
    except EnvironmentError as exc:
        print(f"\nConfiguration error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"\nError during assessment: {exc}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    primary_email = emails[0]
    report = _format_report(primary_email, data)

    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_email = primary_email.replace("@", "_at_").replace(".", "_")
    filename = os.path.join(reports_dir, f"{safe_email}_{ts}.md")
    with open(filename, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n[✓] Report saved to: {filename}", file=sys.stderr)

    sep = "=" * 80
    print(f"\n{sep}")
    print("   OSINT RISK ASSESSMENT — STRUCTURED RESULTS")
    print(sep)
    print(report)
    print(sep)


if __name__ == "__main__":
    main()
