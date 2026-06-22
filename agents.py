"""Agent-node definitions for the LangGraph workflow.

Pipeline nodes
--------------
1. **tool_runner**       - Directly calls every OSINT tool with the email /
   username from state.  No LLM involvement.

2. **graph_updater**     - Applies tool-specific graph mutations from raw
   ToolMessage payloads (adapters: HIBP, Holehe, Maigret, GHunt).

3. **finding_analyst**   - LLM node that reads all tool outputs, classifies
   each piece of discovered data into a typed Finding from the taxonomy, and
   adds FINDING nodes to the knowledge graph.

4. **risk_scorer**       - Propagates and scores risk across the full graph;
   extracts critical attack paths.
"""

from __future__ import annotations

import json
import os
import re
import sys
import textwrap
from typing import Any, Callable

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field

from adapters.common import (
    extract_institution_domain,
    normalize_phone,
    phone_node_id,
    slugify,
)
from adapters.findings_adapter import FINDING_TAXONOMY, findings_result_to_mutations
from adapters.ghunt_adapter import ghunt_result_to_mutations
from adapters.github_adapter import github_result_to_mutations
from adapters.hibp_adapter import apply_mutations, hibp_result_to_mutations
from adapters.holehe_adapter import holehe_result_to_mutations
from adapters.maigret_adapter import maigret_result_to_mutations
from adapters.phone_adapter import phoneinfoga_result_to_mutations
from adapters.web_search_adapter import web_search_result_to_mutations
import config
from osint_risk_graph import EdgeType, NodeType, OSINTRiskGraph, OSINTRiskGraphError
from state import AgentState
from tools import (
    check_haveibeenpwned,
    check_email_holehe,
    check_google_account_ghunt,
    check_github_account,
    lookup_phone,
    search_username_maigret,
    web_search,
)
from user_confirmation import IdentityConfirmationStore

# ---------------------------------------------------------------------------
# Verbose mode — toggled from main.py via set_verbose()
# ---------------------------------------------------------------------------

_VERBOSE: bool = False
_MAX_CONTENT_LEN: int = 800
_DEBUG_DIR: str = "debug_output"


def set_output_dir(path: str) -> None:
    """Override the directory where ``_dump_debug`` writes per-tool artefacts.

    Called by main.py (CLI) or the web backend before invoking the graph.
    When unset, defaults to ``"debug_output"`` — preserves legacy behaviour.
    """
    global _DEBUG_DIR
    _DEBUG_DIR = path


def get_output_dir() -> str:
    """Return the currently active debug-output directory."""
    return _DEBUG_DIR


def _dump_debug(filename: str, content: str) -> None:
    """Write untruncated content to a file for debugging."""
    os.makedirs(_DEBUG_DIR, exist_ok=True)
    filepath = os.path.join(_DEBUG_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)


def set_verbose(enabled: bool) -> None:
    """Enable or disable per-node verbose logging."""
    global _VERBOSE
    _VERBOSE = enabled


# ---------------------------------------------------------------------------
# Identity confirmation store — set from main.py before invoking the graph
# ---------------------------------------------------------------------------

_CONFIRMATION_STORE: IdentityConfirmationStore | None = None


def set_confirmation_store(store: IdentityConfirmationStore) -> None:
    """Register the confirmation store used by pivot_researcher_node."""
    global _CONFIRMATION_STORE
    _CONFIRMATION_STORE = store


def _get_confirmation_store() -> IdentityConfirmationStore:
    """Return the active confirmation store, defaulting to auto-yes if unset.

    Defaulting to auto-yes keeps non-interactive callers (tests, --only-graph
    without --auto-yes) from hanging on an unexpected ``input()``.
    """
    global _CONFIRMATION_STORE
    if _CONFIRMATION_STORE is None:
        _CONFIRMATION_STORE = IdentityConfirmationStore(auto_yes=True)
    return _CONFIRMATION_STORE


def _vlog(section: str, text: str) -> None:
    """Print a formatted verbose log line to stderr."""
    if not _VERBOSE:
        return
    border = "─" * 72
    print(f"\n┌{border}┐", file=sys.stderr)
    print(f"│  {section}", file=sys.stderr)
    print(f"├{border}┤", file=sys.stderr)
    for line in text.splitlines():
        print(f"│  {line}", file=sys.stderr)
    print(f"└{border}┘", file=sys.stderr)


# ---------------------------------------------------------------------------
# OSINT tools registry
# ---------------------------------------------------------------------------

TOOLS = [
    check_haveibeenpwned,
    search_username_maigret,
    check_email_holehe,
    check_google_account_ghunt,
]

ADAPTER_REGISTRY: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "check_haveibeenpwned": hibp_result_to_mutations,
    "check_email_holehe": holehe_result_to_mutations,
    "search_username_maigret": maigret_result_to_mutations,
    "check_google_account_ghunt": ghunt_result_to_mutations,
    "check_github_account": github_result_to_mutations,
    "lookup_phone": phoneinfoga_result_to_mutations,
    "web_search": web_search_result_to_mutations,
}

# Tools available to the pivot_researcher LLM for follow-up investigations.
# Note: web_search is intentionally NOT in ADAPTER_REGISTRY — its results are
# leads (URLs / snippets), not graph entities.  The finding_analyst reads the
# resulting ToolMessage as part of its context and may emit FINDING nodes.
_PIVOT_TOOL_MAP: dict[str, Any] = {
    "check_github_account": check_github_account,
    "check_haveibeenpwned": check_haveibeenpwned,
    "search_username_maigret": search_username_maigret,
    "check_email_holehe": check_email_holehe,
    "web_search": web_search,
}

# Per-iteration cap on web_search calls: keeps the LLM from spending the whole
# pivot budget on shallow Google queries.  Set to 5 (≈ 15 web searches over the
# default 3-iteration loop).
_MAX_WEB_SEARCHES_PER_ITERATION = 5

DEFAULT_RISK_SCORER_CONFIG: dict[str, Any] = {
    "decay_factor": 0.6,
    "epsilon": 1e-4,
    "max_iterations": 100,
    "k_paths": 3,
    "seed_base_risk_threshold": 0.7,
    "seed_node_types": [NodeType.PASSWORD.value, NodeType.BREACH.value, NodeType.FINDING.value],
}


# ---------------------------------------------------------------------------
# Pydantic models for structured LLM output
# ---------------------------------------------------------------------------

class FindingItem(BaseModel):
    """A single classified finding extracted from OSINT tool data."""

    finding_type: str = Field(
        description=(
            "Category from the taxonomy. Must be one of: "
            + ", ".join(FINDING_TAXONOMY.keys())
        )
    )
    description: str = Field(
        description="Short description of what was found (1–2 sentences)."
    )
    evidence: str = Field(
        description="Concrete piece of data from the tool output supporting this finding."
    )
    source_tool: str = Field(
        description=(
            "Name of the tool that provided the data: hibp, holehe, maigret, "
            "ghunt, github, web_search, or llm_inference (for cross-source findings)."
        )
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description=(
            "How certain you are this inference is TRUE — NOT how important it "
            "is (0.0–1.0). A trivially-true but unimportant fact still has high "
            "confidence; its low importance is expressed via `specificity`, not "
            "here."
        ),
    )
    specificity: str = Field(
        default="PARTIAL",
        description=(
            "How SPECIFIC and ACTIONABLE this finding is, independent of "
            "confidence. Exactly one of:\n"
            "  GENERIC — obvious/expected, adds little (e.g. 'the target is from "
            "Spain' inferred from language or timezone). GENERIC even at "
            "confidence 1.0.\n"
            "  PARTIAL — narrows the target but is not directly actionable "
            "(a region, an age range, a broad interest).\n"
            "  PRECISE — specific and actionable (the city/neighbourhood of "
            "residence, a concrete reusable credential pattern, a named employer "
            "enabling pretexting).\n"
            "When in doubt between two tiers, pick the LOWER one."
        ),
    )
    evidence_node_ids: list[str] = Field(
        default_factory=list,
        description=(
            "MANDATORY — list canonical graph node IDs whose data this inference "
            "draws upon. Examples: ['breach:shotbow', 'breach:deezer'] for a "
            "credential-reuse finding; ['email:jane.doe@mail.example.edu', "
            "'institution:example-edu', 'social:github'] for a deanonymization finding. "
            "Cite ONLY IDs that appear VERBATIM in the 'Available graph nodes' "
            "inventory in the prompt. Returning an empty list will penalize the "
            "finding's weight as it indicates the inference is not anchored to "
            "any specific data point in the graph."
        ),
    )


class FindingsReport(BaseModel):
    """Structured list of findings produced by the LLM analyst."""

    findings: list[FindingItem] = Field(
        description="All classified findings extracted from the OSINT tool outputs."
    )


# ---------------------------------------------------------------------------
# Pivot researcher — prompt and LLM singleton
# ---------------------------------------------------------------------------

PIVOT_RESEARCHER_SYSTEM = """\
You are an advanced OSINT pivot analyst.  Your role is to expand an initial
OSINT investigation by identifying and acting on NEW leads discovered in the
initial tool results.

## What is a pivot?

A pivot is when a newly discovered piece of intelligence (e.g. a GitHub username,
a secondary email found in commit history, or an alias found in a profile) becomes
the input to another tool.  Classic pivot chain example:
  Maigret finds GitHub account → GitHub API reveals alias "3nclenque" and commit emails
  → Maigret searches the alias → HIBP checks each discovered email for breaches.

## Available pivot tools

1. check_github_account(username)
   Queries the GitHub REST API: public profile (real name, company, location, bio,
   Twitter handle), repo list with languages/topics, and emails extracted from commit
   author metadata.  Commit emails often reveal real identity and institutional affiliation.

2. check_haveibeenpwned(email)
   Checks whether an email was exposed in known data breaches.  Call this ONLY for
   SECONDARY emails discovered through a pivot (e.g. from GitHub commits), NEVER for
   the primary target email (already checked in the initial scan).

3. search_username_maigret(username)
   Searches a username across 3 000+ social networks.  Call this ONLY for SECONDARY
   usernames (aliases) listed in the SECONDARY IDENTITY CANDIDATES section below — never
   for the primary target username (already searched in the initial scan).
   DEPTH LIMIT: do NOT call this on any username found INSIDE a previous
   search_username_maigret result; only act on candidates from initial results or
   first-level pivots (check_github_account, check_google_account_ghunt).

4. check_email_holehe(email)
   Checks email registration on 120+ platforms.  Call this ONLY for SECONDARY emails
   listed in the SECONDARY IDENTITY CANDIDATES section, NEVER for the primary target
   email (already checked).

5. web_search(query, count)
   Generic open-web search via the Brave Search API.  Use it whenever no other
   tool can answer the question — typically to find:
     - the target's personal pages, CVs, theses, blogs by REAL NAME
     - leaks, pastes or documents that mention an email / username / phone
     - profiles on platforms not covered by Maigret/Holehe (LinkedIn,
       ResearchGate, Academia.edu, Medium, HuggingFace, GitLab …)
     - institutional / professional context tied to a known identifier

   COMPOSE GOOGLE-STYLE DORKS, not natural-language questions.  Examples:
     "Alice Example" site:linkedin.com
     "alice@example.com" filetype:pdf
     "+34600000000" -site:phone-numbers.com
     "alicedev" (site:gitlab.com OR site:huggingface.co)
     intitle:"Alice Example" "thesis" OR "tesis"
     "Alice Example" "Example University" OR "students"

   Operators supported: ``site:``, ``intitle:``, ``inurl:``, ``filetype:``,
   ``"exact phrase"``, ``OR``, ``-exclude``, parentheses for grouping.

   RULES:
   - Maximum 5 web_search calls per iteration; further calls are blocked.
   - web_search results are LEADS, not nodes.  Useful URLs/snippets are read
     by the downstream finding_analyst, which decides what to record.
   - Each query must combine AT LEAST ONE of the user's confirmed identifiers
     (real name, email, username, phone) with a precision operator
     (``site:``, ``filetype:``, ``intitle:``, ``intext:``).  Bare queries
     like ``Alice Example`` are wasteful.
   - Never repeat a query verbatim; rephrase if a first attempt was thin.
   - Prefer DEEP queries that surface concrete information over BROAD ones
     that return generic landing pages.

## SECONDARY IDENTITY CANDIDATES

The context you receive includes a section:

  SECONDARY IDENTITY CANDIDATES (detected deterministically from tool results):
  - Username "alias" (source: ..., confidence: X.XX)
  - Email "addr@..." (source: ..., confidence: X.XX)

These candidates were extracted deterministically from tool outputs — they are real
data found in the results, not guesses.  You MUST restrict search_username_maigret
and check_email_holehe calls to usernames/emails that appear in this section.

## Decision rules — follow strictly

1. If Maigret OR Holehe confirm a GitHub account → call check_github_account with the
   GitHub username (same as searched username unless results explicitly show another).

2. If check_github_account returns emails in discovered_emails that differ from the
   primary target email → call check_haveibeenpwned for each unique address.

3. For each USERNAME candidate in SECONDARY IDENTITY CANDIDATES with confidence ≥ 0.70:
   a. Reason whether the source (e.g. "GitHub display name on the same account")
      indicates this is a real alias of the target person.
   b. If yes → call search_username_maigret on that alias.
   c. After getting Maigret results for the alias, if new EMAILS are found in
      those results → call check_haveibeenpwned on each new email.

4. For each EMAIL candidate in SECONDARY IDENTITY CANDIDATES with confidence ≥ 0.70:
   reason whether the email likely belongs to the target (not just a collaborator),
   and if so → call check_email_holehe on it.

5. NEVER call any tool on the primary target username or email (already done).
6. NEVER repeat a tool call with the same arguments.
7. NEVER call search_username_maigret on usernames found inside a previous
   search_username_maigret result (depth limit = 1).
8. If no GitHub account was found, no candidate aliases remain, and no new email
   leads exist → respond with plain text (no tool calls) to signal you are done.

Think step by step:
  1. Does Maigret or Holehe confirm GitHub? → call check_github_account.
  2. Did GitHub reveal new emails? → call check_haveibeenpwned on each.
  3. Are there USERNAME candidates? → reason → call search_username_maigret.
  4. Did the alias Maigret search reveal new emails? → call check_haveibeenpwned.
  5. Are there EMAIL candidates likely belonging to the target? → call check_email_holehe.
  6. Is there a confirmed real name or institutional affiliation? → run
     web_search dorks combining the name with site:/filetype:/intitle:
     to find personal pages, theses, CVs and platform profiles outside
     Maigret/Holehe coverage.  Also dork the email/phone against
     filetype:pdf/filetype:csv/filetype:txt to surface leaks and pastes.
Prefer depth (targeted pivots per lead) over breadth.
"""

_pivot_llm = None


def _get_pivot_llm():
    global _pivot_llm
    if _pivot_llm is None:
        llm = ChatGoogleGenerativeAI(
            model=config.ANALYST_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0,
            timeout=90,
        )
        _pivot_llm = llm.bind_tools(list(_PIVOT_TOOL_MAP.values()))
    return _pivot_llm


# ---------------------------------------------------------------------------
# Lazy LLM singleton for finding_analyst
# ---------------------------------------------------------------------------

_analyst_llm = None


def _get_analyst_llm():
    global _analyst_llm
    if _analyst_llm is None:
        llm = ChatGoogleGenerativeAI(
            model=config.ANALYST_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.0,   # deterministic — classification task
        )
        _analyst_llm = llm.with_structured_output(FindingsReport)
    return _analyst_llm


# ---------------------------------------------------------------------------
# Finding analyst prompt
# ---------------------------------------------------------------------------

def _build_taxonomy_section() -> str:
    lines = ["Available finding_type values and their meanings:"]
    for key, meta in FINDING_TAXONOMY.items():
        lines.append(f"  • {key} (base_risk={meta['base_risk']:.2f}): {meta['description']}")
    return "\n".join(lines)


FINDING_ANALYST_SYSTEM = """\
You are a senior cybersecurity threat intelligence analyst.
Your task is to reason across OSINT tool outputs and produce inferred insights
about the target's risk profile, each rated HONESTLY for how specific and
actionable it is — including conservative, low-value inferences where that is
the truth.

## CRITICAL DISTINCTION — what you must NOT do

Do NOT classify data that is already directly represented as a graph node:
  ✗ "Email found in Shotbow breach"          ← already a BREACH node
  ✗ "Twitter account registered via Holehe"  ← already a SOCIAL_ACCOUNT node
  ✗ "Username janedoe found on GitHub"       ← already a SOCIAL_ACCOUNT node
  ✗ "Passwords exposed"                      ← already captured in breach edges

Those are structured facts. You add ZERO new information by listing them.

## What you MUST do instead

Reason across sources to produce findings that CANNOT be derived mechanically
from the raw data.  Ask yourself:
  - What does the COMBINATION of these data points imply?
  - What behavioral patterns or interests can be inferred?
  - What specific attack vectors does this profile enable?
  - What sensitive domains (health, finance, location, religion …) can be inferred
    from the breach context or platform choice?

Examples of valid inferred findings, each annotated with its specificity tier
(see Output rules) so you can calibrate. Strong-sounding findings are OFTEN only
PARTIAL or GENERIC — most findings are not PRECISE:
  ✓ "Three separate breaches expose passwords → high credential-reuse risk"
     (CREDENTIAL_REUSE_RISK, PRECISE — a concrete, actionable attack)
  ✓ "Real name + profile photo + a resolved city node → locatable to a specific
     city" (IDENTITY_DEANONYMIZATION, PRECISE — anchored to a city)
  ✓ "TradingView + multiple tech platforms → likely crypto/finance interest"
     (FINANCIAL_BEHAVIOR_INDICATOR, PARTIAL — an interest, not yet actionable)
  ✓ "Gaming + tech + trading platforms → probably a young technical user"
     (BEHAVIORAL_PROFILE, PARTIAL — a broad demographic guess)
  ✓ "Phone country code +34 and Spanish-language activity → the target is in
     Spain" (LOCATION_INFERENCE, GENERIC — country-level only, obvious, low value)

## Available finding_type categories

{taxonomy}

## Output rules
- Produce ONLY findings that require reasoning or domain knowledge.
- Each finding must state the specific data points it is based on in 'evidence'.
- Set confidence = 1.0 only when the inference is near-certain; use 0.6–0.8 for
  likely inferences; 0.4–0.6 for speculative but plausible ones.
- Set `specificity` to how SPECIFIC and ACTIONABLE the finding is, NOT how sure
  you are of it (that is confidence):
    GENERIC — obvious/expected (the target's home country from language/timezone);
    PARTIAL — narrows the target but not directly actionable (region, age range);
    PRECISE — specific and actionable (city/neighbourhood, a reusable credential
              pattern, a named employer enabling pretexting).
  Governing principle: a finding can be NO MORE SPECIFIC than the data that
  supports it. A phone country code supports only country-level location →
  GENERIC; inferring a city from it is not justified. PRECISE requires a
  genuinely fine-grained anchor in the evidence. Most findings are PARTIAL;
  reserve PRECISE for the minority that are truly actionable. An obvious fact is
  GENERIC even at confidence 1.0. When in doubt, pick the LOWER tier.
- source_tool = "llm_inference" for cross-source findings; use the specific tool
  name only when the insight comes from a single tool's data.
- Prefer depth over breadth: 3–8 well-reasoned findings beat 15 shallow ones.
- Write `description` and `evidence` in English, even when the underlying data
  (names, locations, breach text) is in another language. Your prose is English.
- If no meaningful inference can be made beyond the raw data, return an empty list.

## Citing evidence: `evidence_node_ids` (MANDATORY for every finding)
For EVERY finding you MUST populate `evidence_node_ids` with the canonical
graph node IDs whose information your inference draws upon.  Returning an
empty list is reserved for the rare case where the finding is purely contextual.

The user prompt includes a section "=== Available graph nodes ===" listing
the IDs you can cite.  IDs follow the format ``<type>:<value>`` — copy them
VERBATIM from the inventory.  Examples of generic ID shapes you'll see:
    [BREACH]      breach:<breach_name>
    [EMAIL]       email:<address>
    [USERNAME]    username:<handle>
    [SOCIAL]      social:<platform>
    [PHONE]       phone:<e164_number>
    [INSTITUTION] institution:<domain_slug>
    [PASSWORD]    password:<hash>

How to cite well:
- A CREDENTIAL_REUSE_RISK finding typically cites the breach nodes it derives
  from: e.g. ``["breach:<a>", "breach:<b>", "breach:<c>"]``.
- A cross-source IDENTITY_DEANONYMIZATION finding cites the heterogeneous
  evidence it correlates: e.g. an email, a social account, and an institution
  node — ``["email:<addr>", "social:<platform>", "institution:<domain>"]``.
- A LOCATION_INFERENCE finding cites the geographic anchors it actually has.
  A phone COUNTRY code supports only country-level location (GENERIC); a
  city/neighbourhood needs a finer anchor (a resolved city node, a geotagged
  account/breach).

Rules:
- Cite IDs EXACTLY as they appear in the inventory.  Invented IDs are filtered out.
- Cite the nodes your inference genuinely draws on — no more, no less. Listing
  extra IDs does NOT make a finding stronger or more specific; the number of
  cited IDs is judged separately from relevance, so do not pad it.
- A finding's marginal value is low when the IDs it cites are already high-risk
  seeds (BREACH / PASSWORD / base_risk ≥ 0.7): restating "the user is in a
  breach" adds nothing.
- An empty list is treated as 'no anchored evidence'; cite the real anchors.
""".format(taxonomy=_build_taxonomy_section())


# ---------------------------------------------------------------------------
# Shared graph helpers
# ---------------------------------------------------------------------------

def _tail_tool_messages(messages: list) -> list[ToolMessage]:
    """Return the contiguous ToolMessage block at the end of history."""
    tool_msgs: list[ToolMessage] = []
    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            tool_msgs.insert(0, msg)
        elif tool_msgs:
            break
    return tool_msgs


def _load_osint_graph_from_state(state: AgentState) -> OSINTRiskGraph:
    payload = state.get("osint_graph")
    if isinstance(payload, dict) and payload.get("schema_version") is not None:
        try:
            return OSINTRiskGraph.from_state_dict(payload)
        except OSINTRiskGraphError as exc:
            print(
                f"[DEBUG] graph deserialization failed, using empty graph: {exc}",
                file=sys.stderr,
            )
    return OSINTRiskGraph()


def _resolve_target_person_node_id(state: AgentState) -> str:
    """Canonical PERSON node id.

    Prefer the user-supplied real name (slugified) so the graph anchors on a
    stable identity rather than one of the target's emails.  Falls back to the
    primary email when no name was provided.
    """
    name = (state.get("full_name") or "").strip()
    if name:
        slug = slugify(name)
        if slug:
            return f"person:{slug}"
    return f"person:{state['email'].strip().lower()}"


def _node_type_name(value: Any) -> str:
    if isinstance(value, NodeType):
        return value.value
    return str(value)


def _resolve_risk_scorer_config(state: AgentState) -> dict[str, Any]:
    cfg = dict(DEFAULT_RISK_SCORER_CONFIG)
    overrides = state.get("risk_assessment", {}).get("config_overrides", {})
    if isinstance(overrides, dict):
        cfg.update(overrides)

    cfg["decay_factor"] = float(cfg["decay_factor"])
    cfg["epsilon"] = float(cfg["epsilon"])
    cfg["max_iterations"] = int(cfg["max_iterations"])
    cfg["k_paths"] = int(cfg["k_paths"])
    cfg["seed_base_risk_threshold"] = float(cfg["seed_base_risk_threshold"])

    seed_types = cfg.get("seed_node_types", [])
    if not isinstance(seed_types, list):
        seed_types = [NodeType.PASSWORD.value, NodeType.BREACH.value, NodeType.FINDING.value]
    cfg["seed_node_types"] = [str(item) for item in seed_types]
    return cfg


def _select_compromised_seeds(
    graph: OSINTRiskGraph,
    *,
    threshold: float,
    seed_node_types: set[str],
    target_id: str | None,
) -> list[str]:
    seeds: list[str] = []
    for node_id, data in graph.graph.nodes(data=True):
        base_risk = float(data.get("base_risk", 0.0))
        node_type = _node_type_name(data.get("type"))
        if base_risk >= threshold or node_type in seed_node_types:
            if target_id is None or node_id != target_id:
                seeds.append(node_id)
    return seeds


def _find_unique_person_node(graph: OSINTRiskGraph) -> tuple[str | None, list[str]]:
    person_nodes = [
        node_id
        for node_id, data in graph.graph.nodes(data=True)
        if _node_type_name(data.get("type")) == NodeType.PERSON.value
    ]
    if len(person_nodes) == 1:
        return person_nodes[0], []
    if not person_nodes:
        return None, ["No PERSON node found; skipped critical attack path extraction."]
    return None, [
        "Multiple PERSON nodes found; skipped critical attack path extraction.",
        f"PERSON nodes: {person_nodes}",
    ]


# ---------------------------------------------------------------------------
# Secondary identity extraction helpers for pivot_researcher
# ---------------------------------------------------------------------------

def _looks_like_username(s: str) -> bool:
    """Return True if *s* could plausibly be a username handle.

    Accepts strings that are 3–30 characters long, start with an alphanumeric
    character, and contain only alphanumeric chars plus '.', '-', or '_'.
    Strings with spaces (display names) are rejected.
    """
    return bool(re.match(r'^[a-zA-Z0-9][a-zA-Z0-9._-]{2,29}$', s.strip()))


def _as_lower_set(value) -> set[str]:
    """Accept a string, list, set, or None and return a normalised lower-case set."""
    if value is None:
        return set()
    if isinstance(value, str):
        return {value.lower().strip()} if value.strip() else set()
    return {str(v).lower().strip() for v in value if str(v).strip()}


def _extract_username_candidates(
    tool_msgs: list,
    primary_usernames,
) -> dict[str, tuple[str, float]]:
    """Scan tool results for candidate secondary usernames.

    ``primary_usernames`` may be a single string (legacy) or a set/list of
    usernames the user already declared as theirs.  Returns
    ``{normalized_username: (source_description, confidence)}`` for usernames
    NOT in the primary set.

    Sources searched:
    - Maigret: ids.fullname on each account (display names parsed from pages)
    - Maigret: ids_usernames (alternate handles parsed from the same page)
    - GitHub:  profile.name, profile.twitter_username
    """
    primary = _as_lower_set(primary_usernames)
    candidates: dict[str, tuple[str, float]] = {}

    for msg in tool_msgs:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            data = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue

        if msg.name == "search_username_maigret":
            for account in data.get("accounts_found", []):
                if not isinstance(account, dict):
                    continue
                status = account.get("status", {})
                if not isinstance(status, dict):
                    continue
                site_name = str(status.get("site_name", "unknown")).strip()
                status_label = str(status.get("status", "")).strip()
                ids = status.get("ids", {}) if isinstance(status.get("ids"), dict) else {}

                fullname = str(ids.get("fullname", "")).strip()
                if fullname and _looks_like_username(fullname) and fullname.lower() not in primary:
                    conf = 0.85 if status_label == "Claimed" else 0.70
                    key = fullname.lower()
                    if key not in candidates:
                        candidates[key] = (f"Maigret→{site_name}→ids.fullname", conf)

                ids_usernames = account.get("ids_usernames", {})
                if isinstance(ids_usernames, dict):
                    for un in ids_usernames:
                        if un.lower() not in primary and _looks_like_username(un):
                            key = un.lower()
                            if key not in candidates:
                                candidates[key] = (f"Maigret→{site_name}→ids_usernames", 0.65)

        elif msg.name in ("check_github_account", "check_google_account_ghunt"):
            profile = data.get("profile", {})
            if not isinstance(profile, dict):
                continue

            name = str(profile.get("name", "") or "").strip()
            if name and _looks_like_username(name) and name.lower() not in primary:
                if name.lower() not in candidates:
                    candidates[name.lower()] = ("GitHub→profile.name", 0.85)

            twitter_un = str(profile.get("twitter_username", "") or "").strip()
            if twitter_un and _looks_like_username(twitter_un) and twitter_un.lower() not in primary:
                if twitter_un.lower() not in candidates:
                    candidates[twitter_un.lower()] = ("GitHub→profile.twitter_username", 0.90)

    return candidates


def _extract_email_candidates(
    tool_msgs: list,
    primary_emails,
) -> dict[str, tuple[str, float]]:
    """Scan tool results for candidate secondary email addresses.

    ``primary_emails`` may be a single string (legacy) or a set/list of
    addresses the user already declared as theirs.  Returns
    ``{normalized_email: (source_description, confidence)}`` for emails
    NOT in the primary set.

    Sources searched:
    - GitHub: discovered_emails (extracted from commit author metadata)
    """
    primary = _as_lower_set(primary_emails)
    candidates: dict[str, tuple[str, float]] = {}

    for msg in tool_msgs:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            data = json.loads(msg.content)
        except (json.JSONDecodeError, TypeError):
            continue

        if msg.name == "check_github_account":
            for entry in data.get("discovered_emails", []):
                if not isinstance(entry, dict):
                    continue
                em = str(entry.get("email", "")).strip().lower()
                conf = float(entry.get("confidence", 0.75))
                source_raw = str(entry.get("source", "commit"))
                if em and em not in primary and "@" in em and em not in candidates:
                    candidates[em] = (f"GitHub→{source_raw}", conf)

    return candidates


def _apply_confirmation_filter(
    tc_name: str,
    result_str: str,
    store: IdentityConfirmationStore,
    primary_emails,
    primary_usernames,
) -> str:
    """Prompt the user for any new emails/usernames in a pivot result and
    strip the denied ones from the returned JSON.

    No-op for tools that don't introduce fresh identifiers (Maigret/Holehe/
    HIBP pivots all operate on identifiers that were confirmed earlier).
    """
    if tc_name not in ("check_github_account", "check_google_account_ghunt"):
        return result_str

    try:
        data = json.loads(result_str)
    except (json.JSONDecodeError, TypeError):
        return result_str
    if not isinstance(data, dict):
        return result_str

    pivot_msg = ToolMessage(content=result_str, tool_call_id="", name=tc_name)
    new_usernames = _extract_username_candidates([pivot_msg], primary_usernames)
    new_emails = _extract_email_candidates([pivot_msg], primary_emails)

    # Prompt for every newly discovered identifier (cached, so it never
    # re-asks the same value).  The store also handles --auto-yes mode.
    for un, (src, _conf) in new_usernames.items():
        store.ask_username(un, src)
    for em, (src, _conf) in new_emails.items():
        store.ask_email(em, src)

    # Strip denied entries from the JSON so neither the adapter nor the
    # downstream finding_analyst ever sees them.
    if tc_name == "check_github_account":
        discovered = data.get("discovered_emails")
        if isinstance(discovered, list):
            filtered = [
                entry for entry in discovered
                if isinstance(entry, dict)
                and not store.is_denied_email(str(entry.get("email", "")))
            ]
            removed = len(discovered) - len(filtered)
            if removed:
                print(
                    f"[DEBUG] confirmation_filter: removed {removed} denied "
                    f"discovered_emails from GitHub pivot.",
                    file=sys.stderr,
                )
            data["discovered_emails"] = filtered
            summary = data.get("summary")
            if isinstance(summary, dict):
                summary["total_emails_discovered"] = len(filtered)

    profile = data.get("profile")
    if isinstance(profile, dict):
        for field in ("name", "twitter_username"):
            val = profile.get(field)
            if isinstance(val, str) and store.is_denied_username(val):
                print(
                    f"[DEBUG] confirmation_filter: cleared denied "
                    f"profile.{field}='{val}' from {tc_name} pivot.",
                    file=sys.stderr,
                )
                profile[field] = None

    return json.dumps(data)


def _build_candidates_section(
    username_cands: dict[str, tuple[str, float]],
    email_cands: dict[str, tuple[str, float]],
) -> str:
    """Format extracted candidates into a structured context section for the LLM."""
    if not username_cands and not email_cands:
        return "SECONDARY IDENTITY CANDIDATES: none detected in initial results."

    lines = [
        "SECONDARY IDENTITY CANDIDATES (extracted deterministically from tool results):"
    ]
    for un, (source, conf) in sorted(username_cands.items(), key=lambda x: -x[1][1]):
        lines.append(f'  - Username "{un}" (source: {source}, confidence: {conf:.2f})')
    for em, (source, conf) in sorted(email_cands.items(), key=lambda x: -x[1][1]):
        lines.append(f'  - Email "{em}" (source: {source}, confidence: {conf:.2f})')
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Node functions
# ---------------------------------------------------------------------------


def _email_slug(value: str) -> str:
    """File-system safe identifier slug derived from an email or username."""
    return slugify(value.replace("@", "_at_"))[:40] or "x"


def _build_tool_calls(
    emails: list[str], usernames: list[str], phones: list[str],
) -> list[tuple]:
    """Build (tool_fn, args, call_id, name, debug_file) tuples for every user identifier.

    Each email triggers HIBP, Holehe and GHunt; each username triggers Maigret;
    each phone triggers PhoneInfoga's ``lookup_phone``.  Per-identifier
    ``debug_file`` ensures multi-identifier runs don't overwrite each other's
    tool outputs.  The first identifier of each kind also writes the canonical
    (un-suffixed) filename so existing ``--only-graph`` cache loaders keep
    working.
    """
    plan: list[tuple] = []
    for idx, em in enumerate(emails):
        slug = _email_slug(em)
        for tool_fn, name in (
            (check_haveibeenpwned,       "check_haveibeenpwned"),
            (check_email_holehe,         "check_email_holehe"),
            (check_google_account_ghunt, "check_google_account_ghunt"),
        ):
            call_id = f"{name}_{slug}" if idx > 0 else f"{name}_primary"
            debug_file = f"tool_{name}_{slug}.json" if idx > 0 else f"tool_{name}.json"
            plan.append((tool_fn, {"email": em}, call_id, name, debug_file))

    for idx, un in enumerate(usernames):
        slug = slugify(un)[:40] or "user"
        call_id = f"search_username_maigret_{slug}" if idx > 0 else "search_username_maigret_primary"
        debug_file = f"tool_search_username_maigret_{slug}.json" if idx > 0 \
            else "tool_search_username_maigret.json"
        plan.append(
            (search_username_maigret, {"username": un}, call_id,
             "search_username_maigret", debug_file)
        )

    for idx, ph in enumerate(phones):
        slug = slugify(ph.replace("+", "p"))[:40] or "phone"
        call_id = f"lookup_phone_{slug}" if idx > 0 else "lookup_phone_primary"
        debug_file = f"tool_lookup_phone_{slug}.json" if idx > 0 else "tool_lookup_phone.json"
        plan.append((lookup_phone, {"number": ph}, call_id, "lookup_phone", debug_file))

    return plan


def tool_runner_node(state: AgentState) -> dict:
    """Call every OSINT tool directly, once per user-supplied identifier."""
    emails = state.get("emails") or [state.get("email", "")]
    usernames = state.get("usernames") or [state.get("username", "")]
    phones = state.get("phones") or []
    emails = [e for e in emails if e]
    usernames = [u for u in usernames if u]
    phones = [p for p in phones if p]

    plan = _build_tool_calls(emails, usernames, phones)
    results: list[ToolMessage] = []

    print(
        f"[DEBUG] tool_runner: planned {len(plan)} tool call(s) across "
        f"{len(emails)} email(s), {len(usernames)} username(s) and "
        f"{len(phones)} phone(s).",
        file=sys.stderr,
    )

    for tool_fn, args, call_id, name, debug_file in plan:
        print(f"[DEBUG] >>> tool_runner: calling {name}({args})...", file=sys.stderr)
        _vlog(f"TOOL RUNNER → CALLING {name}", f"Args: {args}")

        try:
            output = tool_fn.invoke(args)
        except Exception as exc:
            output = json.dumps({"error": str(exc)})
            print(f"[DEBUG] tool_runner: {name} raised: {exc}", file=sys.stderr)

        _dump_debug(debug_file, str(output))
        print(
            f"[DEBUG] <<< tool_runner: {name} done. "
            f"output_len={len(str(output))} -> {debug_file}",
            file=sys.stderr,
        )

        if _VERBOSE:
            preview = textwrap.shorten(
                str(output), width=_MAX_CONTENT_LEN, placeholder=" …[truncated]"
            )
            _vlog(f"TOOL RUNNER ← RESULT from {name}", preview)

        results.append(
            ToolMessage(
                content=str(output),
                tool_call_id=call_id,
                name=name,
            )
        )

    return {"messages": results}


def _identity_seed_mutations(state: AgentState, person_id: str) -> list[dict[str, Any]]:
    """Mutations that materialise user-supplied identity facts in the graph.

    Creates / merges:
      - PERSON node (so the ``full_name`` attribute lands even if no tool data does)
      - EMAIL nodes for every user-supplied email (idempotent with adapter output)
      - USERNAME nodes for every user-supplied username
      - PHONE nodes for every user-supplied phone, with LINKED_TO → PERSON edges
    """
    emails: list[str] = [e for e in (state.get("emails") or []) if e]
    usernames: list[str] = [u for u in (state.get("usernames") or []) if u]
    phones: list[str] = [p for p in (state.get("phones") or []) if p]
    full_name: str = (state.get("full_name") or "").strip()

    person_attrs: dict[str, Any] = {"source": "user_input"}
    if full_name:
        person_attrs["name"] = full_name
    if phones:
        person_attrs["phones"] = list(phones)

    mutations: list[dict[str, Any]] = [
        {
            "op": "add_entity",
            "node_id": person_id,
            "node_type": NodeType.PERSON.value,
            "base_risk": 0.0,
            "attrs": person_attrs,
        },
    ]

    institutions_seen: set[str] = set()
    for em in emails:
        em_norm = em.strip().lower()
        if not em_norm or "@" not in em_norm:
            continue
        em_id = f"email:{em_norm}"
        mutations.append({
            "op": "add_entity",
            "node_id": em_id,
            "node_type": NodeType.EMAIL.value,
            "base_risk": 0.05,
            "attrs": {"source": "user_input"},
        })
        mutations.append({
            "op": "add_finding",
            "source_id": em_id,
            "target_id": person_id,
            "edge_type": EdgeType.CONTROLS.value,
            "confidence": 1.0,
            "risk_weight": 0.55,
        })

        # Institutional affiliation derived from the email domain.  Public
        # mail providers (gmail/outlook/etc.) return None and are skipped.
        inst_domain = extract_institution_domain(em_norm)
        if inst_domain:
            inst_id = f"institution:{slugify(inst_domain)}"
            mutations.append({
                "op": "add_entity",
                "node_id": inst_id,
                "node_type": NodeType.INSTITUTION.value,
                "base_risk": 0.0,
                "attrs": {"source": "user_input", "domain": inst_domain},
            })
            # email → institution (the email is hosted by the institution)
            mutations.append({
                "op": "add_finding",
                "source_id": em_id,
                "target_id": inst_id,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": 1.0,
                "risk_weight": 0.05,
            })
            # institution → person (institution exposes the person — corroborates
            # via probabilistic OR if multiple emails point to the same one)
            if inst_id not in institutions_seen:
                institutions_seen.add(inst_id)
            mutations.append({
                "op": "add_finding",
                "source_id": inst_id,
                "target_id": person_id,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": 0.95,
                "risk_weight": 0.10,
            })

    for un in usernames:
        un_norm = un.strip().lower()
        if not un_norm:
            continue
        un_id = f"username:{un_norm}"
        mutations.append({
            "op": "add_entity",
            "node_id": un_id,
            "node_type": NodeType.USERNAME.value,
            "base_risk": 0.05,
            "attrs": {"source": "user_input"},
        })
        mutations.append({
            "op": "add_finding",
            "source_id": un_id,
            "target_id": person_id,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": 1.0,
            "risk_weight": 0.40,
        })

    for ph in phones:
        ph_norm = normalize_phone(ph)
        if not ph_norm:
            continue
        ph_id = phone_node_id(ph)
        mutations.append({
            "op": "add_entity",
            "node_id": ph_id,
            "node_type": NodeType.PHONE.value,
            "base_risk": 0.10,
            "attrs": {"source": "user_input", "raw": ph},
        })
        mutations.append({
            "op": "add_finding",
            "source_id": ph_id,
            "target_id": person_id,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": 1.0,
            "risk_weight": 0.45,
        })

    return mutations


def graph_updater_node(state: AgentState) -> dict:
    """Apply tool-specific graph mutations from raw ToolMessage payloads."""
    tool_msgs = _tail_tool_messages(state["messages"])
    if not tool_msgs:
        return {}

    graph = _load_osint_graph_from_state(state)
    audit_log = list(state.get("graph_mutations", []))
    person_id = _resolve_target_person_node_id(state)

    # Seed the graph with whatever the user told us directly — this guarantees
    # PHONE nodes and the PERSON.name attribute land even if no tool emits them.
    # Only seed once per run (when the audit log is still empty).
    if not audit_log:
        seed_mutations = _identity_seed_mutations(state, person_id)
        if seed_mutations:
            try:
                apply_mutations(graph, seed_mutations)
                audit_log.append({
                    "tool_name": "identity_seed",
                    "tool_call_id": "identity_seed",
                    "status": "applied",
                    "mutation_count": len(seed_mutations),
                    "mutations": seed_mutations,
                })
                print(
                    f"[DEBUG] graph_updater: seeded {len(seed_mutations)} identity "
                    f"mutations from user input.",
                    file=sys.stderr,
                )
            except Exception as exc:
                print(f"[DEBUG] graph_updater: identity seed failed: {exc}", file=sys.stderr)

    for tmsg in tool_msgs:
        entry: dict[str, Any] = {
            "tool_name": tmsg.name,
            "tool_call_id": tmsg.tool_call_id,
        }

        adapter = ADAPTER_REGISTRY.get(str(tmsg.name))
        if adapter is None:
            entry.update(
                {
                    "status": "skipped",
                    "reason": "no adapter registered",
                    "mutation_count": 0,
                    "mutations": [],
                }
            )
            audit_log.append(entry)
            continue

        try:
            if str(tmsg.name) == "web_search":
                mutations = adapter(
                    tmsg.content,
                    person_id=person_id,
                    confirmed_usernames=_as_lower_set(
                        state.get("usernames") or [state.get("username", "")]
                    ),
                    confirmed_name=state.get("full_name", "") or "",
                )
            else:
                mutations = adapter(tmsg.content, person_id=person_id)
            apply_mutations(graph, mutations)
            entry.update(
                {
                    "status": "applied",
                    "mutation_count": len(mutations),
                    "mutations": mutations,
                }
            )
        except Exception as exc:
            entry.update(
                {
                    "status": "error",
                    "error": str(exc),
                    "mutation_count": 0,
                    "mutations": [],
                }
            )
        audit_log.append(entry)

    return {
        "osint_graph": graph.to_state_dict(),
        "graph_mutations": audit_log,
    }


_NODE_INVENTORY_TYPES = {
    "BREACH", "PASSWORD", "EMAIL", "USERNAME", "PHONE",
    "SOCIAL_ACCOUNT", "GHUNT_FINDING", "INSTITUTION",
}


def _build_node_inventory(graph: OSINTRiskGraph) -> str:
    """Format a compact listing of the graph's existing nodes for the analyst.

    Only relevant node types are included.  Each line carries the canonical
    node id and its current base_risk so the LLM can cite IDs with confidence.
    """
    lines: list[str] = []
    for node_id, data in graph.graph.nodes(data=True):
        ntype = _node_type_name(data.get("type", ""))
        if ntype not in _NODE_INVENTORY_TYPES:
            continue
        base_risk = float(data.get("base_risk", 0.0) or 0.0)
        lines.append(f"[{ntype}] {node_id} (base_risk={base_risk:.2f})")
    lines.sort()
    if not lines:
        return "=== Available graph nodes ===\n(none)\n"
    return "=== Available graph nodes (cite these as evidence_node_ids) ===\n" + "\n".join(lines) + "\n"


def finding_analyst_node(state: AgentState) -> dict:
    """LLM node: classify OSINT data into typed findings and add them to the graph.

    Reads every ToolMessage from the state, builds a consolidated context block,
    calls the Gemini LLM with structured output (FindingsReport), converts the
    result into FINDING node mutations, and applies them to the knowledge graph.
    """
    tool_msgs = _tail_tool_messages(state["messages"])
    if not tool_msgs:
        print("[DEBUG] finding_analyst: no tool messages found, skipping.", file=sys.stderr)
        return {"findings": []}

    print(
        f"[DEBUG] >>> finding_analyst: classifying data from {len(tool_msgs)} tool(s)...",
        file=sys.stderr,
    )

    # Load graph early so the analyst sees what nodes already exist —
    # needed for the novelty-based redundancy scoring downstream.
    graph = _load_osint_graph_from_state(state)
    person_id = _resolve_target_person_node_id(state)
    node_inventory = _build_node_inventory(graph)

    # Build context block from all tool outputs
    context_parts: list[str] = []
    for tmsg in tool_msgs:
        context_parts.append(
            f"=== Tool: {tmsg.name} ===\n{tmsg.content}\n"
        )
    context = "\n".join(context_parts)

    prompt = (
        f"The following are the raw outputs from OSINT tools investigating the target.\n\n"
        f"{node_inventory}\n"
        f"{context}\n\n"
        f"Classify every piece of sensitive or privacy-relevant information you find "
        f"according to the taxonomy. For each finding, cite the canonical graph "
        f"node IDs from the inventory above in `evidence_node_ids`. Return ALL findings."
    )

    _vlog("FINDING ANALYST → PROMPT (context excerpt)", context[:_MAX_CONTENT_LEN])
    _dump_debug("last_finding_analyst_prompt.txt", prompt)

    try:
        report: FindingsReport = _get_analyst_llm().invoke(
            [
                HumanMessage(content=FINDING_ANALYST_SYSTEM),
                HumanMessage(content=prompt),
            ]
        )
        findings_dicts = [f.model_dump() for f in report.findings]
    except Exception as exc:
        print(f"[DEBUG] finding_analyst: LLM call failed: {exc}", file=sys.stderr)
        findings_dicts = []

    print(
        f"[DEBUG] <<< finding_analyst: {len(findings_dicts)} findings classified.",
        file=sys.stderr,
    )
    _dump_debug("last_findings_raw.json", json.dumps(findings_dicts, indent=2, default=str))

    if _VERBOSE:
        for f in findings_dicts:
            _vlog(
                f"FINDING: {f.get('finding_type')} [{f.get('source_tool')}]",
                f"{f.get('description')}\n  evidence: {f.get('evidence', '')[:200]}",
            )

    mutations: list[dict[str, Any]] = []
    if findings_dicts:
        try:
            mutations = findings_result_to_mutations(
                findings_dicts, person_id=person_id, graph=graph,
            )
            apply_mutations(graph, mutations)
        except Exception as exc:
            print(f"[DEBUG] finding_analyst: applying mutations failed: {exc}", file=sys.stderr)

    print(
        f"[DEBUG] finding_analyst: {len(mutations)} mutations applied to graph.",
        file=sys.stderr,
    )

    return {
        "osint_graph": graph.to_state_dict(),
        "findings": findings_dicts,
    }


def pivot_researcher_node(state: AgentState) -> dict:
    """LLM-driven pivot node: decides which additional tools to call based on
    initial OSINT findings and executes them in a multi-turn loop.

    The LLM receives all initial tool outputs as context, plus a deterministically
    extracted list of secondary identity candidates, and may call:
      - check_github_account / check_haveibeenpwned (as before)
      - search_username_maigret on discovered aliases (depth ≤ 1)
      - check_email_holehe on discovered secondary emails (depth ≤ 1)

    Maigret/Holehe pivots are gated by a whitelist built from initial results and
    first-level pivots (GitHub/GHunt only).  Usernames found within a Maigret pivot
    cannot themselves trigger further Maigret pivots (depth limit enforced in code).

    The loop runs for at most MAX_PIVOT_ITERATIONS rounds; also stops early if the
    LLM returns no tool calls or only duplicates/blocked calls.
    """
    MAX_PIVOT_ITERATIONS = 10

    initial_tool_msgs = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    if not initial_tool_msgs:
        print("[DEBUG] pivot_researcher: no tool messages in state, skipping.", file=sys.stderr)
        return {}

    graph = _load_osint_graph_from_state(state)
    audit_log = list(state.get("graph_mutations", []))
    person_id = _resolve_target_person_node_id(state)

    # User-supplied identifiers — treated as primary (never proposed as new
    # candidates, never re-investigated, never prompted for confirmation).
    primary_emails: set[str] = _as_lower_set(
        state.get("emails") or [state.get("email", "")]
    )
    primary_usernames: set[str] = _as_lower_set(
        state.get("usernames") or [state.get("username", "")]
    )
    confirmation_store = _get_confirmation_store()

    # Seed already_called with every initial-scan call across all primary
    # identifiers so the pivot LLM can't propose a re-run on them.
    already_called: set[str] = set()
    for em in primary_emails:
        already_called.add(f"check_haveibeenpwned:{em}")
        already_called.add(f"check_email_holehe:{em}")
        already_called.add(f"check_google_account_ghunt:{em}")
    for un in primary_usernames:
        already_called.add(f"search_username_maigret:{un}")

    for m in initial_tool_msgs:
        if m.name == "check_github_account":
            try:
                un = json.loads(m.content).get("username", "")
                if un:
                    already_called.add(f"check_github_account:{str(un).lower()}")
            except Exception:
                pass
        elif m.name == "check_haveibeenpwned":
            try:
                em = json.loads(m.content).get("email", "")
                if em:
                    already_called.add(f"check_haveibeenpwned:{str(em).lower()}")
            except Exception:
                pass

    # Build secondary identity whitelists from initial results (depth-0 sources only).
    # Whitelists are updated after GitHub/GHunt pivots (depth-1) but NOT after
    # Maigret/Holehe pivots, which enforces the 1-level depth limit.
    username_cands = _extract_username_candidates(initial_tool_msgs, primary_usernames)
    email_cands = _extract_email_candidates(initial_tool_msgs, primary_emails)
    allowed_maigret_pivots: set[str] = set(username_cands.keys())
    allowed_holehe_pivots: set[str] = set(email_cands.keys())

    print(
        f"[DEBUG] pivot_researcher: initial Maigret whitelist={allowed_maigret_pivots}, "
        f"Holehe whitelist={allowed_holehe_pivots}",
        file=sys.stderr,
    )

    pivot_tool_msgs: list[ToolMessage] = []

    initial_context = "\n\n".join(
        f"=== Tool: {m.name} ===\n{m.content}" for m in initial_tool_msgs
    )
    candidates_section = _build_candidates_section(username_cands, email_cands)

    primary_phones = [p for p in (state.get("phones") or []) if p]
    full_name = (state.get("full_name") or "").strip()

    identity_block_parts = [
        f"Target emails (all confirmed by user): {sorted(primary_emails)}",
        f"Target usernames (all confirmed by user): {sorted(primary_usernames)}",
    ]
    if full_name:
        identity_block_parts.append(f"Target real name: \"{full_name}\"")
    if primary_phones:
        identity_block_parts.append(f"Target phones: {primary_phones}")
    identity_block = "\n".join(identity_block_parts)

    conversation: list = [
        HumanMessage(content=PIVOT_RESEARCHER_SYSTEM),
        HumanMessage(content=(
            f"{identity_block}\n\n"
            f"{candidates_section}\n\n"
            f"Initial OSINT results:\n\n{initial_context}"
        )),
    ]

    llm = _get_pivot_llm()

    for iteration in range(MAX_PIVOT_ITERATIONS):
        print(
            f"[DEBUG] >>> pivot_researcher: iteration {iteration + 1}/{MAX_PIVOT_ITERATIONS}...",
            file=sys.stderr,
        )

        try:
            ai_msg = llm.invoke(conversation)
        except Exception as exc:
            print(f"[DEBUG] pivot_researcher: LLM call failed: {exc}", file=sys.stderr)
            break

        tool_calls = getattr(ai_msg, "tool_calls", None) or []
        if not tool_calls:
            print(
                f"[DEBUG] <<< pivot_researcher: LLM returned no tool calls at "
                f"iteration {iteration + 1} — stopping.",
                file=sys.stderr,
            )
            break

        # AIMessage with tool_calls MUST precede ToolMessages in the history
        conversation.append(ai_msg)

        tool_response_msgs: list[ToolMessage] = []
        any_new_call = False
        web_searches_this_iter = 0

        for tc in tool_calls:
            tc_name = str(tc.get("name", ""))
            tc_args: dict[str, Any] = tc.get("args", {}) or {}
            tc_id = str(tc.get("id", ""))

            # Dedup key: tool_name + primary argument value
            primary_val = str(next(iter(tc_args.values()), "")).lower().strip()
            call_key = f"{tc_name}:{primary_val}"

            # ------------------------------------------------------------------
            # Per-iteration cap on web_search.  Excess calls receive a stub
            # ToolMessage so Gemini's strict turn protocol stays satisfied.
            # ------------------------------------------------------------------
            if tc_name == "web_search":
                if web_searches_this_iter >= _MAX_WEB_SEARCHES_PER_ITERATION:
                    result_str = json.dumps({
                        "info": (
                            f"web_search cap reached for this iteration "
                            f"({_MAX_WEB_SEARCHES_PER_ITERATION}). Wait for "
                            f"the next iteration or use a different tool."
                        )
                    })
                    print(
                        f"[DEBUG] pivot_researcher: web_search BLOCKED (cap) "
                        f"for query '{primary_val[:80]}'",
                        file=sys.stderr,
                    )
                    tool_response_msgs.append(
                        ToolMessage(content=result_str, tool_call_id=tc_id, name=tc_name)
                    )
                    continue
                web_searches_this_iter += 1

            # ------------------------------------------------------------------
            # Whitelist enforcement: Maigret/Holehe pivots must use confirmed
            # secondary identity candidates.  Blocked calls still get a
            # ToolMessage response so Gemini's turn protocol is satisfied.
            # ------------------------------------------------------------------
            if tc_name == "search_username_maigret" and primary_val not in allowed_maigret_pivots:
                result_str = json.dumps({
                    "info": (
                        f"Pivot blocked: '{primary_val}' is not a confirmed secondary "
                        f"identity candidate. Only call search_username_maigret on "
                        f"usernames explicitly found in tool outputs."
                    )
                })
                print(
                    f"[DEBUG] pivot_researcher: Maigret pivot BLOCKED for '{primary_val}' "
                    f"(whitelist: {allowed_maigret_pivots})",
                    file=sys.stderr,
                )
                tool_response_msgs.append(
                    ToolMessage(content=result_str, tool_call_id=tc_id, name=tc_name)
                )
                continue

            if tc_name == "check_email_holehe" and primary_val not in allowed_holehe_pivots:
                result_str = json.dumps({
                    "info": (
                        f"Pivot blocked: '{primary_val}' is not a confirmed secondary "
                        f"email candidate. Only call check_email_holehe on emails "
                        f"explicitly found in tool outputs."
                    )
                })
                print(
                    f"[DEBUG] pivot_researcher: Holehe pivot BLOCKED for '{primary_val}' "
                    f"(whitelist: {allowed_holehe_pivots})",
                    file=sys.stderr,
                )
                tool_response_msgs.append(
                    ToolMessage(content=result_str, tool_call_id=tc_id, name=tc_name)
                )
                continue

            if call_key in already_called:
                result_str = json.dumps(
                    {"info": f"Skipped duplicate call to {tc_name}({primary_val})"}
                )
                print(
                    f"[DEBUG] pivot_researcher: duplicate call skipped: {call_key}",
                    file=sys.stderr,
                )
            else:
                already_called.add(call_key)
                tool_fn = _PIVOT_TOOL_MAP.get(tc_name)

                if tool_fn is None:
                    result_str = json.dumps({"error": f"Unknown pivot tool: {tc_name}"})
                else:
                    try:
                        print(
                            f"[DEBUG] pivot_researcher: calling {tc_name}({tc_args})",
                            file=sys.stderr,
                        )
                        result_str = str(tool_fn.invoke(tc_args))
                        any_new_call = True

                        # Ask the user about any new emails/usernames the pivot
                        # surfaced; strip the denied ones from the JSON so they
                        # never enter the graph or the LLM context.
                        result_str = _apply_confirmation_filter(
                            tc_name,
                            result_str,
                            confirmation_store,
                            primary_emails,
                            primary_usernames,
                        )

                        safe_arg = slugify(primary_val.replace("@", "_at_"))[:60] or "x"
                        _dump_debug(f"tool_pivot_{tc_name}_{safe_arg}.json", result_str)
                        if tc_name not in {
                            "check_haveibeenpwned", "search_username_maigret",
                            "check_email_holehe", "check_google_account_ghunt",
                        }:
                            _dump_debug(f"tool_{tc_name}.json", result_str)

                        # State message: seen by finding_analyst
                        pivot_tool_msgs.append(
                            ToolMessage(
                                content=result_str,
                                tool_call_id=tc_id,
                                name=tc_name,
                            )
                        )

                        # Apply adapter mutations immediately.  web_search
                        # needs the user's confirmed identifiers so it can
                        # reject namesake hits from name-based dorks.
                        adapter = ADAPTER_REGISTRY.get(tc_name)
                        if adapter:
                            try:
                                if tc_name == "web_search":
                                    muts = adapter(
                                        result_str,
                                        person_id=person_id,
                                        confirmed_usernames=primary_usernames,
                                        confirmed_name=state.get("full_name", "") or "",
                                    )
                                else:
                                    muts = adapter(result_str, person_id=person_id)
                                apply_mutations(graph, muts)
                                audit_log.append({
                                    "tool_name": tc_name,
                                    "tool_call_id": tc_id,
                                    "status": "applied",
                                    "mutation_count": len(muts),
                                    "mutations": muts,
                                    "pivot_iteration": iteration + 1,
                                })
                                print(
                                    f"[DEBUG] pivot_researcher: {len(muts)} mutations "
                                    f"applied from {tc_name}.",
                                    file=sys.stderr,
                                )
                            except Exception as exc:
                                print(
                                    f"[DEBUG] pivot_researcher: adapter {tc_name} "
                                    f"failed: {exc}",
                                    file=sys.stderr,
                                )
                                audit_log.append({
                                    "tool_name": tc_name,
                                    "tool_call_id": tc_id,
                                    "status": "error",
                                    "error": str(exc),
                                    "mutation_count": 0,
                                    "mutations": [],
                                    "pivot_iteration": iteration + 1,
                                })

                        # Update whitelists only after first-level identity-confirming
                        # pivots (GitHub / GHunt).  Intentionally NOT updated after
                        # Maigret/Holehe pivots to enforce the 1-level depth limit.
                        if tc_name in ("check_github_account", "check_google_account_ghunt"):
                            pivot_msg = ToolMessage(
                                content=result_str, tool_call_id=tc_id, name=tc_name
                            )
                            new_un = _extract_username_candidates([pivot_msg], primary_usernames)
                            new_em = _extract_email_candidates([pivot_msg], primary_emails)
                            for un, (src, conf) in new_un.items():
                                if un not in allowed_maigret_pivots:
                                    allowed_maigret_pivots.add(un)
                                    print(
                                        f"[DEBUG] pivot_researcher: Maigret whitelist += "
                                        f"'{un}' (from {tc_name}, src={src}, conf={conf:.2f})",
                                        file=sys.stderr,
                                    )
                            for em, (src, conf) in new_em.items():
                                if em not in allowed_holehe_pivots:
                                    allowed_holehe_pivots.add(em)
                                    print(
                                        f"[DEBUG] pivot_researcher: Holehe whitelist += "
                                        f"'{em}' (from {tc_name}, src={src}, conf={conf:.2f})",
                                        file=sys.stderr,
                                    )

                    except Exception as exc:
                        result_str = json.dumps({"error": str(exc)})
                        print(
                            f"[DEBUG] pivot_researcher: {tc_name} raised: {exc}",
                            file=sys.stderr,
                        )

            # Every tool_call_id MUST get a ToolMessage response (Gemini requirement)
            tool_response_msgs.append(
                ToolMessage(content=result_str, tool_call_id=tc_id, name=tc_name)
            )

        conversation.extend(tool_response_msgs)

        if not any_new_call:
            print(
                "[DEBUG] pivot_researcher: only duplicates/errors this round, stopping.",
                file=sys.stderr,
            )
            break

    print(
        f"[DEBUG] <<< pivot_researcher: {len(pivot_tool_msgs)} pivot tool(s) executed.",
        file=sys.stderr,
    )

    if pivot_tool_msgs:
        _dump_debug(
            "last_pivot_calls.json",
            json.dumps(
                [{"name": m.name, "content_len": len(m.content)} for m in pivot_tool_msgs],
                indent=2,
            ),
        )
        _vlog(
            "PIVOT RESEARCHER — DONE",
            f"Pivot tools called: {[m.name for m in pivot_tool_msgs]}",
        )

    result: dict[str, Any] = {}
    if pivot_tool_msgs:
        result["messages"] = pivot_tool_msgs
    result["osint_graph"] = graph.to_state_dict()
    result["graph_mutations"] = audit_log
    return result


def risk_scorer_node(state: AgentState) -> dict:
    """Score the accumulated OSINT graph and extract critical attack paths."""
    graph = _load_osint_graph_from_state(state)
    cfg = _resolve_risk_scorer_config(state)

    assessment: dict[str, Any] = {
        "propagated_risks": {},
        "attack_paths": [],
        "config_used": cfg,
        "warnings": [],
        "target_person_node": None,
        "compromised_seeds": [],
    }

    if graph.graph.number_of_nodes() == 0:
        assessment["warnings"].append("OSINT graph is empty; skipping scoring.")
        return {"risk_assessment": assessment}

    propagated = graph.calculate_propagated_risk(
        decay_factor=cfg["decay_factor"],
        epsilon=cfg["epsilon"],
        max_iterations=cfg["max_iterations"],
    )
    assessment["propagated_risks"] = propagated

    target_id, target_warnings = _find_unique_person_node(graph)
    assessment["warnings"].extend(target_warnings)
    assessment["target_person_node"] = target_id

    seed_node_types = set(cfg["seed_node_types"])
    seeds = _select_compromised_seeds(
        graph,
        threshold=cfg["seed_base_risk_threshold"],
        seed_node_types=seed_node_types,
        target_id=target_id,
    )
    assessment["compromised_seeds"] = seeds

    if target_id and seeds:
        assessment["attack_paths"] = graph.get_critical_attack_paths(
            compromised_seeds=seeds,
            target_id=target_id,
            k=cfg["k_paths"],
        )
    elif target_id and not seeds:
        assessment["warnings"].append(
            "No compromised seeds matched the configured heuristic; "
            "skipped critical attack path extraction."
        )

    return {"risk_assessment": assessment}
