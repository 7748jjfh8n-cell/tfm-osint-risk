"""GitHub API to graph-mutation adapter.

Converts the output of the check_github_account pivot tool into graph mutations.
Unlike Maigret (which searches by username across hundreds of sites), this adapter
processes data returned directly from the GitHub REST API, so identities are
API-verified rather than just "claimed".

Key OSINT pivot value
---------------------
The most important output is ``discovered_emails``: commit author emails that can
reveal real names and institutional addresses (university, employer) not visible on
the profile page.  Each discovered email becomes an EMAIL node that subsequent
HIBP checks can target.

Risk calibration notes
----------------------
- ``social:github`` carries base_risk=0.0 (consistent with other SOCIAL_ACCOUNT nodes).
  All risk propagates via edges, not via node priors.
- Discovered commit emails start at base_risk=0.05 because their breach status is
  initially unknown; if HIBP is called on them, breach edges will raise that path's
  propagated risk significantly.
- Edge confidences are higher than Maigret's "Claimed" status because the data
  comes directly from the GitHub REST API (identity-verified, not just existence-
  verified).
"""

from __future__ import annotations

import json
from typing import Any

from adapters.common import extract_institution_domain, slugify, social_node_id
from osint_risk_graph import EdgeType, NodeType

# ── Risk calibration ──────────────────────────────────────────────────────────
GITHUB_SOCIAL_BASE_RISK = 0.0        # risk flows in via edges, not node priors
COMMIT_EMAIL_BASE_RISK = 0.05        # unknown breach status; HIBP raises it later

USERNAME_TO_GITHUB_CONFIDENCE = 0.95  # API-confirmed, not just "claimed"
USERNAME_TO_GITHUB_RISK_WEIGHT = 0.30

GITHUB_TO_PERSON_CONFIDENCE = 0.90
GITHUB_TO_PERSON_RISK_WEIGHT = 0.40

COMMIT_EMAIL_TO_GITHUB_CONFIDENCE = 0.85  # appeared in commits → strong association
COMMIT_EMAIL_TO_GITHUB_RISK_WEIGHT = 0.30

COMMIT_EMAIL_TO_PERSON_CONFIDENCE = 0.75  # could recover accounts via password reset
COMMIT_EMAIL_TO_PERSON_RISK_WEIGHT = 0.55
# ─────────────────────────────────────────────────────────────────────────────


def github_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
) -> list[dict[str, Any]]:
    """Convert check_github_account output into graph mutation descriptors.

    Parameters
    ----------
    result:
        Raw JSON string or parsed dict from check_github_account.
    person_id:
        Canonical PERSON node id for the current assessment target.
    """
    payload = _coerce_result_payload(result)

    if person_id is None or not str(person_id).strip():
        raise ValueError("person_id is required and cannot be empty")
    person_node = str(person_id).strip()

    profile = payload.get("profile", {})
    username = str(
        profile.get("login") or payload.get("username", "")
    ).strip().lower()
    if not username:
        raise ValueError("GitHub result must include a non-empty login/username")

    username_node = f"username:{username}"
    github_node = social_node_id("github")

    # Build enriched attributes for the github social node
    profile_attrs: dict[str, Any] = {
        "source": "github_api",
        "platform": "github",
        "source_confidence": USERNAME_TO_GITHUB_CONFIDENCE,
        "api_verified": True,
    }
    for field in ("name", "company", "blog", "location", "bio", "twitter_username"):
        value = profile.get(field)
        if value:
            profile_attrs[field] = str(value).strip()
    for field in ("public_repos", "followers", "following", "created_at"):
        value = profile.get(field)
        if value is not None:
            profile_attrs[field] = value
    tech_stack = payload.get("tech_stack", {})
    if tech_stack:
        profile_attrs["tech_stack"] = tech_stack

    mutations: list[dict[str, Any]] = [
        # USERNAME node — may already exist from Maigret; attrs will be merged
        {
            "op": "add_entity",
            "node_id": username_node,
            "node_type": NodeType.USERNAME.value,
            "base_risk": 0.05,
            "attrs": {"source": "github_api"},
        },
        # PERSON node — may already exist from earlier adapters
        {
            "op": "add_entity",
            "node_id": person_node,
            "node_type": NodeType.PERSON.value,
            "base_risk": 0.00,
            "attrs": {"source": "github_api"},
        },
        # SOCIAL_ACCOUNT node for GitHub (API-verified, richer attrs than Maigret)
        {
            "op": "add_entity",
            "node_id": github_node,
            "node_type": NodeType.SOCIAL_ACCOUNT.value,
            "base_risk": GITHUB_SOCIAL_BASE_RISK,
            "attrs": profile_attrs,
        },
        # username → social:github  (SAME_AS, very high confidence — API confirmed)
        {
            "op": "add_finding",
            "source_id": username_node,
            "target_id": github_node,
            "edge_type": EdgeType.SAME_AS.value,
            "confidence": USERNAME_TO_GITHUB_CONFIDENCE,
            "risk_weight": USERNAME_TO_GITHUB_RISK_WEIGHT,
        },
        # social:github → person  (LINKED_TO)
        {
            "op": "add_finding",
            "source_id": github_node,
            "target_id": person_node,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": GITHUB_TO_PERSON_CONFIDENCE,
            "risk_weight": GITHUB_TO_PERSON_RISK_WEIGHT,
        },
    ]

    # ── Location attached to person (if profile.location is set) ───────────
    profile_location = str(profile.get("location") or "").strip()
    if profile_location:
        loc_id = f"location:{slugify(profile_location)}"
        mutations.append({
            "op": "add_entity",
            "node_id": loc_id,
            "node_type": NodeType.LOCATION.value,
            "base_risk": 0.0,
            "attrs": {"source": "github_api", "name": profile_location},
        })
        mutations.append({
            "op": "add_finding",
            "source_id": person_node,
            "target_id": loc_id,
            "edge_type": EdgeType.LOCATED_IN.value,
            "confidence": 0.85,
            "risk_weight": 0.05,
        })

    # ── Discovered email addresses ─────────────────────────────────────────
    seen: set[str] = set()
    for entry in payload.get("discovered_emails", []):
        if not isinstance(entry, dict):
            continue
        email = str(entry.get("email", "")).strip().lower()
        if not email or "@" not in email or email in seen:
            continue
        seen.add(email)

        commit_name = str(entry.get("name", "")).strip()
        source = str(entry.get("source", "github_commit"))
        # Profile-listed emails have higher confidence than commit-inferred ones
        confidence = (
            COMMIT_EMAIL_TO_GITHUB_CONFIDENCE
            if "profile" not in source
            else 0.95
        )

        mutations.extend(
            _email_mutations(
                email, github_node, person_node,
                source=source,
                link_confidence=confidence,
                commit_name=commit_name,
            )
        )

    return mutations


def _email_mutations(
    email: str,
    github_node: str,
    person_node: str,
    *,
    source: str,
    link_confidence: float,
    commit_name: str,
) -> list[dict[str, Any]]:
    """Return mutations for a single discovered email address."""
    email_node = f"email:{email}"
    attrs: dict[str, Any] = {"source": source}
    if commit_name:
        attrs["commit_author_name"] = commit_name

    mutations: list[dict[str, Any]] = [
        {
            "op": "add_entity",
            "node_id": email_node,
            "node_type": NodeType.EMAIL.value,
            "base_risk": COMMIT_EMAIL_BASE_RISK,
            "attrs": attrs,
        },
        # email → social:github  (LINKED_TO — appeared together in commits)
        {
            "op": "add_finding",
            "source_id": email_node,
            "target_id": github_node,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": link_confidence,
            "risk_weight": COMMIT_EMAIL_TO_GITHUB_RISK_WEIGHT,
        },
        # email → person  (CONTROLS — could be used for password-reset account takeover)
        {
            "op": "add_finding",
            "source_id": email_node,
            "target_id": person_node,
            "edge_type": EdgeType.CONTROLS.value,
            "confidence": COMMIT_EMAIL_TO_PERSON_CONFIDENCE,
            "risk_weight": COMMIT_EMAIL_TO_PERSON_RISK_WEIGHT,
        },
    ]

    inst_domain = extract_institution_domain(email)
    if inst_domain:
        inst_id = f"institution:{slugify(inst_domain)}"
        mutations += [
            {
                "op": "add_entity",
                "node_id": inst_id,
                "node_type": NodeType.INSTITUTION.value,
                "base_risk": 0.0,
                "attrs": {"source": source, "domain": inst_domain},
            },
            # email → institution
            {
                "op": "add_finding",
                "source_id": email_node,
                "target_id": inst_id,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": 1.0,
                "risk_weight": 0.05,
            },
            # institution → person
            {
                "op": "add_finding",
                "source_id": inst_id,
                "target_id": person_node,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": 0.95,
                "risk_weight": 0.10,
            },
        ]

    return mutations


def _coerce_result_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        payload = json.loads(result)
        if not isinstance(payload, dict):
            raise ValueError("GitHub result JSON must decode to an object")
        return payload
    if isinstance(result, dict):
        return result
    raise ValueError("GitHub result must be a JSON string or dict")
