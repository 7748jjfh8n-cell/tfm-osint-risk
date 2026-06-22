"""Brave web_search results to graph-mutation adapter.

The pivot researcher's ``web_search`` tool returns search results.  The bulk
of each result is a free-text snippet/title that is best consumed by the
finding_analyst as context — but the URLs themselves often pin down concrete
entities (a real LinkedIn profile, a ResearchGate page, a Substack site) that
deserve to live in the graph alongside what Maigret/Holehe found.

Design
------
* Whitelist of well-known platforms keyed by their root domain.  Only hits
  on those platforms become :class:`NodeType.SOCIAL_ACCOUNT` nodes.
* The platform slug is shared with the rest of the codebase via
  :func:`adapters.common.social_node_id`, so a Brave hit on
  ``linkedin.com/in/...`` collapses onto the same node Maigret would create.
* When Maigret already created the same edge ``social:<platform> → person``,
  :meth:`OSINTRiskGraph.add_finding` corroborates the confidence via
  probabilistic OR.  No new edge is duplicated.
* Discovered URLs are stored as a ``discovered_urls`` attribute (deduped list)
  on the platform node so visualisation can show the actual page found.
* Non-whitelisted hits (random news articles, blog posts, university pages,
  PDFs, …) are intentionally **not** turned into nodes — the LLM finding
  analyst already consumes the full ``web_search`` ToolMessage and turns
  the relevant ones into :class:`NodeType.FINDING` nodes.
"""

from __future__ import annotations

import json
import re
from typing import Any
from urllib.parse import urlparse

from adapters.common import slugify, social_node_id
from osint_risk_graph import EdgeType, NodeType


# domain → (platform_slug_used_by_existing_adapters, human_label, profile_path_regex)
# The profile_path_regex is optional; when it matches, the captured group is
# stored as ``discovered_username`` on the SOCIAL_ACCOUNT node for context.
_PLATFORM_RULES: dict[str, tuple[str, str, re.Pattern[str] | None]] = {
    "linkedin.com":      ("linkedin",     "LinkedIn",     re.compile(r"^/in/([^/?#]+)/?")),
    "medium.com":        ("medium",       "Medium",       re.compile(r"^/@?([^/?#]+)/?")),
    "researchgate.net":  ("researchgate", "ResearchGate", re.compile(r"^/profile/([^/?#]+)/?")),
    "academia.edu":      ("academia",     "Academia.edu", None),
    "huggingface.co":    ("huggingface",  "HuggingFace",  re.compile(r"^/([^/?#]+)/?$")),
    "gitlab.com":        ("gitlab",       "GitLab",       re.compile(r"^/([^/?#]+)/?$")),
    "substack.com":      ("substack",     "Substack",     None),
    "dev.to":            ("dev-to",       "Dev.to",       re.compile(r"^/([^/?#]+)/?$")),
    "stackoverflow.com": ("stackoverflow","Stack Overflow", re.compile(r"^/users/(\d+)/?")),
    "kaggle.com":        ("kaggle",       "Kaggle",       re.compile(r"^/([^/?#]+)/?$")),
    "behance.net":       ("behance",      "Behance",      re.compile(r"^/([^/?#]+)/?$")),
    "dribbble.com":      ("dribbble",     "Dribbble",     re.compile(r"^/([^/?#]+)/?$")),
    "soundcloud.com":    ("soundcloud",   "SoundCloud",   re.compile(r"^/([^/?#]+)/?$")),
    "bandcamp.com":      ("bandcamp",     "Bandcamp",     None),
    "vimeo.com":         ("vimeo",        "Vimeo",        re.compile(r"^/([^/?#]+)/?$")),
    "patreon.com":       ("patreon",      "Patreon",      re.compile(r"^/([^/?#]+)/?$")),
    "keybase.io":        ("keybase",      "Keybase",      re.compile(r"^/([^/?#]+)/?$")),
}


# Confidence calibration — Brave finding a profile URL is stronger evidence
# than Maigret's default "Claimed" (existence vs identity), but weaker than
# GitHub's API confirmation.
WEB_SEARCH_TO_PERSON_CONFIDENCE = 0.70
WEB_SEARCH_TO_PERSON_RISK_WEIGHT = 0.40


def _normalize_host(host: str) -> str | None:
    """Strip ``www.`` and any subdomain not part of the registrable domain.

    Examples
    --------
    >>> _normalize_host("www.linkedin.com")
    'linkedin.com'
    >>> _normalize_host("subdomain.medium.com")
    'medium.com'
    >>> _normalize_host("unknown.example.org")
    'example.org'
    """
    if not host:
        return None
    host = host.lower().strip().lstrip(".")
    if host.startswith("www."):
        host = host[4:]
    # Try the longest suffix match against our rules.
    for root in _PLATFORM_RULES:
        if host == root or host.endswith("." + root):
            return root
    return None


def _looks_like_target(
    discovered_handle: str,
    confirmed_usernames: set[str],
    confirmed_name_slug: str,
) -> bool:
    """Heuristic: does this URL slug plausibly belong to the target?

    Name-based dorks return many false positives (other people with the same
    first/last name).  We only promote a hit to a SOCIAL_ACCOUNT node when the
    URL's path slug clearly maps to one of the target's confirmed identifiers:

      * matches one of their known usernames (exact, slug-normalised); or
      * fully contains the slug of their real name (e.g. ``jane-doe``).

    Slugs like ``janedoenovak`` containing a *substring* of the name
    fail this test, which is what we want.
    """
    if not discovered_handle:
        return False
    d_slug = slugify(discovered_handle)
    if not d_slug:
        return False
    if d_slug in confirmed_usernames:
        return True
    if confirmed_name_slug and confirmed_name_slug in d_slug:
        return True
    return False


def web_search_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
    confirmed_usernames: set[str] | None = None,
    confirmed_name: str = "",
) -> list[dict[str, Any]]:
    """Convert a ``web_search`` JSON payload into SOCIAL_ACCOUNT mutations.

    A web_search hit is promoted to a graph node ONLY when:

    1. Its hostname matches the platform whitelist (LinkedIn, Medium, …).
    2. At least one URL path slug looks like a known identifier of the target
       — either an exact match to a confirmed username, or it contains the
       full slug of the confirmed real name.

    Without this match, name-based dorks would create nodes for namesakes
    (e.g. five different ``Jane Doe`` LinkedIn profiles).  Non-matching
    hits are still in the ToolMessage that the finding_analyst reads, so the
    LLM can still mention them as context — they just don't enter the graph.

    Parameters
    ----------
    result:
        Raw JSON string or parsed dict from the ``web_search`` tool.
    person_id:
        Canonical PERSON node id for the target.  Required.
    confirmed_usernames:
        Set of identifiers the user has confirmed as theirs (slug-normalised).
    confirmed_name:
        Target's real name (free-form); will be slugified for matching.
    """
    if person_id is None or not str(person_id).strip():
        raise ValueError("person_id is required and cannot be empty")
    person_id = str(person_id).strip()

    if isinstance(result, str):
        try:
            payload = json.loads(result) if result.strip() else {}
        except json.JSONDecodeError:
            return []
    else:
        payload = result or {}
    if not isinstance(payload, dict):
        return []

    results = payload.get("results") or []
    if not isinstance(results, list):
        return []

    # Normalise the matching set up-front.
    confirmed_set = {slugify(u) for u in (confirmed_usernames or set()) if u}
    confirmed_name_slug = slugify(confirmed_name) if confirmed_name else ""

    # Aggregate hits per platform so the resulting mutation set has at most
    # one entity update per platform (URL list grows instead of being clobbered).
    per_platform: dict[str, dict[str, Any]] = {}

    for r in results:
        if not isinstance(r, dict):
            continue
        url = str(r.get("url") or "").strip()
        if not url:
            continue

        try:
            parsed = urlparse(url)
        except ValueError:
            continue
        host = _normalize_host(parsed.hostname or r.get("domain") or "")
        if not host or host not in _PLATFORM_RULES:
            continue

        slug, label, path_re = _PLATFORM_RULES[host]
        title = str(r.get("title") or "").strip()

        # Extract the path slug if the platform exposes one; this is what we
        # use to decide whether the URL actually belongs to the target.
        handle: str | None = None
        if path_re is not None:
            m = path_re.match(parsed.path or "")
            if m:
                candidate = m.group(1).strip()
                if candidate:
                    handle = candidate

        is_match = bool(handle) and _looks_like_target(
            handle or "", confirmed_set, confirmed_name_slug
        )
        if not is_match:
            # Non-matching URL — still leave it in the ToolMessage for the
            # finding_analyst to read; just don't graph-promote it.
            continue

        bucket = per_platform.setdefault(slug, {
            "label": label,
            "urls": [],
            "usernames": [],
            "titles": [],
        })
        if url not in bucket["urls"]:
            bucket["urls"].append(url)
        if title and title not in bucket["titles"]:
            bucket["titles"].append(title)
        if handle and handle not in bucket["usernames"]:
            bucket["usernames"].append(handle)

    if not per_platform:
        return []

    mutations: list[dict[str, Any]] = []
    for slug, bucket in per_platform.items():
        node_id = social_node_id(slug)
        attrs: dict[str, Any] = {
            "source": "web_search",
            "platform": slug,
            "label": bucket["label"],
            "discovered_urls": bucket["urls"],
        }
        if bucket["usernames"]:
            attrs["discovered_usernames"] = bucket["usernames"]
        if bucket["titles"]:
            attrs["discovered_titles"] = bucket["titles"][:3]

        mutations.append({
            "op": "add_entity",
            "node_id": node_id,
            "node_type": NodeType.SOCIAL_ACCOUNT.value,
            "base_risk": 0.0,
            "attrs": attrs,
        })
        # social:<platform> → person.  If Maigret already created this edge,
        # add_finding combines the confidences via probabilistic OR rather
        # than overwriting them.
        mutations.append({
            "op": "add_finding",
            "source_id": node_id,
            "target_id": person_id,
            "edge_type": EdgeType.LINKED_TO.value,
            "confidence": WEB_SEARCH_TO_PERSON_CONFIDENCE,
            "risk_weight": WEB_SEARCH_TO_PERSON_RISK_WEIGHT,
        })

    return mutations
