"""Shared helpers for OSINT tool adapters.

Consolidates slug/platform normalization and social-account id construction so
that two adapters reporting the same logical platform (e.g. Maigret via username
and Holehe via email, both finding GitHub) converge on a single graph node.
Per-run dedup is per-person: the graph is scoped to one target per run, so the
platform alone is enough to identify a SOCIAL_ACCOUNT; trace back to the source
is preserved by the incoming edges (username->social, email->social) and the
``source`` attribute on the node.
"""

from __future__ import annotations

import re


_PLATFORM_ALIASES: dict[str, str] = {
    "githubgist": "github-gist",
    "githubgist-github": "github-gist",
    "tiktok-online-viewer": "tiktok-online-viewer",
    "tiktok-online-viewer-tiktok": "tiktok-online-viewer",
}


def slugify(value: str) -> str:
    """Lowercase and replace non-alphanumeric runs with a single hyphen."""

    slug = re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-")
    return slug or "unknown"


def normalize_platform_name(name: str) -> str:
    """Map platform-name variants to a canonical slug.

    Handles casing ("GitHub" -> "github"), host suffixes ("github.com" -> "github"),
    and a small alias table for tools that embed a source hint
    (e.g. "GitHubGist [GitHub]" -> "github-gist").
    """

    raw = str(name).strip().lower()
    if raw.endswith(".com") or raw.endswith(".net") or raw.endswith(".org"):
        raw = raw.rsplit(".", 1)[0]

    slug = slugify(raw)
    return _PLATFORM_ALIASES.get(slug, slug)


def social_node_id(platform: str) -> str:
    """Canonical SOCIAL_ACCOUNT node id keyed by normalized platform only.

    Intentionally does NOT include username or email: the graph is per-run
    per-person, so two adapters discovering the same platform must collapse
    onto the same node. Provenance is carried by edges and the ``source`` attr.
    """

    return f"social:{normalize_platform_name(platform)}"


def normalize_phone(raw: str) -> str:
    """Whitespace-stripped phone string used to key PHONE nodes.

    Mirrors the normalization applied by the identity-seed step in
    ``graph_updater_node`` so that the seed and the PhoneInfoga adapter
    converge on the same ``phone:<value>`` node id.
    """

    return re.sub(r"\s+", "", str(raw or "").strip())


def phone_node_id(raw: str) -> str:
    """Canonical PHONE node id."""

    return f"phone:{normalize_phone(raw)}"


# Public free-mail providers — emails on these are NOT institutional.
_PUBLIC_MAIL_DOMAINS: frozenset[str] = frozenset({
    "gmail.com", "googlemail.com",
    "hotmail.com", "outlook.com", "live.com", "msn.com", "hotmail.es",
    "yahoo.com", "yahoo.es", "ymail.com",
    "icloud.com", "me.com", "mac.com",
    "proton.me", "protonmail.com", "pm.me",
    "gmx.com", "gmx.net", "gmx.es",
    "mail.com", "aol.com", "yandex.com", "yandex.ru",
    "fastmail.com", "tutanota.com", "tuta.io", "zoho.com",
    "hey.com", "duck.com",
})


def extract_institution_domain(email: str) -> str | None:
    """Return the canonical organisational domain of *email*, or None.

    Free-mail providers (gmail, outlook, etc.) return None because they don't
    represent an institutional affiliation.  Academic two-level TLDs (``.ac.uk``,
    ``.edu.ar``) collapse to three labels; everything else to two.

    Examples
    --------
    >>> extract_institution_domain("a@gmail.com")
    None
    >>> extract_institution_domain("jdoe@mail.example.edu")
    'example.edu'
    >>> extract_institution_domain("alice@cl.cam.ac.uk")
    'cam.ac.uk'
    >>> extract_institution_domain("alice@acme-corp.de")
    'acme-corp.de'
    """
    if not email or "@" not in email:
        return None
    domain = email.rsplit("@", 1)[1].strip().lower()
    if not domain or domain in _PUBLIC_MAIL_DOMAINS:
        return None
    parts = [p for p in domain.split(".") if p]
    if len(parts) >= 3 and parts[-2] in ("ac", "edu", "co", "or", "ne", "gov"):
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain
