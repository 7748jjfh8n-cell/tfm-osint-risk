"""GHunt to graph-mutation adapter.

Calibration notes
-----------------
``source_confidence`` is applied ONLY to the ``google -> person`` and
``service -> person`` (LINKED_TO) edges, to reflect the residual identity
uncertainty between a Google account / linked service and the target person.
The ``email -> google`` (CONTROLS) edge is left unmodulated because GHunt
verifies the Google account via Google APIs, which is high-certainty signal.

GHunt Data-Presence Findings
-----------------------------
Beyond the account-level nodes, this adapter creates FINDING nodes for each
type of data that actually exists in the GHunt response.  A FINDING node is
created only if the corresponding data is present and non-empty (e.g. maps
activity is non-zero, profile photo is custom, etc.).  These are deterministic
facts about the Google account, not LLM inferences.

Each FINDING node connects:
  google_account --LINKED_TO--> finding_node
  finding_node   --EXPOSES  --> person
"""

from __future__ import annotations

import json
from typing import Any

from adapters.common import normalize_platform_name, social_node_id
from osint_risk_graph import EdgeType, NodeType

# ---------------------------------------------------------------------------
# Base weights — account-level structure
# ---------------------------------------------------------------------------

EMAIL_BASE_RISK = 0.10
PERSON_BASE_RISK = 0.00

EMAIL_TO_PERSON_CONFIDENCE = 0.90
EMAIL_TO_PERSON_RISK_WEIGHT = 0.80

EMAIL_TO_GOOGLE_CONFIDENCE = 0.95
EMAIL_TO_GOOGLE_RISK_WEIGHT = 0.55

GOOGLE_TO_PERSON_CONFIDENCE = 0.90
GOOGLE_TO_PERSON_RISK_WEIGHT = 0.50

GOOGLE_TO_SERVICE_CONFIDENCE = 0.85
GOOGLE_TO_SERVICE_RISK_WEIGHT = 0.35

SERVICE_TO_PERSON_CONFIDENCE = 0.75
SERVICE_TO_PERSON_RISK_WEIGHT = 0.25

SOURCE_CONFIDENCE_GHUNT = 0.90

# ---------------------------------------------------------------------------
# GHunt finding taxonomy — one entry per extractable data type
# ---------------------------------------------------------------------------

GHUNT_FINDING_TAXONOMY: dict[str, dict[str, Any]] = {
    # --- Profile identity ---
    "profile_photo": {
        "base_risk": 0.35,
        "label": "Custom profile photo",
        "description": (
            "The target has a non-default Google profile picture. It enables "
            "facial recognition and confirms an active, real account."
        ),
    },
    "cover_photo": {
        "base_risk": 0.15,
        "label": "Custom cover photo",
        "description": (
            "The target has a non-default Google cover photo, which indicates "
            "additional profile activity."
        ),
    },
    "display_name": {
        "base_risk": 0.45,
        "label": "Real name on Google profile",
        "description": (
            "The target has a real name associated with their Google account. "
            "It links the real identity to the email address."
        ),
    },
    # --- Google Maps ---
    "maps_activity": {
        "base_risk": 0.55,
        "label": "Public Google Maps activity",
        "description": (
            "The target has public activity on Google Maps (reviews, answers, "
            "edits). It reveals movement patterns and frequently visited places."
        ),
    },
    "maps_reviews": {
        "base_risk": 0.45,
        "label": "Reviews written on Google Maps",
        "description": (
            "The target has posted reviews on Google Maps, revealing visited "
            "locations and personal preferences."
        ),
    },
    "maps_photos": {
        "base_risk": 0.50,
        "label": "Photos posted on Google Maps",
        "description": (
            "The target has posted photos on Google Maps, providing visual "
            "evidence of visited places."
        ),
    },
    # --- Linked Google apps (from inAppReachability) ---
    "app_maps": {
        "base_risk": 0.30,
        "label": "Google Maps linked to the profile",
        "description": (
            "Google Maps appears linked to the target's profile, indicating "
            "active use of Google location services."
        ),
    },
    "app_photos": {
        "base_risk": 0.40,
        "label": "Google Photos linked to the profile",
        "description": (
            "Google Photos appears linked to the target's profile. It indicates "
            "that the target stores personal photos in Google's cloud."
        ),
    },
    "app_meet": {
        "base_risk": 0.20,
        "label": "Google Meet linked to the profile",
        "description": (
            "Google Meet appears linked to the target's profile, confirming use "
            "of Google video conferencing."
        ),
    },
    # --- Other Google services ---
    "play_games": {
        "base_risk": 0.30,
        "label": "Google Play Games profile",
        "description": (
            "The target has an active Google Play Games profile. It may expose "
            "usage habits and connections to other identities."
        ),
    },
    "calendar": {
        "base_risk": 0.70,
        "label": "Accessible Google Calendar data",
        "description": (
            "The target has accessible Google Calendar data. It exposes "
            "schedule, meetings and location patterns: highly sensitive information."
        ),
    },
}

# Map from inAppReachability app name (lower) to taxonomy key
_APP_NAME_TO_FINDING_KEY: dict[str, str] = {
    "maps": "app_maps",
    "photos": "app_photos",
    "meet": "app_meet",
}


def _ghunt_finding_node_id(finding_key: str, email: str) -> str:
    return f"ghunt_finding:{finding_key}:{email}"


def _build_finding_mutations(
    finding_key: str,
    email: str,
    google_node: str,
    extra_attrs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return mutations for one GHunt data-presence FINDING node."""
    taxonomy = GHUNT_FINDING_TAXONOMY[finding_key]
    node_id = _ghunt_finding_node_id(finding_key, email)
    base_risk = float(taxonomy["base_risk"])
    effective_risk_weight = round(base_risk * SOURCE_CONFIDENCE_GHUNT, 4)

    attrs: dict[str, Any] = {
        "source": "ghunt",
        "finding_key": finding_key,
        "label": taxonomy["label"],
        "description": taxonomy["description"],
        "confidence": SOURCE_CONFIDENCE_GHUNT,
    }
    if extra_attrs:
        attrs.update(extra_attrs)

    return [
        {
            "op": "add_entity",
            "node_id": node_id,
            "node_type": NodeType.FINDING.value,
            "base_risk": base_risk,
            "attrs": attrs,
        },
        # finding --EXPOSES--> google_node: the finding exposes data from the
        # Google node, which in turn propagates risk to the person via its
        # LINKED_TO edge. We avoid google->finding + finding->google to prevent cycles.
        {
            "op": "add_finding",
            "source_id": node_id,
            "target_id": google_node,
            "edge_type": EdgeType.EXPOSES.value,
            "confidence": SOURCE_CONFIDENCE_GHUNT,
            "risk_weight": effective_risk_weight,
        },
    ]


def ghunt_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,
) -> list[dict[str, Any]]:
    """Convert GHunt output into graph mutation descriptors."""

    payload = _coerce_result_payload(result)
    email = str(payload.get("email", "")).strip().lower()
    if not email:
        raise ValueError("GHunt result must include non-empty 'email'")

    if person_id is None:
        raise ValueError("person_id is required and cannot be empty")
    person_node = str(person_id).strip()
    if not person_node:
        raise ValueError("person_id is required and cannot be empty")

    email_node = f"email:{email}"
    google_node = social_node_id("google")

    summary = payload.get("summary", {})
    has_data = False
    if isinstance(summary, dict):
        has_data = bool(summary.get("has_data", False))

    google_account = payload.get("google_account", {})
    if not isinstance(google_account, dict):
        google_account = {}

    mutations: list[dict[str, Any]] = [
        {
            "op": "add_entity",
            "node_id": email_node,
            "node_type": NodeType.EMAIL.value,
            "base_risk": EMAIL_BASE_RISK,
            "attrs": {"source": "ghunt"},
        },
        {
            "op": "add_entity",
            "node_id": person_node,
            "node_type": NodeType.PERSON.value,
            "base_risk": PERSON_BASE_RISK,
            "attrs": {"source": "ghunt"},
        },
        {
            "op": "add_finding",
            "source_id": email_node,
            "target_id": person_node,
            "edge_type": EdgeType.CONTROLS.value,
            "confidence": EMAIL_TO_PERSON_CONFIDENCE,
            "risk_weight": EMAIL_TO_PERSON_RISK_WEIGHT,
        },
    ]

    if has_data or google_account:
        mutations.append(
            {
                "op": "add_entity",
                "node_id": google_node,
                "node_type": NodeType.SOCIAL_ACCOUNT.value,
                "base_risk": 0.0,
                "attrs": {
                    "source": "ghunt",
                    "platform": "google",
                    "gaia_id": google_account.get("gaia_id"),
                    "display_name": google_account.get("display_name"),
                    "has_data": has_data,
                    "source_confidence": SOURCE_CONFIDENCE_GHUNT,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": email_node,
                "target_id": google_node,
                "edge_type": EdgeType.CONTROLS.value,
                "confidence": EMAIL_TO_GOOGLE_CONFIDENCE,
                "risk_weight": EMAIL_TO_GOOGLE_RISK_WEIGHT,
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": google_node,
                "target_id": person_node,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": GOOGLE_TO_PERSON_CONFIDENCE,
                "risk_weight": GOOGLE_TO_PERSON_RISK_WEIGHT * SOURCE_CONFIDENCE_GHUNT,
            }
        )

        # ---------------------------------------------------------------
        # Data-presence FINDING nodes
        # ---------------------------------------------------------------
        profile_container = google_account.get("PROFILE_CONTAINER", {}) or {}
        profile = profile_container.get("profile", {}) or {}

        _add_profile_findings(mutations, profile, email, google_node)
        _add_maps_findings(mutations, profile_container, email, google_node)
        _add_service_findings(mutations, profile_container, email, google_node)

    linked_services = google_account.get("linked_services", [])
    if not isinstance(linked_services, list):
        linked_services = []

    for service in linked_services:
        service_name = str(service).strip().lower()
        if not service_name:
            continue

        canonical_service = normalize_platform_name(f"google-{service_name}")
        service_node = social_node_id(f"google-{service_name}")
        mutations.append(
            {
                "op": "add_entity",
                "node_id": service_node,
                "node_type": NodeType.SOCIAL_ACCOUNT.value,
                "base_risk": 0.0,
                "attrs": {
                    "source": "ghunt",
                    "platform": canonical_service,
                    "provider": "google",
                    "source_confidence": SOURCE_CONFIDENCE_GHUNT,
                },
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": google_node,
                "target_id": service_node,
                "edge_type": EdgeType.CONTROLS.value,
                "confidence": GOOGLE_TO_SERVICE_CONFIDENCE,
                "risk_weight": GOOGLE_TO_SERVICE_RISK_WEIGHT,
            }
        )
        mutations.append(
            {
                "op": "add_finding",
                "source_id": service_node,
                "target_id": person_node,
                "edge_type": EdgeType.LINKED_TO.value,
                "confidence": SERVICE_TO_PERSON_CONFIDENCE,
                "risk_weight": SERVICE_TO_PERSON_RISK_WEIGHT * SOURCE_CONFIDENCE_GHUNT,
            }
        )

    return mutations


# ---------------------------------------------------------------------------
# Private helpers — data-presence detection
# ---------------------------------------------------------------------------

def _add_profile_findings(
    mutations: list[dict[str, Any]],
    profile: dict[str, Any],
    email: str,
    google_node: str,
) -> None:
    """Detect profile-level data and append FINDING mutations."""

    # Custom profile photo (non-default image uploaded by the user)
    profile_photos = profile.get("profilePhotos", {}) or {}
    profile_photo_entry = profile_photos.get("PROFILE", {}) or {}
    if profile_photo_entry and not profile_photo_entry.get("isDefault", True):
        mutations.extend(
            _build_finding_mutations(
                "profile_photo", email, google_node,
                extra_attrs={"photo_url": profile_photo_entry.get("url")},
            )
        )

    # Custom cover photo (non-default)
    cover_photos = profile.get("coverPhotos", {}) or {}
    cover_photo_entry = next(iter(cover_photos.values()), {}) if cover_photos else {}
    if cover_photo_entry and not cover_photo_entry.get("isDefault", True):
        mutations.extend(
            _build_finding_mutations("cover_photo", email, google_node)
        )

    # Real display name present in profile
    names = profile.get("names", {}) or {}
    if names:
        first_name_entry = next(iter(names.values()), {}) or {}
        mutations.extend(
            _build_finding_mutations(
                "display_name", email, google_node,
                extra_attrs={"display_name": first_name_entry.get("displayName")},
            )
        )

    # Linked apps from inAppReachability
    in_app = profile.get("inAppReachability", {}) or {}
    in_app_profile = in_app.get("PROFILE", {}) or {}
    apps = [str(a).lower() for a in (in_app_profile.get("apps", []) or [])]
    for app_name in apps:
        finding_key = _APP_NAME_TO_FINDING_KEY.get(app_name)
        if finding_key:
            mutations.extend(
                _build_finding_mutations(finding_key, email, google_node)
            )


def _add_maps_findings(
    mutations: list[dict[str, Any]],
    profile_container: dict[str, Any],
    email: str,
    google_node: str,
) -> None:
    """Detect Google Maps data and append FINDING mutations."""
    maps_data = profile_container.get("maps")
    if not maps_data or not isinstance(maps_data, dict):
        return

    stats: dict[str, Any] = maps_data.get("stats", {}) or {}

    def stat(key: str) -> int:
        val = stats.get(key, 0)
        try:
            return int(val)
        except (TypeError, ValueError):
            return 0

    total_activity = sum(
        stat(k) for k in ("Reviews", "Ratings", "Photos", "Videos",
                           "Captions", "Answers", "Edits", "Places added",
                           "Roads added", "Facts checked", "Q&A")
    )

    if total_activity > 0:
        mutations.extend(
            _build_finding_mutations(
                "maps_activity", email, google_node,
                extra_attrs={"total_contributions": total_activity, "stats": stats},
            )
        )

    if stat("Reviews") > 0:
        mutations.extend(
            _build_finding_mutations(
                "maps_reviews", email, google_node,
                extra_attrs={"review_count": stat("Reviews")},
            )
        )

    if stat("Photos") > 0:
        mutations.extend(
            _build_finding_mutations(
                "maps_photos", email, google_node,
                extra_attrs={"photo_count": stat("Photos")},
            )
        )


def _add_service_findings(
    mutations: list[dict[str, Any]],
    profile_container: dict[str, Any],
    email: str,
    google_node: str,
) -> None:
    """Detect optional Google service presence and append FINDING mutations."""
    if profile_container.get("play_games") is not None:
        mutations.extend(
            _build_finding_mutations("play_games", email, google_node)
        )

    if profile_container.get("calendar") is not None:
        mutations.extend(
            _build_finding_mutations("calendar", email, google_node)
        )


def _coerce_result_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        payload = json.loads(result)
        if not isinstance(payload, dict):
            raise ValueError("GHunt result JSON must decode to an object")
        return payload
    if isinstance(result, dict):
        return result
    raise ValueError("GHunt result must be a JSON string or dict")
