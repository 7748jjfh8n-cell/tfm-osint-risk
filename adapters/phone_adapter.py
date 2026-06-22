"""PhoneInfoga to graph-mutation adapter.

The PHONE node was already created by the identity-seed step in
``graph_updater_node`` when the user supplied ``--phone``.  This adapter only
**enriches** that existing node with attributes coming from PhoneInfoga's
scanners (carrier, country, line type, validity, …).  It does NOT create new
identifier nodes — phone numbers we discover from other sources would be a
separate pipeline path with the existing confirmation gate.

The mutations rely on ``add_entity`` being idempotent: re-adding the same
node merges attributes rather than overwriting it.

Risk calibration
----------------
The PHONE node's ``base_risk`` is bumped slightly for line types that carry
heavier OSINT signal:

* ``mobile``  → 0.12   (binds to many online accounts via SMS 2FA)
* ``voip``    → 0.20   (often points to disposable / OSINT-evasion numbers,
                        but inversely also indicates likely automation tools)
* ``landline``→ 0.10   (default seed risk; line type adds little extra risk)
"""

from __future__ import annotations

import json
from typing import Any

from adapters.common import phone_node_id, slugify
from osint_risk_graph import EdgeType, NodeType


_BASE_RISK_BY_LINE_TYPE: dict[str, float] = {
    "mobile":   0.12,
    "voip":     0.20,
    "landline": 0.10,
}

# COUNTRY / LOCATION nodes are informational context — they shouldn't add
# meaningful risk to the person.  Confidence is high (the country is asserted
# by an external lookup), risk_weight is low so propagation stays muted.
_LOCATED_IN_CONFIDENCE = 0.95
_LOCATED_IN_RISK_WEIGHT = 0.05
_COUNTRY_BASE_RISK = 0.0
_LOCATION_BASE_RISK = 0.0


def _coerce_payload(result: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, str):
        if not result.strip():
            return {}
        try:
            data = json.loads(result)
        except json.JSONDecodeError:
            return {}
        return data if isinstance(data, dict) else {}
    return result or {}


def _pick(*values: Any) -> Any:
    """Return the first non-empty value from the args (None/empty-string aware)."""
    for v in values:
        if v not in (None, "", []):
            return v
    return None


def phoneinfoga_result_to_mutations(
    result: str | dict[str, Any],
    *,
    person_id: str | None = None,  # accepted for API symmetry; unused
) -> list[dict[str, Any]]:
    """Convert a lookup_phone result into graph mutation descriptors.

    Returns an empty list if the payload is malformed or carries no phone
    number (the upstream tool already records errors so silent skip is fine).
    """
    data = _coerce_payload(result)
    number = str(data.get("number") or "").strip()
    if not number:
        return []

    validation = data.get("validation") or {}
    scanners = data.get("scanners") or {}
    local = scanners.get("local") or {}
    numverify = scanners.get("numverify") or {}

    attrs: dict[str, Any] = {"source": "phoneinfoga"}

    # Validity: prefer the explicit validate response, fall back to local scanner.
    valid_flag = _pick(validation.get("valid"), local.get("valid"))
    if valid_flag is not None:
        attrs["valid"] = bool(valid_flag)

    # Formatted representations and carrier/country come from validate + local.
    for field in ("e164", "international", "local", "carrier", "country"):
        v = _pick(validation.get(field), local.get(field))
        if v not in (None, ""):
            attrs[field] = v

    cc = _pick(validation.get("countryCode"), local.get("countryCode"))
    if cc not in (None, ""):
        attrs["country_code"] = cc

    # numverify enriches with line type + geographic location.
    if isinstance(numverify, dict):
        for src_key, dst_key in (
            ("line_type",       "line_type"),
            ("location",        "location"),
            ("country_name",    "country_name"),
            ("country_prefix",  "country_prefix"),
            ("carrier",         "numverify_carrier"),
        ):
            v = numverify.get(src_key)
            if v not in (None, ""):
                attrs[dst_key] = v

    # If the local scanner already returned a useful line-type attribute, use it.
    line_type = str(attrs.get("line_type", "") or "").lower()
    base_risk = _BASE_RISK_BY_LINE_TYPE.get(line_type, 0.10)

    # If we know the number is invalid, drop the risk — invalid numbers carry
    # no OSINT signal but the PHONE node still exists for transparency.
    if attrs.get("valid") is False:
        base_risk = 0.0

    phone_id = phone_node_id(number)
    mutations: list[dict[str, Any]] = [{
        "op": "add_entity",
        "node_id": phone_id,
        "node_type": NodeType.PHONE.value,
        "base_risk": base_risk,
        "attrs": attrs,
    }]

    # ── Country node ───────────────────────────────────────────────────────
    country_code = attrs.get("country")          # e.g. "ES"
    country_name = attrs.get("country_name")     # e.g. "Spain"
    country_id: str | None = None
    if country_code:
        country_id = f"country:{slugify(country_code)}"
        country_attrs: dict[str, Any] = {"source": "phoneinfoga", "iso_code": country_code}
        if country_name:
            country_attrs["name"] = country_name
        mutations.append({
            "op": "add_entity",
            "node_id": country_id,
            "node_type": NodeType.COUNTRY.value,
            "base_risk": _COUNTRY_BASE_RISK,
            "attrs": country_attrs,
        })
        mutations.append({
            "op": "add_finding",
            "source_id": phone_id,
            "target_id": country_id,
            "edge_type": EdgeType.LOCATED_IN.value,
            "confidence": _LOCATED_IN_CONFIDENCE,
            "risk_weight": _LOCATED_IN_RISK_WEIGHT,
        })

    # ── Location node (city / region) ──────────────────────────────────────
    # numverify's location often comes back as a city ("Madrid") or empty.
    location_raw = str(attrs.get("location") or "").strip()
    if location_raw:
        loc_slug = slugify(location_raw)
        loc_id = f"location:{loc_slug}"
        loc_attrs: dict[str, Any] = {"source": "phoneinfoga", "name": location_raw}
        if country_code:
            loc_attrs["country"] = country_code
        mutations.append({
            "op": "add_entity",
            "node_id": loc_id,
            "node_type": NodeType.LOCATION.value,
            "base_risk": _LOCATION_BASE_RISK,
            "attrs": loc_attrs,
        })
        mutations.append({
            "op": "add_finding",
            "source_id": phone_id,
            "target_id": loc_id,
            "edge_type": EdgeType.LOCATED_IN.value,
            "confidence": _LOCATED_IN_CONFIDENCE,
            "risk_weight": _LOCATED_IN_RISK_WEIGHT,
        })
        # Location → country hierarchy
        if country_id:
            mutations.append({
                "op": "add_finding",
                "source_id": loc_id,
                "target_id": country_id,
                "edge_type": EdgeType.LOCATED_IN.value,
                "confidence": _LOCATED_IN_CONFIDENCE,
                "risk_weight": _LOCATED_IN_RISK_WEIGHT,
            })

    return mutations
