"""Input sanitisation for the web layer.

Emails, usernames and phones submitted from a form are eventually passed to
subprocess-invoked tools (maigret, holehe, ghunt, phoneinfoga).  We apply
strict regex whitelists at the boundary so that nothing surprising reaches
those subprocesses, and reject the whole submission with a clear error.
"""

from __future__ import annotations

import re
from typing import Iterable

# RFC 5321-ish length cap; the regex is intentionally simple, not exhaustive.
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")
_USERNAME_RE = re.compile(r"^[A-Za-z0-9._\-]{1,40}$")
_PHONE_RE = re.compile(r"^\+[1-9]\d{6,14}$")  # E.164: leading +, 7..15 digits

MAX_EMAILS = 3
MAX_USERNAMES = 4
MAX_PHONES = 1
MAX_NAME_LEN = 80


class ValidationError(ValueError):
    """Raised when the submitted form fails validation.  Caught by the
    FastAPI handler and turned into a 400 response."""


def _check_count(name: str, values: list[str], maximum: int) -> None:
    if len(values) > maximum:
        raise ValidationError(f"Too many {name}: max {maximum}, got {len(values)}.")


def validate_emails(emails: Iterable[str]) -> list[str]:
    cleaned = [e.strip() for e in emails if e and e.strip()]
    _check_count("emails", cleaned, MAX_EMAILS)
    if not cleaned:
        raise ValidationError("At least one email is required.")
    for e in cleaned:
        if len(e) > 254 or not _EMAIL_RE.match(e):
            raise ValidationError(f"Invalid email: '{e}'.")
    # Dedup preserving order, lowercased.
    seen: set[str] = set()
    out: list[str] = []
    for e in cleaned:
        low = e.lower()
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def validate_usernames(usernames: Iterable[str]) -> list[str]:
    cleaned = [u.strip() for u in usernames if u and u.strip()]
    _check_count("usernames", cleaned, MAX_USERNAMES)
    for u in cleaned:
        if not _USERNAME_RE.match(u):
            raise ValidationError(
                f"Invalid username: '{u}' (allowed: A-Z, a-z, 0-9, '.', '_', '-', "
                f"length 1-40)."
            )
    seen: set[str] = set()
    out: list[str] = []
    for u in cleaned:
        low = u.lower()
        if low not in seen:
            seen.add(low)
            out.append(low)
    return out


def validate_phones(phones: Iterable[str]) -> list[str]:
    cleaned = [p.strip().replace(" ", "") for p in phones if p and p.strip()]
    _check_count("phones", cleaned, MAX_PHONES)
    for p in cleaned:
        if not _PHONE_RE.match(p):
            raise ValidationError(
                f"Invalid phone: '{p}' (must be E.164: leading '+' and 7-15 digits)."
            )
    return list(dict.fromkeys(cleaned))


def validate_name(name: str) -> str:
    name = (name or "").strip()
    if len(name) > MAX_NAME_LEN:
        raise ValidationError(f"Name too long (max {MAX_NAME_LEN} chars).")
    # Reject control characters; allow letters, spaces, punctuation.
    if any(ord(c) < 0x20 for c in name):
        raise ValidationError("Name contains control characters.")
    return name
