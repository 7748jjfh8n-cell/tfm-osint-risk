"""Interactive user confirmation for identities discovered during pivot iterations.

The pivot_researcher node may surface secondary emails and usernames from its
tool results (e.g. commit-author emails from GitHub, display names linked to
the GitHub account).  Before those identifiers are added to the knowledge
graph or used as the seed of a further pivot, the user is prompted to confirm
whether each one really belongs to them.  Denied identifiers are filtered out
of adapter inputs and never enter the graph.

Initial-scan results (HIBP/Maigret/Holehe/GHunt on the primary email/username)
are NOT gated by this store — the user supplied those identifiers as input,
so everything that flows directly from them is taken as ground truth.

This module exposes:

* ``IdentityConfirmationStore`` — base class with the bookkeeping (caching,
  normalisation, persistence) and an abstract ``_prompt()`` hook.  The default
  implementation is non-interactive: ``auto_yes=True`` accepts everything,
  ``auto_yes=False`` denies everything.  Use this directly only from
  non-interactive callers (tests, ``--only-graph``, smoke checks).

* ``StdinIdentityConfirmationStore`` — concrete subclass that asks the user
  via ``input()``.  This is what the CLI (``main.py``) uses.

The web backend (added later) provides its own subclass that bridges
``_prompt()`` to an HTTP request/response cycle.
"""

from __future__ import annotations

import json
import os
import sys


def _normalize_email(email: str) -> str:
    return email.strip().lower()


def _normalize_username(username: str) -> str:
    return username.strip().lower()


class IdentityConfirmationStore:
    """Records user decisions on pivot-discovered identifiers.

    Each identifier is keyed as ``"email:<value>"`` or ``"username:<value>"``.
    Decision values:

    * ``"yes"``  — confirmed
    * ``"no"``   — denied; identifier is filtered out
    * ``"auto"`` — auto-yes mode (``auto_yes=True``); treated as confirmed

    Subclasses override ``_prompt(kind, value, source)`` to choose how to ask
    the user.  The base class's ``_prompt`` is non-interactive: it returns
    True iff ``auto_yes`` is set.
    """

    def __init__(self, *, auto_yes: bool = False) -> None:
        self.auto_yes = auto_yes
        self.decisions: dict[str, str] = {}

    # ------------------------------------------------------------------ ask
    def ask_email(self, email: str, source: str) -> bool:
        return self._ask("email", _normalize_email(email), source)

    def ask_username(self, username: str, source: str) -> bool:
        return self._ask("username", _normalize_username(username), source)

    def _ask(self, kind: str, value: str, source: str) -> bool:
        if not value:
            return False

        key = f"{kind}:{value}"
        if key in self.decisions:
            return self.decisions[key] in ("yes", "auto")

        if self.auto_yes:
            self.decisions[key] = "auto"
            print(
                f"[auto-yes] Accepting pivot {kind} '{value}' (source: {source})",
                file=sys.stderr,
            )
            return True

        confirmed = self._prompt(kind, value, source)
        self.decisions[key] = "yes" if confirmed else "no"
        return confirmed

    # ------------------------------------------------------------- _prompt
    def _prompt(self, kind: str, value: str, source: str) -> bool:
        # Non-interactive default: deny everything.  Subclasses override.
        return False

    # ---------------------------------------------------------------- query
    def is_denied_email(self, email: str) -> bool:
        return self.decisions.get(f"email:{_normalize_email(email)}") == "no"

    def is_denied_username(self, username: str) -> bool:
        return self.decisions.get(f"username:{_normalize_username(username)}") == "no"

    def is_confirmed_email(self, email: str) -> bool:
        return self.decisions.get(f"email:{_normalize_email(email)}") in ("yes", "auto")

    def is_confirmed_username(self, username: str) -> bool:
        return self.decisions.get(f"username:{_normalize_username(username)}") in ("yes", "auto")

    def known(self, kind: str, value: str) -> bool:
        if kind == "email":
            v = _normalize_email(value)
        else:
            v = _normalize_username(value)
        return f"{kind}:{v}" in self.decisions

    # ---------------------------------------------------------- persistence
    def to_dict(self) -> dict[str, str]:
        return dict(self.decisions)

    def save(self, path: str) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2, sort_keys=True)


class StdinIdentityConfirmationStore(IdentityConfirmationStore):
    """Confirmation store that prompts the user via stdin.

    Used by the CLI (``main.py``).  Behaviour is identical to the original
    pre-refactor ``IdentityConfirmationStore``.
    """

    def _prompt(self, kind: str, value: str, source: str) -> bool:
        prompt = (
            f"\n[?] Pivot discovered a new {kind}: '{value}' "
            f"(source: {source})\n"
            f"    Does this {kind} belong to you? [y/N]: "
        )
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            answer = ""

        if answer in ("y", "yes"):
            print(f"    -> confirmed; '{value}' will be included.", file=sys.stderr)
            return True

        print(f"    -> denied; '{value}' will be filtered out.", file=sys.stderr)
        return False
