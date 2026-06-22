"""Web-mediated identity confirmation store.

Subclasses ``IdentityConfirmationStore`` to bridge the synchronous ``_prompt``
hook (called from the worker thread, deep inside the LangGraph pipeline) to
the HTTP request/response cycle:

  1. The worker thread calls ``ask_email`` / ``ask_username`` while running
     the pipeline.
  2. The base class calls our ``_prompt`` override, which queues the
     question on the Job and blocks on a ``threading.Event``.
  3. The FastAPI ``/confirm`` handler reads the pending question, the
     frontend shows it to the user, the user clicks accept/deny, and the
     handler calls ``resolve(accept)`` which sets the event.
  4. ``_prompt`` unblocks and returns the user's decision.

If the user cancels the job, ``cancel()`` is called from the handler;
``_prompt`` then returns False (deny) and the pipeline continues unwinding.
A subsequent check on the job's cancelled flag in the worker terminates the
run cleanly.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass

from user_confirmation import IdentityConfirmationStore


# How long the worker thread blocks waiting for a web /confirm response
# before auto-accepting.  Mirrored in the frontend modal countdown.
PROMPT_TIMEOUT_SECONDS = 30


@dataclass
class PendingPrompt:
    kind: str
    value: str
    source: str
    event: threading.Event
    answer: bool | None = None


class WebIdentityConfirmationStore(IdentityConfirmationStore):
    """Confirmation store whose ``_prompt`` blocks until a web handler resolves it.

    If the user does not respond within ``PROMPT_TIMEOUT_SECONDS``, the
    prompt auto-accepts.  This matches the UX promised in the modal and
    prevents an abandoned browser session from blocking a job (and the
    global single-job slot) indefinitely.
    """

    def __init__(self, timeout_seconds: int = PROMPT_TIMEOUT_SECONDS) -> None:
        super().__init__(auto_yes=False)
        self._lock = threading.Lock()
        self._pending: PendingPrompt | None = None
        self._history: deque[PendingPrompt] = deque(maxlen=50)
        self._cancelled = False
        self._timeout_seconds = timeout_seconds

    # -------------------------------------------------------- worker-side
    def _prompt(self, kind: str, value: str, source: str) -> bool:
        ev = threading.Event()
        pp = PendingPrompt(kind=kind, value=value, source=source, event=ev)

        with self._lock:
            if self._cancelled:
                return False
            self._pending = pp

        resolved = ev.wait(self._timeout_seconds)

        with self._lock:
            self._pending = None
            self._history.append(pp)
            if not resolved and pp.answer is None:
                # Timeout: auto-accept, as promised by the frontend modal.
                pp.answer = True
            return bool(pp.answer)

    # ------------------------------------------------------- web-side API
    def get_pending(self) -> PendingPrompt | None:
        with self._lock:
            return self._pending

    def resolve(self, kind: str, value: str, accept: bool) -> bool:
        """Resolve the current pending prompt if it matches.

        Returns True if a pending prompt was matched and resolved; False if
        there was no pending prompt or the (kind, value) didn't match the
        currently displayed question.
        """
        with self._lock:
            pp = self._pending
            if pp is None:
                return False
            if pp.kind != kind or pp.value != value:
                return False
            pp.answer = accept
            pp.event.set()
            return True

    def cancel(self) -> None:
        """Mark the store as cancelled and unblock any waiting prompt with deny."""
        with self._lock:
            self._cancelled = True
            pp = self._pending
            if pp is not None and not pp.event.is_set():
                pp.answer = False
                pp.event.set()

    @property
    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled
