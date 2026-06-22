"""Job state machine + worker for the OSINT web backend.

Design constraints (see step 2 of the refactor):

  * Only ONE OSINT run executes at a time (per FastAPI process).  The
    pipeline is CPU- and API-quota-heavy; serialising is the simplest way
    to keep rate limits sane.
  * After a job finishes (success, failure, or cancel) the manager enters
    a COOLDOWN state for ``COOLDOWN_SECONDS``.  New submissions during
    cooldown are rejected with a 429.
  * The pipeline runs in a dedicated daemon thread per job, because
    LangGraph's ``.invoke()`` is blocking.  The FastAPI handlers stay on
    the event loop and communicate with the worker through the Job's
    ``WebIdentityConfirmationStore`` and shared state under a lock.
  * Per-run filesystem isolation: every job gets ``runs/<run_id>/`` and
    writes its ``debug_output/`` and ``graph.html`` there.  No two runs
    can stomp on each other's files.
"""

from __future__ import annotations

import os
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING

from web.confirmation import WebIdentityConfirmationStore

if TYPE_CHECKING:
    from web.adviser_session import AdviserSession


# 60s cooldown between job completions, as agreed with the user.
COOLDOWN_SECONDS = 60

# Hard upper bound on a single pipeline run.  If exceeded, the job is marked
# FAILED and the system slot is released so other users can submit.  The
# worker thread itself cannot be forcibly killed in Python; it stays alive
# in the background until LangGraph's current API call returns, at which
# point its result is discarded by the idempotent ``_finish``.
MAX_RUN_SECONDS = 15 * 60

# Root directory for per-run artefacts.  Created on first job.
RUNS_ROOT = "runs"


@dataclass
class Job:
    id: str
    created_at: float
    emails: list[str]
    usernames: list[str]
    phones: list[str]
    full_name: str
    output_dir: str          # absolute path: runs/<id>/debug_output
    run_root: str            # absolute path: runs/<id>
    graph_html_path: str     # absolute path: runs/<id>/graph.html
    status: str = "PENDING"  # PENDING|RUNNING|AWAITING_CONFIRMATION|COMPLETED|FAILED|CANCELLED
    message: str = ""
    error: str | None = None
    confirmation_store: WebIdentityConfirmationStore = field(
        default_factory=WebIdentityConfirmationStore
    )
    adviser: "AdviserSession | None" = None
    # Internal; mutated by the worker.  Frontend never sees these directly.
    _result: dict | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _finished: bool = False                    # idempotency guard for _finish
    _timeout_timer: "threading.Timer | None" = None


class JobManager:
    """Process-global singleton (see ``manager`` below).

    Thread-safe.  All public methods that touch ``_state`` acquire ``_lock``.
    """

    def __init__(
        self,
        cooldown_seconds: int = COOLDOWN_SECONDS,
        max_run_seconds: int = MAX_RUN_SECONDS,
    ) -> None:
        self._lock = threading.Lock()
        self._state = "IDLE"             # IDLE | BUSY | COOLDOWN
        self._current_job_id: str | None = None
        self._cooldown_until: float = 0.0
        self._cooldown_seconds = cooldown_seconds
        self._max_run_seconds = max_run_seconds
        self._jobs: dict[str, Job] = {}

    # ------------------------------------------------------ system state
    def system_status(self) -> dict:
        with self._lock:
            self._maybe_clear_cooldown()
            remaining = max(0, int(self._cooldown_until - time.time()))
            return {
                "state": self._state,
                "current_job_id": self._current_job_id,
                "cooldown_remaining_seconds": remaining if self._state == "COOLDOWN" else 0,
            }

    def _maybe_clear_cooldown(self) -> None:
        # MUST be called with _lock held.
        if self._state == "COOLDOWN" and time.time() >= self._cooldown_until:
            self._state = "IDLE"
            self._cooldown_until = 0.0

    # ---------------------------------------------------------- submit
    def try_start(
        self,
        *,
        emails: list[str],
        usernames: list[str],
        phones: list[str],
        full_name: str,
    ) -> tuple[Job | None, str]:
        """Atomically check state and start a new job.

        Returns ``(Job, "")`` on success or ``(None, reason)`` if the system
        is BUSY or in COOLDOWN.
        """
        with self._lock:
            self._maybe_clear_cooldown()
            if self._state == "BUSY":
                return None, "Another assessment is already running. Please wait."
            if self._state == "COOLDOWN":
                remaining = max(1, int(self._cooldown_until - time.time()))
                return None, (
                    f"Cooldown active ({remaining}s remaining). This avoids "
                    f"exceeding the OSINT tools' rate limits."
                )

            job_id = self._new_job_id()
            run_root = os.path.abspath(os.path.join(RUNS_ROOT, job_id))
            output_dir = os.path.join(run_root, "debug_output")
            graph_html = os.path.join(run_root, "graph.html")
            os.makedirs(output_dir, exist_ok=True)

            job = Job(
                id=job_id,
                created_at=time.time(),
                emails=emails,
                usernames=usernames,
                phones=phones,
                full_name=full_name,
                output_dir=output_dir,
                run_root=run_root,
                graph_html_path=graph_html,
            )
            self._jobs[job_id] = job
            self._state = "BUSY"
            self._current_job_id = job_id

        # Spawn the worker outside the lock.
        t = threading.Thread(target=self._run, args=(job,), name=f"job-{job_id}", daemon=True)
        t.start()
        # Arm the hard-timeout timer.
        job._timeout_timer = threading.Timer(
            self._max_run_seconds, self._on_timeout, args=(job,)
        )
        job._timeout_timer.daemon = True
        job._timeout_timer.start()
        return job, ""

    @staticmethod
    def _new_job_id() -> str:
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        return f"{ts}-{uuid.uuid4().hex[:8]}"

    # ----------------------------------------------------------- lookup
    def get_job(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    # ----------------------------------------------------------- cancel
    def cancel(self, job_id: str) -> bool:
        job = self.get_job(job_id)
        if job is None:
            return False
        with job._lock:
            if job._finished or job.status in ("COMPLETED", "FAILED", "CANCELLED"):
                return False
        # Unblock the worker if it is waiting on a confirmation prompt.
        job.confirmation_store.cancel()
        # Atomically transition to CANCELLED so a later worker-thread
        # _finish(COMPLETED) becomes a no-op.
        self._finish(job, status="CANCELLED", error="Cancelled by user.")
        return True

    # ------------------------------------------------------- worker body
    def _run(self, job: Job) -> None:
        # Lazy-import to keep the top-level module-load fast and to avoid a
        # circular import (main imports user_confirmation; we import main).
        import main as main_module
        import agents
        import visualize

        with job._lock:
            job.status = "RUNNING"
            job.message = "Collecting OSINT data..."

        try:
            result = main_module.run_assessment(
                emails=job.emails,
                usernames=job.usernames,
                phones=job.phones,
                full_name=job.full_name,
                verbose=False,
                auto_yes=False,
                output_dir=job.output_dir,
                confirmation_store=job.confirmation_store,
            )
        except Exception as exc:  # noqa: BLE001 — surface any pipeline failure
            self._finish(job, status="FAILED", error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc(file=sys.stderr)
            return

        if job.confirmation_store.cancelled:
            self._finish(job, status="CANCELLED", error="Cancelled during pipeline.")
            return

        # Pipeline finished — render the interactive graph for the frontend.
        graph_path = os.path.join(job.output_dir, "last_osint_graph.json")
        risk_path = os.path.join(job.output_dir, "last_risk_assessment.json")
        try:
            visualize.render_graph(
                graph_source=graph_path,
                risk_assessment=risk_path,
                png_output_path=os.path.join(job.run_root, "graph.png"),
                html_output_path=job.graph_html_path,
            )
        except Exception as exc:  # noqa: BLE001
            self._finish(job, status="FAILED", error=f"Graph render: {exc}")
            traceback.print_exc(file=sys.stderr)
            return

        with job._lock:
            job._result = result
            job.status = "COMPLETED"
            job.message = "Assessment complete."

        # Lazy-initialise the adviser session so the first GET to /adviser
        # generates the initial assessment on demand (not on every run).
        # We don't pre-warm here to keep the cooldown clock honest: cooldown
        # measures time from pipeline finish, not from first adviser query.

        self._finish(job, status="COMPLETED")

    def _finish(self, job: Job, *, status: str, error: str | None = None) -> None:
        # Idempotency: a job can be timed out from one thread while the worker
        # is still mid-call.  Only the first _finish() actually transitions
        # state; subsequent calls are no-ops.
        with job._lock:
            if job._finished:
                return
            job._finished = True

            if status == "FAILED":
                job.status = "FAILED"
                job.error = error
                job.message = error or "Pipeline failed."
            elif status == "CANCELLED" and job.status != "CANCELLED":
                job.status = "CANCELLED"
                job.error = error
                job.message = error or "Cancelled."
            # On COMPLETED the status was already set above.

            # Disarm the hard-timeout timer if it is still pending.
            if job._timeout_timer is not None:
                job._timeout_timer.cancel()
                job._timeout_timer = None

        with self._lock:
            self._state = "COOLDOWN"
            self._cooldown_until = time.time() + self._cooldown_seconds
            if self._current_job_id == job.id:
                self._current_job_id = None

    def _on_timeout(self, job: Job) -> None:
        """Called by the threading.Timer when MAX_RUN_SECONDS has elapsed."""
        minutes = self._max_run_seconds // 60
        # Unblock any waiting confirmation prompt so the worker stops blocking.
        job.confirmation_store.cancel()
        self._finish(
            job,
            status="FAILED",
            error=f"Run exceeded the {minutes}-minute time limit.",
        )


# Process-global singleton.  All FastAPI routes use this.
manager = JobManager()
