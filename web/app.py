"""FastAPI application for the OSINT web frontend.

Endpoints (JSON unless noted):

  GET  /api/system                          system-wide state (IDLE/BUSY/COOLDOWN)
  POST /api/jobs                            submit a new assessment
  GET  /api/jobs/{job_id}                   poll job status
  POST /api/jobs/{job_id}/confirm           resolve the current identity prompt
  POST /api/jobs/{job_id}/cancel            cancel a running job
  GET  /api/jobs/{job_id}/graph.html        (text/html) interactive graph
  GET  /api/jobs/{job_id}/adviser           adviser chat history
  POST /api/jobs/{job_id}/adviser           ask the adviser a question (cap=2)

This module deliberately keeps zero global mutable state of its own — all
state lives in ``web.jobs.manager``.  Run with:

    uvicorn web.app:app --host 127.0.0.1 --port 8000

IMPORTANT: run with a single uvicorn worker (default).  The JobManager is
in-process state; multiple workers would each have their own copy and break
the single-job-at-a-time guarantee.
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from web import schemas
from web.adviser_session import AdviserSession
from web.jobs import Job, manager
from web.validation import (
    ValidationError,
    validate_emails,
    validate_name,
    validate_phones,
    validate_usernames,
)


app = FastAPI(title="OSINT Risk Assessment", version="0.1.0")

_WEB_DIR = os.path.dirname(__file__)
templates = Jinja2Templates(directory=os.path.join(_WEB_DIR, "templates"))
app.mount(
    "/static",
    StaticFiles(directory=os.path.join(_WEB_DIR, "static")),
    name="static",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_job(job_id: str) -> Job:
    job = manager.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return job


def _risk_band(score: float) -> str:
    if score >= 0.75:
        return "Critical"
    if score >= 0.50:
        return "High"
    if score >= 0.25:
        return "Moderate"
    return "Low"


def _extract_risk_summary(result: dict | None) -> schemas.RiskSummary | None:
    """Build a RiskSummary from the pipeline result.

    Returns None if the result is missing, the target PERSON node was not
    identified, or the propagated_risks entry is malformed.
    """
    if not isinstance(result, dict):
        return None
    assessment = result.get("risk_assessment")
    if not isinstance(assessment, dict):
        return None
    target = assessment.get("target_person_node")
    propagated = assessment.get("propagated_risks")
    if not target or not isinstance(propagated, dict):
        return None
    entry = propagated.get(target)
    if not isinstance(entry, dict):
        return None
    try:
        score = float(entry.get("propagated_risk", 0.0) or 0.0)
    except (TypeError, ValueError):
        return None

    contributors_raw = entry.get("top_contributors") or []
    contributors: list[schemas.RiskContributor] = []
    for item in contributors_raw[:5]:
        # Each item is a [node_id, contribution] pair in the stored format.
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                contributors.append(
                    schemas.RiskContributor(
                        node_id=str(item[0]),
                        contribution=float(item[1] or 0.0),
                    )
                )
            except (TypeError, ValueError):
                continue

    return schemas.RiskSummary(
        score=score,
        band=_risk_band(score),
        target_node_id=str(target),
        top_contributors=contributors,
    )


def _serialize_status(job: Job) -> schemas.JobStatus:
    pending_obj: schemas.PendingConfirmation | None = None
    pending = job.confirmation_store.get_pending()
    if pending is not None:
        pending_obj = schemas.PendingConfirmation(
            kind=pending.kind, value=pending.value, source=pending.source,
        )

    # Reflect the pending state in the status field too, so the frontend
    # has a single field to poll.
    status = job.status
    if pending_obj is not None and status == "RUNNING":
        status = "AWAITING_CONFIRMATION"

    adviser = job.adviser
    questions_used = adviser._questions_used if adviser is not None else 0

    risk = _extract_risk_summary(job._result) if job.status == "COMPLETED" else None

    graph_url = (
        f"/api/jobs/{job.id}/graph.html"
        if job.status == "COMPLETED" and os.path.exists(job.graph_html_path)
        else None
    )

    return schemas.JobStatus(
        job_id=job.id,
        status=status,
        message=job.message,
        pending_confirmation=pending_obj,
        graph_url=graph_url,
        risk=risk,
        adviser_questions_used=questions_used,
        error=job.error,
    )


# ---------------------------------------------------------------------------
# System
# ---------------------------------------------------------------------------

@app.get("/api/system", response_model=schemas.SystemStatus)
def system_status() -> schemas.SystemStatus:
    return schemas.SystemStatus(**manager.system_status())


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

@app.post("/api/jobs", response_model=schemas.SubmitResponse)
def submit_job(req: schemas.SubmitRequest) -> schemas.SubmitResponse:
    try:
        emails = validate_emails(req.emails)
        usernames = validate_usernames(req.usernames)
        phones = validate_phones(req.phones)
        full_name = validate_name(req.name)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if not usernames:
        usernames = [emails[0].split("@", 1)[0]]

    job, reason = manager.try_start(
        emails=emails,
        usernames=usernames,
        phones=phones,
        full_name=full_name,
    )
    if job is None:
        raise HTTPException(status_code=429, detail=reason)
    return schemas.SubmitResponse(job_id=job.id)


@app.get("/api/jobs/{job_id}", response_model=schemas.JobStatus)
def job_status(job_id: str) -> schemas.JobStatus:
    return _serialize_status(_require_job(job_id))


@app.post("/api/jobs/{job_id}/confirm", response_model=schemas.JobStatus)
def confirm_identity(job_id: str, req: schemas.ConfirmRequest) -> schemas.JobStatus:
    job = _require_job(job_id)
    if not job.confirmation_store.resolve(req.kind, req.value, req.accept):
        raise HTTPException(
            status_code=409,
            detail=(
                "No pending confirmation matches this (kind, value).  Re-poll "
                "/api/jobs/{id} to get the current pending question."
            ),
        )
    return _serialize_status(job)


@app.post("/api/jobs/{job_id}/cancel", response_model=schemas.JobStatus)
def cancel_job(job_id: str) -> schemas.JobStatus:
    job = _require_job(job_id)
    manager.cancel(job_id)
    return _serialize_status(job)


@app.get("/api/jobs/{job_id}/graph.html")
def get_graph(job_id: str) -> FileResponse:
    job = _require_job(job_id)
    if job.status != "COMPLETED":
        raise HTTPException(
            status_code=409,
            detail=f"Graph not available yet (job status: {job.status}).",
        )
    if not os.path.exists(job.graph_html_path):
        raise HTTPException(status_code=404, detail="Graph file missing on disk.")
    return FileResponse(job.graph_html_path, media_type="text/html")


# ---------------------------------------------------------------------------
# Adviser
# ---------------------------------------------------------------------------

def _ensure_adviser(job: Job) -> AdviserSession:
    if job.status != "COMPLETED":
        raise HTTPException(
            status_code=409,
            detail=f"Adviser not available yet (job status: {job.status}).",
        )
    if job.adviser is None:
        # First call: create the session (this runs an LLM call to produce
        # the initial assessment).  Subsequent calls reuse the session.
        with job._lock:
            if job.adviser is None:
                job.adviser = AdviserSession(debug_dir=job.output_dir)
    return job.adviser


@app.get("/api/jobs/{job_id}/adviser", response_model=schemas.AdviserResponse)
def adviser_history(job_id: str) -> schemas.AdviserResponse:
    job = _require_job(job_id)
    session = _ensure_adviser(job)
    snap = session.snapshot()
    return schemas.AdviserResponse(
        history=[schemas.AdviserTurn(**t) for t in snap["history"]],
        questions_used=snap["questions_used"],
    )


@app.post("/api/jobs/{job_id}/adviser", response_model=schemas.AdviserResponse)
def adviser_ask(job_id: str, req: schemas.AdviserAskRequest) -> schemas.AdviserResponse:
    job = _require_job(job_id)
    session = _ensure_adviser(job)
    try:
        session.ask(req.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=502, detail=f"Adviser LLM error: {exc}")
    snap = session.snapshot()
    return schemas.AdviserResponse(
        history=[schemas.AdviserTurn(**t) for t in snap["history"]],
        questions_used=snap["questions_used"],
    )


# ---------------------------------------------------------------------------
# Root
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html")


@app.get("/api")
def api_index() -> JSONResponse:
    return JSONResponse(
        {
            "service": "OSINT Risk Assessment",
            "endpoints": [
                "GET  /api/system",
                "POST /api/jobs",
                "GET  /api/jobs/{id}",
                "POST /api/jobs/{id}/confirm",
                "POST /api/jobs/{id}/cancel",
                "GET  /api/jobs/{id}/graph.html",
                "GET  /api/jobs/{id}/adviser",
                "POST /api/jobs/{id}/adviser",
            ],
        }
    )
