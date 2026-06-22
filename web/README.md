# Web frontend — running locally without Docker

This document covers how to run the FastAPI web frontend during development,
i.e. **without** the Docker stack at the project root. For the Docker-based
deployment (single command, isolated environment, what the tutor will use on
the uni server) see the `Dockerfile` and `docker-compose.yml` at the repo
root instead.

## What this serves

A single-page browser UI in front of the existing OSINT pipeline:

- `GET  /`                              → the page itself (`web/templates/index.html`)
- `GET  /api/system`                    → IDLE / BUSY / COOLDOWN state of the server
- `POST /api/jobs`                      → submit a new assessment
- `GET  /api/jobs/{id}`                 → poll job status (and any pending identity prompt)
- `POST /api/jobs/{id}/confirm`         → answer an identity confirmation
- `POST /api/jobs/{id}/cancel`          → cancel a running job
- `GET  /api/jobs/{id}/graph.html`      → the interactive PyVis graph
- `GET  / POST /api/jobs/{id}/adviser`  → adviser chat (capped at 2 user questions)

The server keeps **in-process state** (the job manager, the cooldown timer,
the pending-confirmation events). This is why uvicorn must run with a
**single worker** — multiple workers would each get their own copy of that
state and break the single-job-at-a-time guarantee.

## Prerequisites

These are the same as for the CLI version of the project — the web layer
just exposes the same pipeline over HTTP.

1. **Python 3.10+** and a venv with the project dependencies installed
   (see `install.sh` at the repo root).
2. **The OSINT CLIs** that the pipeline shells out to. Installed via
   pipx / pip in `install.sh`:
   - `maigret`, `holehe` (pip, inside the venv)
   - `ghunt` (pipx — and you must run `ghunt login` once so it stores
     credentials at `~/.malfrats/ghunt/creds.m`; see `ghunt.md`)
3. **PhoneInfoga** running as a separate process. Download the binary
   from the GitHub releases page and start it in another terminal:
   ```bash
   ./phoneinfoga serve
   ```
   It listens on `http://localhost:5000/api` by default, which is what
   `.env` already points to via `PHONEINFOGA_URL`. See `phoneinfoga.md`.
4. **`.env` at the repo root** with the API keys (`GOOGLE_API_KEY`,
   `HIBP_API_KEY`, `BRAVE_API_KEY`, `NUMVERIFY_API_KEY`).

## Starting the server

From the **repo root** (not from `web/`), with the venv active:

```bash
uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload
```

- `--reload` watches for file changes and restarts the server on every
  save. Convenient for editing templates / static / Python, **but** it
  also wipes the in-memory job state on every reload, so don't use it
  while testing a running assessment.
- For a closer-to-production run, drop `--reload`:
  ```bash
  uvicorn web.app:app --host 127.0.0.1 --port 8000
  ```
- Bind to `0.0.0.0` instead of `127.0.0.1` if you want other machines on
  the LAN to reach it (only do this on a trusted network — there is no
  auth in front of the API).

Then open `http://127.0.0.1:8000/` in a browser.

Logs come out on stdout. Per-job debug artifacts land in
`runs/<job_id>/debug_output/`.

## Smoke test (no browser)

```bash
# 1. Server status
curl -s http://127.0.0.1:8000/api/system

# 2. Submit a job
curl -s -X POST http://127.0.0.1:8000/api/jobs \
     -H 'Content-Type: application/json' \
     -d '{"emails":["alice@example.com"]}'

# 3. Poll its status (replace <id> with the job_id returned above)
curl -s http://127.0.0.1:8000/api/jobs/<id>
```

## Layout

```
web/
├── app.py                FastAPI app + endpoints
├── adviser_session.py    In-memory adviser chat session (2-question cap)
├── confirmation.py       WebIdentityConfirmationStore — blocks the pipeline
│                         thread on a threading.Event until the user answers
│                         (30 s auto-yes timeout)
├── jobs.py               JobManager + state machine (IDLE/BUSY/COOLDOWN),
│                         per-run filesystem isolation in runs/<job_id>/,
│                         15-min hard timeout per run, 60 s cooldown
├── schemas.py            Pydantic request/response models
├── validation.py         Input whitelists for emails/usernames/phones/name
├── templates/index.html  Single-page UI (Pico.css + vanilla JS)
└── static/
    ├── app.js            Client-side state machine + polling
    └── styles.css        Minimal overrides on top of Pico
```

## Common gotchas

- **`uvicorn: command not found`** — the venv isn't active, or `fastapi`
  / `uvicorn[standard]` aren't installed. Re-run `pip install -r
  requirements.txt`.
- **`AWAITING_CONFIRMATION` never resolves** — the browser is closed
  or the modal was missed; the server auto-accepts after 30 s, then the
  job continues. You can also POST to `/api/jobs/{id}/confirm` manually.
- **System status stuck on `BUSY` after a crash** — the in-process job
  state is lost on restart. Just restart uvicorn; the state machine
  resets to `IDLE`.
- **Graph or adviser endpoints return 409** — they only become
  available after the job reaches `COMPLETED`.
