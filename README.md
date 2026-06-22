# OSINT Risk Assessment Engine

Multi-agent system for autonomous, OSINT-based digital risk assessment.
From a handful of identifiers (one email is enough), the engine gathers
breach and exposure intelligence, pivots on what it discovers, builds a
knowledge graph of everything an attacker could already learn about you,
and computes a single **propagated risk score** for you as an individual.

The project ships in two forms:

- a **CLI** (`main.py`) for single or batch assessments, plus a post-run
  **adviser** chatbot (`adviser.py`); and
- a **web frontend** (FastAPI, in `web/`) that runs the same pipeline,
  asks you to confirm any newly-discovered identifiers, and presents the
  risk score, the interactive graph and an in-browser adviser. It is
  packaged with Docker Compose for deployment.

## Pipeline

The assessment is a 5-node [LangGraph](https://github.com/langchain-ai/langgraph)
workflow (`graph.py`), run over the identifiers you supply:

```
START
  │
  ▼
┌──────────────┐   ┌────────────────┐   ┌───────────────────┐
│ tool_runner  │──►│ graph_updater  │──►│ pivot_researcher  │
│ (OSINT tools)│   │ (graph mutate) │   │ (LLM tool loop)   │
└──────────────┘   └────────────────┘   └─────────┬─────────┘
                                                   │
                          ┌────────────────────────┘
                          ▼
                 ┌──────────────────┐   ┌──────────────┐
                 │ finding_analyst  │──►│ risk_scorer  │──► END
                 │ (LLM, typed)     │   │ (propagation)│
                 └──────────────────┘   └──────────────┘
```

| Node | Role | LLM |
|---|---|---|
| **tool_runner** | Runs every OSINT tool once per supplied identifier (HIBP, Maigret, Holehe, GHunt). | – |
| **graph_updater** | Turns each tool's raw output into graph mutations via the adapter registry. | – |
| **pivot_researcher** | Reasons over the initial results and makes follow-up tool calls (GitHub, secondary lookups, web search). Whitelists secondary identities to keep pivot depth ≤ 1. | `ANALYST_MODEL` |
| **finding_analyst** | Reads all tool output (initial + pivots) and classifies it into typed `FINDING` nodes (structured output). | `ANALYST_MODEL` |
| **risk_scorer** | Computes propagated risk over the graph and extracts the critical attack paths. | – |

The pipeline is **Gemini-backed** via `langchain_google_genai`. Only the two
LLM nodes and the adviser call a model; everything else is deterministic.

## Quick start

### Option A — Docker (recommended for the web frontend)

The web app needs PhoneInfoga running alongside it, so it ships as a
two-service Compose stack (`app` + `phoneinfoga`).

```bash
# 1. Configure API keys
cp .env.example .env          # fill in GOOGLE_API_KEY (required), HIBP_API_KEY, etc.

# 2. Authenticate GHunt once on the host (creds are bind-mounted into the app)
ghunt login                   # writes ~/.malfrats/ghunt/creds.m

# 3. Build and start
docker compose up --build     # foreground
docker compose up -d          # detached

# 4. Open the frontend
#    http://localhost:8000
```

The `app` container reaches PhoneInfoga over the internal network at
`http://phoneinfoga:5000/api` (set automatically). Per-job artifacts are
written to `./runs/` on the host so you can inspect runs after the fact.
Stop with `docker compose down`.

### Option B — Local install (CLI)

```bash
# 1. System dependencies
sudo apt update && sudo apt install -y gcc python3-dev pipx pkg-config libcairo2-dev
pipx ensurepath

# 2. PhoneInfoga binary (optional — only needed for phone lookups)
#    Download from https://github.com/sundowndev/phoneinfoga/releases,
#    extract the binary, then: phoneinfoga serve

# 3. Python environment
python3 -m venv .venv
source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt

# 4. CLI OSINT tools
pipx install maigret ghunt
ghunt login                   # one-time Google auth for GHunt

# 5. API keys
cp .env.example .env          # fill in GOOGLE_API_KEY (required)

# 6. Run an assessment (single email — backward compatible)
python main.py user@example.com
python main.py user@example.com --verbose      # progress output
python main.py user@example.com --auto-yes     # auto-accept pivot prompts

# Multiple identifiers (any kind, all flags repeatable)
python main.py --email a@x.com --email b@x.com \
               --username alice --username alice_dev \
               --phone +34600000000 \
               --name "Alice Example"

# Bulk inputs from .txt files (one value per line, '#' starts a comment)
python main.py --emails-file emails.txt --usernames-file users.txt

# 7. (Optional) Chat with the post-run cybersecurity adviser
python adviser.py
```

### Inputs

All identifier flags are optional and can be combined freely.

| Flag | Repeatable | Bulk-file variant | Description |
|---|---|---|---|
| positional `EMAIL` | – | – | Primary email (single-email shortcut). |
| `--email ADDR` | yes | `--emails-file PATH` | Each email runs HIBP, Holehe and GHunt once. |
| `--username HANDLE` / `-u` | yes | `--usernames-file PATH` | Each username runs Maigret once. |
| `--phone NUMBER` | yes | `--phones-file PATH` | Looked up via PhoneInfoga during the pivot stage; stored as PHONE nodes. |
| `--name "Full Name"` | – | – | Attached to the PERSON node `name` attribute. |

If no username is supplied, the local part of the primary email is used.
At least one email is always required. The first email becomes the
canonical `person:{email}` graph node id; all other emails and usernames
attach to that same PERSON node, so multi-identifier runs still produce a
single, consolidated graph.

### Pivot identity confirmation

During the pivot stage the LLM may surface secondary emails or usernames
(e.g. commit-author emails from GitHub). Before any of those identifiers
enter the knowledge graph, the engine pauses and asks for confirmation.

On the **CLI** this is a stdin prompt:

```
[?] Pivot discovered a new email: 'someone@example.com' (source: GitHub→commit:Repo)
    Does this email belong to you? [y/N]:
```

On the **web frontend** the same question appears as a modal dialog with a
30-second timer (treated as a Yes on timeout).

Declining strips the identifier from the pivot result so it never reaches
the adapter, the graph or the finding analyst. Use `--auto-yes` / `-y` to
accept every CLI prompt automatically — this is **required** for
`--only-graph` automation (cached reruns will otherwise hang if a pivot
result triggers a prompt). Decisions are saved to
`last_identity_confirmations.json` in the run's debug output for the adviser.

## OSINT tools

`tools.py` wraps every collector as a LangChain tool. The first four run on
every identifier; the rest are called conditionally by the pivot researcher.

| Tool | Source | Notes |
|---|---|---|
| `check_haveibeenpwned(email)` | HIBP v3 API | Breaches + pastes. Needs `HIBP_API_KEY`; rate-limited. |
| `search_username_maigret(username)` | `maigret` CLI | 3000+ sites, with enrichment. |
| `check_email_holehe(email)` | Holehe | Account-registration check across 120+ platforms. |
| `check_google_account_ghunt(email)` | GHunt | Google account OSINT; requires prior `ghunt login`. |
| `check_github_account(username)` | GitHub REST API | Profile, repos, tech stack, commit-author emails. `GITHUB_TOKEN` raises the rate limit 60 → 5000 req/h. |
| `lookup_phone(number)` | PhoneInfoga REST API | Phone metadata; URL from `PHONEINFOGA_URL`. |
| `web_search(query, count)` | Brave Search API | Dork-style search (`site:`, `filetype:`, `intitle:`, …). Needs `BRAVE_API_KEY`. Hits are **leads, not graph nodes** — the finding analyst reads them as context. |

Each tool has a matching adapter in `adapters/` that converts its output
into graph mutations (nodes + edges). Missing optional keys degrade
gracefully: the tool reports an error and the pipeline continues.

## Risk graph & scoring

The knowledge graph (`osint_risk_graph.py`) is a NetworkX `DiGraph`. Nodes
are typed (`PERSON`, `EMAIL`, `USERNAME`, `PASSWORD`, `BREACH`,
`SOCIAL_ACCOUNT`, `PHONE`, `FINDING`, `DOMAIN`, …) and carry a `base_risk`
in `[0, 1]`; edges are typed (`CONTROLS`, `LEAKED_IN`, `REUSES`, `EXPOSES`,
…) and carry a `confidence` and a `risk_weight`.

**Propagation** (`calculate_propagated_risk`) is a fixed-point iteration. For
each node `v`, risk flowing in from a predecessor `u` is
`c_u = decay · risk(u) · confidence(u→v) · risk_weight(u→v)`, combined as a
probabilistic OR:

```
risk(v) = 1 − (1 − base_risk(v)) · ∏_u (1 − c_u)
```

Iteration stops when the largest per-node change drops below `epsilon`. The
PERSON node's converged score is the headline **propagated risk** (0–1),
displayed as a 0–10 / percentage value with a band: Critical ≥ 0.75,
High ≥ 0.50, Moderate ≥ 0.25, otherwise Low. `get_critical_attack_paths`
returns the most probable seed → PERSON paths (edge cost
`−log(confidence · risk_weight)`).

Default scorer config (`agents.py`): `decay_factor=0.6`, `epsilon=1e-4`,
`max_iterations=100`, `k_paths=3`, seed node types `PASSWORD / BREACH /
FINDING` above a `0.7` base-risk threshold.

**Visualization** (`visualize.py`) renders the graph as an interactive
PyVis HTML page (and a static matplotlib PNG). Node **colour encodes
provenance** — the tool that first discovered the node (user input, HIBP,
Holehe, Maigret, GHunt, GitHub, web search, PhoneInfoga, or LLM inference) —
and node size reflects its propagated risk.

## Web frontend

`web/app.py` is a FastAPI app serving a single-page UI (`web/templates/`,
`web/static/`). State is fully in-process in a `JobManager` singleton
(`web/jobs.py`), so **run it with a single uvicorn worker**. Only one
assessment runs at a time; a finished job enters a short cooldown before the
next submission is accepted.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/system` | System state (IDLE / BUSY / COOLDOWN). |
| `POST` | `/api/jobs` | Submit a new assessment → `job_id`. |
| `GET` | `/api/jobs/{id}` | Poll status: state, message, pending confirmation, graph URL, risk summary. |
| `POST` | `/api/jobs/{id}/confirm` | Resolve the current identity-confirmation prompt. |
| `POST` | `/api/jobs/{id}/cancel` | Cancel a running job. |
| `GET` | `/api/jobs/{id}/graph.html` | The interactive PyVis graph. |
| `GET` | `/api/jobs/{id}/adviser` | Adviser chat history (initial assessment + turns). |
| `POST` | `/api/jobs/{id}/adviser` | Ask the adviser a follow-up question. |
| `GET` | `/` | Single-page frontend. |

The browser walks the user through: enter identifiers → watch progress →
confirm any discovered identifiers → see the final stage (risk score, graph,
and an interactive adviser). The web adviser (`web/adviser_session.py`)
reuses the `adviser.py` helpers, holds its history in memory, and supports an
**unlimited** number of follow-up questions.

## Adviser (`adviser.py`)

After a run finishes, `python adviser.py` launches a small REPL that loads
the latest graph, risk assessment, findings and identity confirmations as
context and:

1. prints a personalised cybersecurity risk briefing;
2. lets you ask follow-up questions (history kept for the session);
3. saves the conversation to `last_adviser_conversation.json` after every turn.

REPL commands: `/exit`, `/clear` (reset history), `/save` (force save). The
web frontend exposes the same adviser through the endpoints above.

## Configuration

| Variable | Required | Default (`.env.example`) | Description |
|---|---|---|---|
| `GOOGLE_API_KEY` | Yes | – | Google AI Studio API key (the LLM nodes + adviser). |
| `HIBP_API_KEY` | No | – | HaveIBeenPwned API key (tool reports errors if missing). |
| `BRAVE_API_KEY` | No | – | Brave Search API key — enables the `web_search` pivot tool. |
| `GITHUB_TOKEN` | No | – | GitHub PAT (raises rate limit 60 → 5000 req/h). |
| `NUMVERIFY_API_KEY` | No | – | Passed to the PhoneInfoga container to enable its numverify scanner. |
| `PHONEINFOGA_URL` | No | `http://localhost:5000/api` | PhoneInfoga REST endpoint (overridden to the sidecar in Docker). |
| `ANALYST_MODEL` | No | `gemini-pro-latest` | Model for `pivot_researcher`, `finding_analyst` and the adviser. |
| `ADVISER_MODEL` | No | `= ANALYST_MODEL` | Optional override for the adviser only. |
| `MAIN_MODEL` / `INTERMEDIATE_MODEL` | No | `gemini-flash-latest` | Reserved; not on the active path. |

## Project structure

```
.
├── main.py              # CLI entry point: run_assessment(), run_assessment_only_graph()
├── graph.py             # LangGraph StateGraph wiring
├── agents.py            # The 5 pipeline nodes + adapter registry + scorer config
├── state.py             # AgentState + Pydantic output models
├── tools.py             # OSINT tool wrappers
├── osint_risk_graph.py  # NetworkX graph, risk propagation, attack paths
├── visualize.py         # PyVis HTML + matplotlib PNG rendering (provenance colours)
├── adviser.py           # Post-run cybersecurity adviser REPL
├── user_confirmation.py # Identity-confirmation store (stdin variant)
├── config.py            # Env-var loading & validation
├── adapters/            # One module per tool: raw output → graph mutations
├── web/                 # FastAPI frontend
│   ├── app.py           #   HTTP endpoints
│   ├── jobs.py          #   JobManager singleton + Job worker thread
│   ├── adviser_session.py #  In-memory adviser session per job
│   ├── confirmation.py  #   Web identity-confirmation store
│   ├── schemas.py       #   API request/response models
│   ├── validation.py    #   Input validation
│   ├── templates/       #   index.html
│   └── static/          #   app.js, styles.css
├── Dockerfile           # app image (maigret/holehe/ghunt baked in)
├── docker-compose.yml   # app + phoneinfoga services
├── requirements.txt     # Python dependencies
├── .env.example         # Environment template
└── README.md
```

## License

Released under the [MIT License](LICENSE). Developed as a Master's Thesis
project (MCYBERS, Universitat Politècnica de Catalunya).
