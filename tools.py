"""OSINT data-collection tools.

Each tool wraps an external API or CLI utility and returns raw JSON so that
the intermediate analyst agent can reason about the results before the
orchestrator sees them.
"""

from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import tempfile
import time

import requests
from langchain_core.tools import tool

import config
from config import HIBP_API_KEY

# ---------------------------------------------------------------------------
# HaveIBeenPwned (HIBP) v3 API
# Docs: https://haveibeenpwned.com/API/v3
# ---------------------------------------------------------------------------

_HIBP_BASE = "https://haveibeenpwned.com/api/v3"
_HIBP_HEADERS = {
    "hibp-api-key": HIBP_API_KEY or "",
    "user-agent": "OSINT-Risk-Assessment-Engine/1.0",
    "Accept": "application/json",
}


@tool
def check_haveibeenpwned(email: str) -> str:
    """Check if an email has been compromised in known data breaches and
    public paste dumps via the HaveIBeenPwned database.

    The tool queries both the *breachedaccount* and *pasteaccount* endpoints
    to build a complete exposure picture for the target email.

    Args:
        email: The email address to investigate.

    Returns:
        A JSON string with breach details, paste occurrences, and a summary.
    """

    results: dict = {
        "email": email,
        "breaches": [],
        "pastes": [],
        "errors": [],
    }

    # ── Breached accounts ──────────────────────────────────────────────
    try:
        resp = requests.get(
            f"{_HIBP_BASE}/breachedaccount/{email}",
            headers=_HIBP_HEADERS,
            params={"truncateResponse": "false"},
            timeout=15,
        )
        if resp.status_code == 200:
            results["breaches"] = resp.json()
        elif resp.status_code == 404:
            results["breaches"] = []        # no breaches found
        elif resp.status_code == 401:
            results["errors"].append("HIBP API key is invalid or missing.")
        elif resp.status_code == 429:
            results["errors"].append("HIBP rate-limit exceeded — retry later.")
        else:
            results["errors"].append(
                f"HIBP /breachedaccount returned HTTP {resp.status_code}."
            )
    except requests.RequestException as exc:
        results["errors"].append(f"HIBP breaches request failed: {exc}")

    # HIBP enforces ≤1 request per 1 500 ms for non-enterprise keys.
    time.sleep(1.6)

    # ── Paste accounts ─────────────────────────────────────────────────
    try:
        resp = requests.get(
            f"{_HIBP_BASE}/pasteaccount/{email}",
            headers=_HIBP_HEADERS,
            timeout=15,
        )
        if resp.status_code == 200:
            results["pastes"] = resp.json()
        elif resp.status_code == 404:
            results["pastes"] = []          # no pastes found
        elif resp.status_code == 401:
            results["errors"].append("HIBP API key invalid for pastes endpoint.")
        else:
            results["errors"].append(
                f"HIBP /pasteaccount returned HTTP {resp.status_code}."
            )
    except requests.RequestException as exc:
        results["errors"].append(f"HIBP pastes request failed: {exc}")

    # ── Convenience summary ────────────────────────────────────────────
    results["summary"] = {
        "total_breaches": len(results["breaches"]),
        "total_pastes": len(results["pastes"]),
        "has_errors": bool(results["errors"]),
    }

    return json.dumps(results, indent=2, default=str)


# ---------------------------------------------------------------------------
# Maigret — username search across 3 000+ social networks
# Docs: https://maigret.readthedocs.io/
# ---------------------------------------------------------------------------

@tool
def search_username_maigret(username: str) -> str:
    """Search for a username across 3 000+ websites and social networks using
    Maigret.  Returns found profiles with metadata extracted from pages.

    Maigret runs with enrichment enabled so it will parse pages and extract
    additional data (real names, bios, profile pictures, etc.) when possible.

    Args:
        username: The username / handle to search for.

    Returns:
        A JSON string with found accounts, extracted data, and a summary.
    """
    results: dict = {
        "username": username,
        "accounts_found": [],
        "errors": [],
    }

    with tempfile.TemporaryDirectory(prefix="maigret_") as tmpdir:
        cmd = [
            "maigret", username,
            "--timeout", "15",
            "--top-sites", "500",
            "--no-progressbar",
            "--no-color",
            "-J", "simple",
            "--folderoutput", tmpdir,
        ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,
            )

            # Maigret writes a JSON file in the output folder.
            json_files = [
                f for f in os.listdir(tmpdir)
                if f.endswith(".json")
            ]

            if json_files:
                json_path = os.path.join(tmpdir, json_files[0])
                with open(json_path, "r", encoding="utf-8") as fh:
                    data = json.load(fh)

                # data structure from maigret simple JSON:
                # { "username": ..., "sites": { "SiteName": { ... } } }
                if isinstance(data, dict):
                    sites = data.get("sites", data)
                    for site_name, info in sites.items():
                        if isinstance(info, dict):
                            status = info.get("status", "")
                            if status and "claimed" in str(status).lower():
                                results["accounts_found"].append({
                                    "site": site_name,
                                    "url": info.get("url_user", ""),
                                    "status": status,
                                    **{k: v for k, v in info.items()
                                       if k not in ("url_user", "status", "url_main",
                                                     "http_status", "response_time")
                                       and v},
                                })
                elif isinstance(data, list):
                    for item in data:
                        if isinstance(item, dict):
                            results["accounts_found"].append(item)
            else:
                # Fallback: parse stdout for results
                if proc.stdout:
                    results["raw_output"] = proc.stdout[:3000]

            if proc.returncode != 0 and proc.stderr:
                err_text = proc.stderr.strip()
                if err_text:
                    results["errors"].append(
                        f"Maigret exited with code {proc.returncode}: "
                        f"{err_text[:500]}"
                    )

        except FileNotFoundError:
            results["errors"].append(
                "Maigret is not installed. Install with: pip install maigret"
            )
        except subprocess.TimeoutExpired:
            results["errors"].append(
                "Maigret search timed out after 180 seconds."
            )
        except Exception as exc:
            results["errors"].append(f"Maigret search failed: {exc}")

    results["summary"] = {
        "total_accounts_found": len(results["accounts_found"]),
        "has_errors": bool(results["errors"]),
    }

    return json.dumps(results, indent=2, default=str)


# ---------------------------------------------------------------------------
# Holehe — check email registration on 120+ platforms
# Docs: https://github.com/megadose/holehe
# ---------------------------------------------------------------------------

@tool
def check_email_holehe(email: str) -> str:
    """Check if an email address is registered on 120+ online platforms using
    Holehe.  Uses password-recovery and login mechanisms without alerting the
    target.

    Args:
        email: The email address to check.

    Returns:
        A JSON string listing platforms where the email is registered.
    """
    results: dict = {
        "email": email,
        "registered_platforms": [],
        "errors": [],
    }

    try:
        import trio
        import httpx
        from holehe.core import import_submodules, get_functions

        async def _run_holehe():
            out: list[dict] = []
            async with httpx.AsyncClient() as client:
                modules = import_submodules("holehe.modules")
                websites = get_functions(modules)
                for website in websites:
                    try:
                        await website(email, client, out)
                    except Exception:
                        pass  # individual module failures are expected
            return out

        raw_results = trio.run(_run_holehe)

        for item in raw_results:
            if isinstance(item, dict) and item.get("exists"):
                results["registered_platforms"].append({
                    "platform": item.get("name", ""),
                    "exists": True,
                    "recovery_url": item.get("emailrecovery", ""),
                    "phone_recovery": item.get("phoneNumber", ""),
                    "other_info": item.get("others", ""),
                    "rate_limited": item.get("rateLimit", False),
                })

    except ImportError as exc:
        results["errors"].append(
            f"Holehe dependencies missing ({exc}). "
            "Install with: pip install holehe trio httpx"
        )
    except Exception as exc:
        results["errors"].append(f"Holehe check failed: {exc}")

    results["summary"] = {
        "total_registered": len(results["registered_platforms"]),
        "has_errors": bool(results["errors"]),
    }

    return json.dumps(results, indent=2, default=str)


# ---------------------------------------------------------------------------
# GHunt — Google account intelligence
# Docs: https://github.com/mxrch/GHunt
# ---------------------------------------------------------------------------

@tool
def check_google_account_ghunt(email: str) -> str:
    """Gather publicly available information about a Google account using GHunt.
    Extracts GAIA ID, linked services (YouTube, Maps, Drive), profile photos,
    account metadata and more.

    Requires prior authentication via 'ghunt login'.  If not authenticated,
    the tool will return an error gracefully.

    Args:
        email: A Gmail / Google Workspace email address.

    Returns:
        A JSON string with Google account intel or an error message.
    """
    results: dict = {
        "email": email,
        "google_account": {},
        "errors": [],
    }

    cmd = ["ghunt", "email", email]

    with tempfile.TemporaryDirectory(prefix="ghunt_") as tmpdir:
        json_output = os.path.join(tmpdir, "ghunt_result.json")
        cmd_with_json = cmd + ["--json", json_output]

        try:
            proc = subprocess.run(
                cmd_with_json,
                capture_output=True,
                text=True,
                timeout=60,
            )

            # Try to read the JSON output file first
            if os.path.exists(json_output):
                try:
                    with open(json_output, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    results["google_account"] = data
                except (json.JSONDecodeError, IOError):
                    pass

            # Fall back to stdout if no JSON file was produced
            if not results["google_account"]:
                output = proc.stdout.strip()
                if output:
                    try:
                        data = json.loads(output)
                        results["google_account"] = data
                    except json.JSONDecodeError:
                        results["google_account"] = {"raw_output": output[:3000]}

            if proc.returncode != 0:
                err_text = (proc.stderr or "").strip()
                if "credentials" in err_text.lower() or "login" in err_text.lower():
                    results["errors"].append(
                        "GHunt is not authenticated. Run 'ghunt login' first "
                        "to configure OAuth credentials."
                    )
                elif err_text and not results["google_account"]:
                    results["errors"].append(
                        f"GHunt exited with code {proc.returncode}: "
                        f"{err_text[:500]}"
                    )
                elif not results["google_account"]:
                    results["errors"].append(
                        f"GHunt exited with code {proc.returncode} "
                        "and produced no output."
                    )

        except FileNotFoundError:
            results["errors"].append(
                "GHunt is not installed. Install with: pip install ghunt"
            )
        except subprocess.TimeoutExpired:
            results["errors"].append(
                "GHunt lookup timed out after 60 seconds."
            )
        except Exception as exc:
            results["errors"].append(f"GHunt lookup failed: {exc}")

    results["summary"] = {
        "has_data": bool(results["google_account"]),
        "has_errors": bool(results["errors"]),
    }

    return json.dumps(results, indent=2, default=str)


# ---------------------------------------------------------------------------
# GitHub API — pivot tool: profile, repos, and commit-email discovery
# Docs: https://docs.github.com/en/rest
# ---------------------------------------------------------------------------

_GITHUB_BASE = "https://api.github.com"
_NOREPLY_SUFFIX = "@users.noreply.github.com"


@tool
def check_github_account(username: str) -> str:
    """Fetch a GitHub user's public profile, repositories, inferred tech stack,
    and email addresses extracted from commit history.

    This is a *pivot tool*: commit emails frequently reveal the user's real name
    and institutional addresses (university, employer) that are not visible on
    the profile page.  Those secondary emails can then be checked against HIBP.

    Requires a GITHUB_TOKEN env var for best results (5 000 req/h vs 60 req/h
    unauthenticated), but works without one for low-volume investigations.

    Args:
        username: GitHub username / handle to investigate.

    Returns:
        JSON string with profile, repos summary, tech_stack, and
        discovered_emails (list of {email, name, source, confidence}).
    """
    results: dict = {
        "username": username,
        "profile": {},
        "repos": [],
        "tech_stack": {},
        "discovered_emails": [],
        "errors": [],
    }

    headers: dict[str, str] = {
        "Accept": "application/vnd.github.v3+json",
        "User-Agent": "OSINT-Risk-Assessment-Engine/1.0",
    }
    if config.GITHUB_TOKEN:
        headers["Authorization"] = f"token {config.GITHUB_TOKEN}"

    # ── 1. User profile ────────────────────────────────────────────────
    try:
        resp = requests.get(
            f"{_GITHUB_BASE}/users/{username}",
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            p = resp.json()
            results["profile"] = {
                "login":            p.get("login"),
                "name":             p.get("name"),
                "email":            p.get("email"),
                "company":          p.get("company"),
                "blog":             p.get("blog"),
                "location":         p.get("location"),
                "bio":              p.get("bio"),
                "twitter_username": p.get("twitter_username"),
                "public_repos":     p.get("public_repos", 0),
                "followers":        p.get("followers", 0),
                "following":        p.get("following", 0),
                "created_at":       p.get("created_at"),
                "updated_at":       p.get("updated_at"),
            }
            if p.get("email"):
                results["discovered_emails"].append({
                    "email":      p["email"].strip().lower(),
                    "name":       p.get("name") or username,
                    "source":     "github_profile",
                    "confidence": 1.0,
                })
        elif resp.status_code == 404:
            results["errors"].append(f"GitHub user '{username}' not found.")
            return json.dumps(results, indent=2, default=str)
        elif resp.status_code == 403:
            results["errors"].append(
                "GitHub API rate limit exceeded or access forbidden. "
                "Set GITHUB_TOKEN for higher limits."
            )
            return json.dumps(results, indent=2, default=str)
        else:
            results["errors"].append(
                f"GitHub /users/{username} returned HTTP {resp.status_code}."
            )
    except requests.RequestException as exc:
        results["errors"].append(f"GitHub profile request failed: {exc}")
        return json.dumps(results, indent=2, default=str)

    # ── 2. Public repositories ─────────────────────────────────────────
    try:
        resp = requests.get(
            f"{_GITHUB_BASE}/users/{username}/repos",
            headers=headers,
            params={"sort": "updated", "per_page": 10, "type": "owner"},
            timeout=15,
        )
        if resp.status_code == 200:
            for repo in resp.json():
                if not isinstance(repo, dict):
                    continue
                lang = repo.get("language")
                if lang:
                    results["tech_stack"][lang] = results["tech_stack"].get(lang, 0) + 1
                results["repos"].append({
                    "name":        repo.get("name"),
                    "language":    lang,
                    "topics":      repo.get("topics", []),
                    "description": repo.get("description"),
                    "fork":        repo.get("fork", False),
                    "stars":       repo.get("stargazers_count", 0),
                    "updated_at":  repo.get("updated_at"),
                })
    except requests.RequestException as exc:
        results["errors"].append(f"GitHub repos request failed: {exc}")

    # ── 3. Commit author emails ────────────────────────────────────────
    seen_emails: set[str] = {
        e["email"] for e in results["discovered_emails"]
    }

    for repo in results["repos"][:5]:
        repo_name = repo.get("name")
        if not repo_name or repo.get("fork"):
            continue
        try:
            resp = requests.get(
                f"{_GITHUB_BASE}/repos/{username}/{repo_name}/commits",
                headers=headers,
                params={"per_page": 5},
                timeout=15,
            )
            if resp.status_code == 200:
                for commit in resp.json():
                    if not isinstance(commit, dict):
                        continue
                    author = commit.get("commit", {}).get("author", {})
                    email = (author.get("email") or "").strip().lower()
                    name = (author.get("name") or "").strip()
                    if (
                        email
                        and "@" in email
                        and not email.endswith(_NOREPLY_SUFFIX)
                        and email not in seen_emails
                    ):
                        seen_emails.add(email)
                        results["discovered_emails"].append({
                            "email":      email,
                            "name":       name,
                            "source":     f"commit:{repo_name}",
                            "confidence": 0.85,
                        })
            time.sleep(0.5)  # stay well under the unauthenticated 60 req/h limit
        except requests.RequestException as exc:
            results["errors"].append(
                f"GitHub commits request failed for {repo_name}: {exc}"
            )

    results["summary"] = {
        "has_profile":             bool(results["profile"]),
        "total_repos":             len(results["repos"]),
        "total_emails_discovered": len(results["discovered_emails"]),
        "tech_stack":              results["tech_stack"],
        "has_errors":              bool(results["errors"]),
    }

    return json.dumps(results, indent=2, default=str)


# ---------------------------------------------------------------------------
# Brave Web Search — generic open-web pivot tool
# Docs: https://api.search.brave.com/app/documentation/web-search/get-started
# ---------------------------------------------------------------------------

_BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


@tool
def web_search(query: str, count: int = 10) -> str:
    """Search the open web for OSINT leads using the Brave Search API.

    This is a *pivot tool*: results are LEADS (URLs, titles, snippets) — NOT
    direct graph nodes.  The downstream finding_analyst reads them and may
    create FINDING nodes for the most relevant ones.

    Compose Google-style dork queries to maximise precision.  Useful patterns
    for an OSINT target investigation include:

      * Full-name personal pages and CVs:
            "Alice Example" site:linkedin.com
            "Alice Example" site:researchgate.net
            "Alice Example" "Example University" OR "students"
      * Email or phone lookups in pastes / leaks / documents:
            "alice@example.com" filetype:pdf
            "+34600000000" -site:phone-numbers.com
      * Username on platforms not covered by Maigret:
            "alicedev" (site:gitlab.com OR site:huggingface.co)
            intext:"alicedev" site:medium.com
      * Academic / institutional footprint:
            "Alice Example" filetype:pdf site:example.edu
            intitle:"Alice Example" "thesis" OR "tesis"

    Args:
        query:
            The search query.  Use Brave/Google operators (``site:``,
            ``intitle:``, ``inurl:``, ``filetype:``, ``"phrase"``, ``OR``,
            ``-exclude``) for high-precision dorking.
        count:
            Number of results to retrieve (1–20; default 10).

    Returns:
        JSON string with ``query``, ``result_count`` and a ``results`` list
        of {title, url, description, age, domain}.
    """
    if not config.BRAVE_API_KEY:
        return json.dumps({
            "error": "BRAVE_API_KEY not set in .env — web_search disabled.",
            "query": query,
        })

    safe_count = max(1, min(int(count or 10), 20))
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
        "X-Subscription-Token": config.BRAVE_API_KEY,
    }
    params = {
        "q": query,
        "count": safe_count,
        "result_filter": "web",
        "safesearch": "off",
    }

    try:
        resp = requests.get(_BRAVE_SEARCH_URL, headers=headers, params=params, timeout=20)
    except requests.RequestException as exc:
        return json.dumps({
            "error": f"Brave Search network error: {exc}",
            "query": query,
        })

    if resp.status_code == 401:
        return json.dumps({
            "error": "Brave Search rejected the API key (HTTP 401).",
            "query": query,
        })
    if resp.status_code == 429:
        return json.dumps({
            "error": "Brave Search rate limit hit (HTTP 429).",
            "query": query,
        })
    if resp.status_code != 200:
        return json.dumps({
            "error": f"Brave Search HTTP {resp.status_code}",
            "body":  resp.text[:500],
            "query": query,
        })

    try:
        payload = resp.json()
    except ValueError as exc:
        return json.dumps({
            "error": f"Brave Search returned non-JSON: {exc}",
            "query": query,
        })

    raw_results = payload.get("web", {}).get("results", []) or []
    cleaned: list[dict] = []
    for r in raw_results:
        meta = r.get("meta_url") or {}
        cleaned.append({
            "title":       (r.get("title") or "").strip(),
            "url":         (r.get("url") or "").strip(),
            "description": (r.get("description") or "").strip(),
            "age":         (r.get("age") or "").strip(),
            "domain":      (meta.get("hostname") or "").strip() if isinstance(meta, dict) else "",
        })

    return json.dumps({
        "query":        query,
        "result_count": len(cleaned),
        "results":      cleaned,
    }, indent=2, default=str)


# ---------------------------------------------------------------------------
# PhoneInfoga — phone-number OSINT enrichment
# Docs: https://github.com/sundowndev/phoneinfoga
# Requires a running server (`phoneinfoga serve`) at config.PHONEINFOGA_URL.
# ---------------------------------------------------------------------------

# Scanners whose output we deliberately skip:
#   - googlesearch: only generates dork URLs, redundant with our web_search tool
#   - googlecse:    Google Custom Search of footprints; web_search already covers this
#   - ovh:          limited to French numbers; almost never relevant
_PHONEINFOGA_SKIP_SCANNERS: set[str] = {"googlesearch", "googlecse", "ovh"}


def _phoneinfoga_normalize(number: str) -> str:
    """Strip ``+``, spaces, dashes and parentheses — PhoneInfoga's REST API
    rejects any "special chars" and wants the E.164 digits only.
    """
    return "".join(ch for ch in str(number or "") if ch.isdigit())


@tool
def lookup_phone(number: str) -> str:
    """OSINT lookup on a phone number via the PhoneInfoga REST API.

    Aggregates output from every scanner installed on the local PhoneInfoga
    server (except those that duplicate our web_search tool).  Typical fields
    returned:
      - validation: ``{valid, e164, international, local, carrier, country, countryCode}``
      - scanners.local: libphonenumber-based parsing (always available, offline)
      - scanners.numverify: ``{line_type, location, carrier, …}`` if the server has
        ``NUMVERIFY_API_KEY`` configured

    Args:
        number:
            Phone number to look up.  Any common format works (E.164,
            international with spaces, local).  Example: ``"+34600000000"``.

    Returns:
        JSON string with ``{number, validation, scanners, errors}``.  If the
        server is unreachable, returns a structured error and the pipeline
        continues without phone enrichment.
    """
    base = config.PHONEINFOGA_URL.rstrip("/")
    api_number = _phoneinfoga_normalize(number)
    out: dict = {
        "number":         number,           # preserve original (caller-supplied) form
        "api_number":     api_number,       # digits-only form actually sent to PhoneInfoga
        "validation":     {},
        "scanners":       {},
        "errors":         [],
    }

    if not api_number:
        out["errors"].append("empty phone number after normalisation")
        return json.dumps(out, indent=2, default=str)

    # 1) Validate via /v2/numbers — also gives us carrier, country, e164, etc.
    try:
        resp = requests.post(
            f"{base}/v2/numbers",
            json={"number": api_number},
            timeout=15,
        )
    except requests.RequestException as exc:
        out["errors"].append(
            f"PhoneInfoga unreachable at {base}: {exc}. "
            f"Start the server with `phoneinfoga serve`."
        )
        return json.dumps(out, indent=2, default=str)

    if resp.status_code == 200:
        try:
            out["validation"] = resp.json()
        except ValueError:
            out["errors"].append("validate response was not JSON")
    else:
        out["errors"].append(
            f"validate HTTP {resp.status_code}: {resp.text[:200]}"
        )
        # If the number itself is invalid there is no point in running scanners.
        if resp.status_code in (400, 422):
            return json.dumps(out, indent=2, default=str)

    # 2) Discover available scanners.
    scanners: list[str] = []
    try:
        resp = requests.get(f"{base}/v2/scanners", timeout=15)
        if resp.status_code == 200:
            for s in (resp.json().get("scanners") or []):
                name = s.get("name")
                if name and name not in _PHONEINFOGA_SKIP_SCANNERS:
                    scanners.append(name)
        else:
            out["errors"].append(
                f"list scanners HTTP {resp.status_code}: {resp.text[:200]}"
            )
    except requests.RequestException as exc:
        out["errors"].append(f"list scanners failed: {exc}")

    # 3) Run each scanner.  Each call is independent; one failing does not
    #    abort the others.
    for name in scanners:
        try:
            resp = requests.post(
                f"{base}/v2/scanners/{name}/run",
                json={"number": api_number, "options": {}},
                timeout=30,
            )
        except requests.RequestException as exc:
            out["errors"].append(f"scanner {name} network error: {exc}")
            continue

        if resp.status_code == 200:
            try:
                out["scanners"][name] = resp.json().get("result")
            except ValueError:
                out["errors"].append(f"scanner {name} returned non-JSON")
        else:
            out["errors"].append(
                f"scanner {name} HTTP {resp.status_code}: {resp.text[:200]}"
            )

    return json.dumps(out, indent=2, default=str)
