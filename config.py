"""Configuration module for the OSINT Risk Assessment Engine."""

import os
import sys
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
GOOGLE_API_KEY: str | None = os.getenv("GOOGLE_API_KEY")
HIBP_API_KEY: str | None = os.getenv("HIBP_API_KEY")

# GitHub Personal Access Token (optional — increases API rate limit from 60→5000 req/h)
GITHUB_TOKEN: str | None = os.getenv("GITHUB_TOKEN")

# Brave Search API key (used by the web_search pivot tool).  Optional: the tool
# reports an error if missing and the pipeline continues without web search.
BRAVE_API_KEY: str | None = os.getenv("BRAVE_API_KEY")

# PhoneInfoga REST server base URL (used by the lookup_phone tool).
# Run locally with: `phoneinfoga serve` (default http://localhost:5000/api).
# If unreachable, the tool returns a structured error and the pipeline
# continues without phone enrichment.
PHONEINFOGA_URL: str = os.getenv("PHONEINFOGA_URL", "http://localhost:5000/api")

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MAIN_MODEL: str = os.getenv("MAIN_MODEL", "gemini-2.0-flash")
INTERMEDIATE_MODEL: str = os.getenv("INTERMEDIATE_MODEL", "gemini-2.0-flash")

# Model used by the finding_analyst LLM node for structured classification.
# The analyst must follow detailed schema instructions (e.g. citing concrete
# graph node IDs for redundancy scoring), so we default to a stronger model
# than the rest of the pipeline.  Override via ANALYST_MODEL env var.
ANALYST_MODEL: str = os.getenv("ANALYST_MODEL", "gemini-3.1-pro-preview")


def validate_config() -> None:
    """Raise early if required environment variables are missing.

    GOOGLE_API_KEY is required — the finding_analyst node calls the Gemini API.
    HIBP_API_KEY is optional: the HIBP tool will report an error if missing but
    the rest of the pipeline continues normally.
    """
    missing = []
    if not GOOGLE_API_KEY:
        missing.append("GOOGLE_API_KEY")
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing)}.\n"
            "Copy .env.example to .env and fill in your API keys."
        )
    if not HIBP_API_KEY:
        print(
            "[!] WARNING: HIBP_API_KEY not set — the HaveIBeenPwned tool "
            "will report errors.  Set it in .env for full functionality.",
            file=sys.stderr,
        )
