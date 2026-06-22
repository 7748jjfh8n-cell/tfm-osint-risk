"""Web backend for the OSINT risk-assessment app.

Exposes the existing pipeline via a FastAPI HTTP layer with:
  - Single-job-at-a-time scheduling with a 60s cooldown.
  - Web-mediated identity confirmation (replaces stdin prompts).
  - Per-run filesystem isolation under runs/<run_id>/.
  - Adviser chat with a 2-question hard cap per run.

This package depends on the existing CLI modules (main, agents, adviser,
visualize) but does not modify them — all integration is through the
parameters introduced in step 1 of the refactor.
"""
