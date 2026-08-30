"""
Per-team API key authentication and daily budget enforcement.

Replaces the single-shared-key auth with real per-team identity: every
request is attributed to a specific team, teams can be individually
revoked, and each has its own daily spending cap enforced BEFORE the
request is allowed to proceed (checked against real logged spend, not
an estimate).
"""

from pathlib import Path
from typing import Optional

import yaml
from fastapi import Header, HTTPException

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
API_KEYS_PATH = PROJECT_ROOT / "config" / "api_keys.yaml"

_teams_cache: Optional[dict] = None


def load_teams() -> dict:
    """Loads config/api_keys.yaml. Cached after first load -- call
    reset_teams_cache() if the file changes without a restart."""
    global _teams_cache
    if _teams_cache is None:
        if not API_KEYS_PATH.exists():
            _teams_cache = {}
        else:
            with open(API_KEYS_PATH, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            _teams_cache = data.get("teams") or {}
    return _teams_cache


def reset_teams_cache() -> None:
    global _teams_cache
    _teams_cache = None


def find_team_by_key(api_key: str) -> Optional[tuple[str, dict]]:
    """Returns (team_name, team_config) for a given key, or None if no
    team matches. A linear scan is fine at the scale a YAML file of
    teams implies -- swap for an indexed lookup if this ever needs to
    scale to hundreds of teams."""
    for team_name, team_config in load_teams().items():
        if team_config.get("api_key") == api_key:
            return team_name, team_config
    return None


def require_team(x_api_key: str = Header(default=None)) -> str:
    """FastAPI dependency: validates the API key and returns the
    calling team's name. Fails open (returns 'unauthenticated') only
    if NO teams are configured at all, for local dev convenience --
    once even one team exists in api_keys.yaml, every request must
    present a valid key."""
    teams = load_teams()
    if not teams:
        print("WARNING: No teams configured in config/api_keys.yaml -- API is running with NO authentication.")
        return "unauthenticated"

    if not x_api_key:
        _audit("auth_missing_key", "denied", None, "no X-API-Key header provided")
        raise HTTPException(status_code=401, detail="Missing X-API-Key header.")

    result = find_team_by_key(x_api_key)
    if result is None:
        _audit("auth_invalid_key", "denied", None, "key did not match any configured team")
        raise HTTPException(status_code=401, detail="Invalid API key.")

    return result[0]


def _audit(action: str, outcome: str, team: Optional[str], detail: str) -> None:
    """Lazy import to avoid a circular dependency (logging_db doesn't
    import team_auth, so this is safe), and to keep this module usable
    even in tests that don't need a real database connection unless
    an auditable event actually happens."""
    try:
        from llm_autopilot.logging_db import log_audit_event
        log_audit_event(action=action, outcome=outcome, team=team, detail=detail)
    except Exception as e:
        print(f"WARNING: audit log write failed (request still proceeds): {e}")


def check_budget(team: str, today_spend: float) -> None:
    """Raises 429 if the team has exceeded its configured daily
    budget. Call this AFTER computing today's real spend from the
    database, not from an estimate."""
    if team == "unauthenticated":
        return
    teams = load_teams()
    team_config = teams.get(team)
    if team_config is None:
        return
    budget = team_config.get("daily_budget_usd")
    if budget is not None and today_spend >= budget:
        _audit("budget_exceeded", "blocked", team, f"spend=${today_spend:.4f} budget=${budget:.2f}")
        raise HTTPException(
            status_code=429,
            detail=f"Team '{team}' has reached its daily budget (${budget:.2f}). Try again tomorrow or contact your admin.",
        )