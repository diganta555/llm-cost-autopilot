"""
Phase 4 (PostgreSQL version): Request logging + cost/usage queries.

Migrated from SQLite to PostgreSQL to support real concurrent write
load across multiple teams/instances -- SQLite's single-writer model
is fine for one team's internal use, but becomes a real bottleneck
under genuine concurrent production traffic.

Connection comes from DATABASE_URL (see config.py). The public
interface (every function name and return shape) is UNCHANGED from
the SQLite version -- api.py needed zero changes to use this.
"""

import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Optional

import psycopg
from psycopg.rows import dict_row

from llm_autopilot import config
from llm_autopilot.model_registry import get_model, REGISTRY


BASELINE_MODEL_KEY = "gpt-4o"

RANGE_TO_TIMEDELTA = {
    "day": timedelta(days=1),
    "week": timedelta(days=7),
    "month": timedelta(days=30),
    "year": timedelta(days=365),
}

# PostgreSQL equivalents of the old SQLite schema:
#   INTEGER PRIMARY KEY AUTOINCREMENT -> SERIAL PRIMARY KEY
#   INTEGER (as boolean 0/1)          -> BOOLEAN
#   REAL                              -> DOUBLE PRECISION
SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id SERIAL PRIMARY KEY,
    created_at TEXT NOT NULL,
    session_id TEXT,
    prompt_hash TEXT NOT NULL,
    prompt_text TEXT,
    response_text TEXT,
    tier INTEGER NOT NULL,
    model_key TEXT NOT NULL,
    provider TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL,
    latency_ms DOUBLE PRECISION NOT NULL,
    escalated BOOLEAN NOT NULL DEFAULT FALSE,
    used_predictor BOOLEAN NOT NULL DEFAULT FALSE,
    team TEXT DEFAULT 'unattributed',
    verification_score DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_requests_created_at ON requests(created_at);

-- Separate from `requests` -- this tracks SECURITY-relevant events
-- (failed auth, budget blocks, config changes), not business data
-- (cost, tokens, what was asked). Different purpose, different table.
CREATE TABLE IF NOT EXISTS audit_log (
    id SERIAL PRIMARY KEY,
    created_at TEXT NOT NULL,
    team TEXT,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_log_created_at ON audit_log(created_at);
"""


def log_audit_event(action: str, outcome: str, team: Optional[str] = None, detail: str = "") -> None:
    """Real security/administrative events, not routine business
    traffic: failed auth, budget blocks, config changes. Fails open --
    an audit-logging failure should never break the actual request."""
    try:
        with _connect() as conn:
            conn.execute(
                "INSERT INTO audit_log (created_at, team, action, outcome, detail) VALUES (%s, %s, %s, %s, %s)",
                (datetime.now(timezone.utc).isoformat(), team, action, outcome, detail),
            )
    except Exception as e:
        print(f"WARNING: audit log write failed (request still proceeds): {e}")


def get_audit_log(limit: int = 100, team: Optional[str] = None) -> list[dict]:
    with _connect() as conn:
        if team:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE team = %s ORDER BY created_at DESC LIMIT %s",
                (team, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY created_at DESC LIMIT %s", (limit,)
            ).fetchall()
    return [dict(r) for r in rows]


def purge_old_audit_log(days: int = 90) -> int:
    """A real, callable retention policy -- not just a comment saying
    one should exist. Returns how many rows were actually deleted."""
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM audit_log WHERE created_at < %s", (cutoff,))
        return cursor.rowcount


@contextmanager
def _connect():
    conn = psycopg.connect(config.DATABASE_URL, row_factory=dict_row)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with _connect() as conn:
        conn.execute(SCHEMA)


def _hash_prompt(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]


def log_request(
    prompt: str,
    response_text: str,
    tier: int,
    model_key: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    latency_ms: float,
    session_id: Optional[str] = None,
    escalated: bool = False,
    verification_score: Optional[float] = None,
    used_predictor: bool = False,
    team: str = "unattributed",
    created_at: Optional[str] = None,
) -> int:
    cfg = get_model(model_key)
    ts = created_at or datetime.now(timezone.utc).isoformat()

    with _connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO requests
                (created_at, session_id, prompt_hash, prompt_text, response_text,
                 tier, model_key, provider, input_tokens, output_tokens,
                 cost_usd, latency_ms, escalated, verification_score, used_predictor, team)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                ts, session_id, _hash_prompt(prompt), prompt, response_text,
                tier, model_key, cfg.provider.value,
                input_tokens, output_tokens, cost_usd, latency_ms,
                escalated, verification_score, used_predictor, team,
            ),
        )
        return cursor.fetchone()["id"]


def update_verification(row_id: int, escalated: bool, verification_score: float) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE requests SET escalated = %s, verification_score = %s WHERE id = %s",
            (escalated, verification_score, row_id),
        )


@dataclass
class StatsResult:
    range_name: str
    call_count: int
    actual_cost: float
    baseline_cost: float
    saved: float
    saved_pct: float
    escalation_rate: float
    total_tokens: int
    predictor_usage_rate: float
    tier_distribution: dict[int, float]
    model_distribution: dict[str, float]


def get_team_spend_today(team: str) -> float:
    today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0).isoformat()
    with _connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) AS total FROM requests WHERE team = %s AND created_at >= %s",
            (team, today_start),
        ).fetchone()
        return row["total"]


def get_stats(range_name: str) -> StatsResult:
    if range_name not in RANGE_TO_TIMEDELTA:
        raise ValueError(f"range must be one of {list(RANGE_TO_TIMEDELTA)}, got '{range_name}'")

    cutoff = (datetime.now(timezone.utc) - RANGE_TO_TIMEDELTA[range_name]).isoformat()
    baseline_cfg = get_model(BASELINE_MODEL_KEY)

    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM requests WHERE created_at >= %s", (cutoff,)
        ).fetchall()

    if not rows:
        return StatsResult(range_name, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, {}, {})

    actual_cost = sum(r["cost_usd"] for r in rows)
    total_tokens = sum(r["input_tokens"] + r["output_tokens"] for r in rows)

    baseline_cost = sum(
        baseline_cfg.cost_for(r["input_tokens"], r["output_tokens"]) for r in rows
    )

    saved = baseline_cost - actual_cost
    saved_pct = (saved / baseline_cost * 100) if baseline_cost > 0 else 0.0

    escalated_count = sum(1 for r in rows if r["escalated"])
    escalation_rate = escalated_count / len(rows) * 100

    predictor_used_count = sum(1 for r in rows if r["used_predictor"])
    predictor_usage_rate = predictor_used_count / len(rows) * 100

    tier_counts: dict[int, int] = {}
    model_counts: dict[str, int] = {}
    for r in rows:
        tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1
        model_counts[r["model_key"]] = model_counts.get(r["model_key"], 0) + 1

    n = len(rows)
    tier_distribution = {t: c / n * 100 for t, c in tier_counts.items()}
    model_distribution = {m: c / n * 100 for m, c in model_counts.items()}

    return StatsResult(
        range_name=range_name,
        call_count=n,
        actual_cost=actual_cost,
        baseline_cost=baseline_cost,
        saved=saved,
        saved_pct=saved_pct,
        escalation_rate=escalation_rate,
        total_tokens=total_tokens,
        predictor_usage_rate=predictor_usage_rate,
        tier_distribution=tier_distribution,
        model_distribution=model_distribution,
    )


def list_conversations(limit: int = 20) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT r.session_id AS session_id,
                   r.prompt_text AS title,
                   sess.message_count AS message_count,
                   sess.last_at AS last_activity
            FROM requests r
            JOIN (
                SELECT session_id,
                       COUNT(*) AS message_count,
                       MAX(created_at) AS last_at,
                       MIN(id) AS first_id
                FROM requests
                WHERE session_id IS NOT NULL
                GROUP BY session_id
            ) sess ON r.id = sess.first_id
            ORDER BY sess.last_at DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "session_id": r["session_id"],
            "title": (r["title"] or "(not stored)")[:60],
            "message_count": r["message_count"],
            "last_activity": r["last_activity"],
        }
        for r in rows
    ]


def get_conversation(session_id: str) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM requests WHERE session_id = %s ORDER BY created_at ASC",
            (session_id,),
        ).fetchall()

    return [
        {
            "created_at": r["created_at"],
            "prompt": r["prompt_text"] or "(not stored)",
            "response": r["response_text"] or "(not stored)",
            "tier": r["tier"],
            "model_key": r["model_key"],
            "cost_usd": r["cost_usd"],
            "latency_ms": r["latency_ms"],
            "input_tokens": r["input_tokens"],
            "output_tokens": r["output_tokens"],
        }
        for r in rows
    ]


def get_recent_requests(range_name: str, limit: int = 20) -> list[dict]:
    if range_name not in RANGE_TO_TIMEDELTA:
        raise ValueError(f"range must be one of {list(RANGE_TO_TIMEDELTA)}, got '{range_name}'")

    cutoff = (datetime.now(timezone.utc) - RANGE_TO_TIMEDELTA[range_name]).isoformat()
    baseline_cfg = get_model(BASELINE_MODEL_KEY)

    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM requests WHERE created_at >= %s ORDER BY created_at DESC LIMIT %s",
            (cutoff, limit),
        ).fetchall()

    results = []
    for r in rows:
        baseline_cost = baseline_cfg.cost_for(r["input_tokens"], r["output_tokens"])
        actual_cost = r["cost_usd"]
        saved = baseline_cost - actual_cost
        saved_pct = (saved / baseline_cost * 100) if baseline_cost > 0 else 0.0

        results.append({
            "created_at": r["created_at"],
            "prompt": r["prompt_text"] or "(not stored)",
            "response": r["response_text"] or "(not stored)",
            "tier": r["tier"],
            "model_key": r["model_key"],
            "actual_cost": actual_cost,
            "baseline_cost": baseline_cost,
            "saved": saved,
            "saved_pct": saved_pct,
            "latency_ms": r["latency_ms"],
            "escalated": bool(r["escalated"]),
        })

    return results


if __name__ == "__main__":
    init_db()
    with _connect() as conn:
        count = conn.execute("SELECT COUNT(*) as c FROM requests").fetchone()["c"]
    print(f"DB initialized at {config.DATABASE_URL}")
    print(f"Existing rows: {count}")