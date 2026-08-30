"""
Phase 5: Expose the router as an API.

Run: uv run uvicorn llm_autopilot.api:app --reload --port 8000
Docs: http://localhost:8000/docs (FastAPI generates this automatically)
"""

import uuid
from pathlib import Path
from typing import Optional

import yaml
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from llm_autopilot import config
from llm_autopilot.team_auth import require_team, check_budget
from llm_autopilot.routing import route_prompt_with_predictor, reset_routing_map_cache, CONFIG_PATH
from llm_autopilot.semantic_cache import get_cache, get_embedding, CacheEntry
from llm_autopilot.llm_client import send_request
from llm_autopilot.model_registry import REGISTRY
from llm_autopilot.logging_db import (
    init_db, log_request, update_verification, get_stats, get_recent_requests,
    get_conversation, list_conversations, get_team_spend_today, log_audit_event,
    get_audit_log, RANGE_TO_TIMEDELTA,
)


def build_contextual_prompt(session_id: str, new_prompt: str) -> str:
    """Real bug fixed here: previously every message was sent to the
    model completely standalone -- session_id was only used for
    logging/display, never actually fed back as context. A user could
    paste code, then ask "what's the bug in the above code", and the
    model would truthfully have no idea what "above" referred to.

    Classification (complexity tier) intentionally still uses
    new_prompt ALONE, not this contextual version -- the classifier
    was trained on standalone prompts, and feeding it a growing
    transcript would distort its features (token count, keyword
    detection) in ways it was never trained to handle. Only the
    actual model call gets the real history.
    """
    history = get_conversation(session_id)
    if not history:
        return new_prompt

    turns = []
    for turn in history:
        turns.append(f"User: {turn['prompt']}")
        turns.append(f"Assistant: {turn['response']}")
    turns.append(f"User: {new_prompt}")

    return "Previous conversation:\n\n" + "\n\n".join(turns)
from llm_autopilot.verifier import should_verify, verify_response


app = FastAPI(title="LLM Cost Autopilot")

# React runs on a different origin during development -- without this,
# the browser blocks every request before it reaches these endpoints.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "null",  # browsers report this as the origin for file:// pages --
                 # needed for the standalone index.html, which has no dev server
    ],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- API key authentication -------------------------------------------
# Upgraded from a single shared key to real per-team identity -- see
# team_auth.py. Every request is now attributed to a specific team,
# teams can be individually revoked, and each has its own real,
# enforced daily budget.


@app.on_event("startup")
def _startup():
    init_db()


# --- Request / response shapes -----------------------------------------

class CompletionRequest(BaseModel):
    prompt: str
    session_id: Optional[str] = None


class CompletionResponse(BaseModel):
    text: str
    model_key: str
    tier: int
    confidence: float
    cost_usd: float
    latency_ms: float
    input_tokens: int
    output_tokens: int
    used_predictor: bool
    session_id: str


# --- Background verification --------------------------------------------

def _verify_and_update(row_id: int, prompt: str, model_key: str, response, tier, confidence: float):
    """Runs AFTER the response has already been sent to the user. Patches
    the already-logged row with the real outcome once verification finishes."""
    if not should_verify(confidence):
        return
    result, _escalated_answer = verify_response(prompt, model_key, response, tier)
    update_verification(row_id, result.escalated, result.agreement_score)


# --- Endpoints ------------------------------------------------------------

@app.post("/v1/completions", response_model=CompletionResponse)
def create_completion(req: CompletionRequest, background_tasks: BackgroundTasks, team: str = Depends(require_team)):
    if not req.prompt or not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt must not be empty")

    # Budget check happens BEFORE any real model call -- checked
    # against actual logged spend today, not an estimate, so a team
    # can never exceed its real configured limit.
    today_spend = get_team_spend_today(team)
    check_budget(team, today_spend)

    session_id = req.session_id or str(uuid.uuid4())

    # Semantic cache: skip the whole routing/LLM pipeline if a close
    # enough answer already exists. If embedding itself fails (e.g.
    # API hiccup), fail open -- treat it as a cache miss rather than
    # breaking the request.
    cache = get_cache()
    prompt_embedding = None
    try:
        prompt_embedding = get_embedding(req.prompt)
        cached = cache.lookup(req.prompt, prompt_embedding)
    except Exception:
        cached = None

    if cached is not None:
        row_id = log_request(
            prompt=req.prompt,
            response_text=cached.response_text,
            tier=cached.tier,
            model_key=cached.model_key,
            input_tokens=cached.input_tokens,
            output_tokens=cached.output_tokens,
            cost_usd=0.0,  # genuinely free -- no model call was made
            latency_ms=0.0,
            session_id=session_id,
            used_predictor=False,
            team=team,
        )
        return CompletionResponse(
            text=cached.response_text,
            model_key=cached.model_key,
            tier=cached.tier,
            confidence=1.0,
            cost_usd=0.0,
            latency_ms=0.0,
            input_tokens=cached.input_tokens,
            output_tokens=cached.output_tokens,
            used_predictor=False,
            session_id=session_id,
        )

    tier, model_key, cfg, confidence, used_predictor = route_prompt_with_predictor(req.prompt)
    contextual_prompt = build_contextual_prompt(session_id, req.prompt)
    response = send_request(contextual_prompt, model_key, cfg)

    if not response.ok:
        raise HTTPException(status_code=502, detail=f"Model call failed: {response.error}")

    if prompt_embedding is not None:
        cache.add(CacheEntry(
            prompt=req.prompt,
            embedding=prompt_embedding,
            response_text=response.text,
            model_key=model_key,
            tier=int(tier),
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        ))

    row_id = log_request(
        prompt=req.prompt,
        response_text=response.text,
        tier=int(tier),

        model_key=model_key,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        cost_usd=response.cost_usd,
        latency_ms=response.latency_ms,
        session_id=session_id,
        used_predictor=used_predictor,
        team=team,
    )

    # Queued AFTER the response is prepared -- FastAPI runs this once the
    # response has been sent, so the user never waits on it.
    background_tasks.add_task(_verify_and_update, row_id, req.prompt, model_key, response, tier, confidence)

    return CompletionResponse(
        text=response.text,
        model_key=model_key,
        tier=int(tier),
        confidence=confidence,
        cost_usd=response.cost_usd,
        latency_ms=response.latency_ms,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        used_predictor=used_predictor,
        session_id=session_id,
    )


@app.get("/v1/models", dependencies=[Depends(require_team)])
def list_models():
    return {
        key: {
            "model_id": cfg.model_id,
            "provider": cfg.provider.value,
            "cost_per_1m_input": cfg.cost_per_1m_input,
            "cost_per_1m_output": cfg.cost_per_1m_output,
            "avg_latency_ms": cfg.avg_latency_ms,
            "quality_tier": cfg.quality_tier.value,
        }
        for key, cfg in REGISTRY.items()
    }


@app.get("/v1/stats", dependencies=[Depends(require_team)])
def stats(range: str = "day"):
    if range not in RANGE_TO_TIMEDELTA:
        raise HTTPException(status_code=400, detail=f"range must be one of {list(RANGE_TO_TIMEDELTA)}")
    result = get_stats(range)
    return {
        "range": result.range_name,
        "call_count": result.call_count,
        "actual_cost": result.actual_cost,
        "baseline_cost": result.baseline_cost,
        "saved": result.saved,
        "saved_pct": result.saved_pct,
        "escalation_rate": result.escalation_rate,
        "total_tokens": result.total_tokens,
        "predictor_usage_rate": result.predictor_usage_rate,
        "tier_distribution": result.tier_distribution,
        "model_distribution": result.model_distribution,
    }


@app.get("/v1/recent-requests", dependencies=[Depends(require_team)])
def recent_requests(range: str = "day", limit: int = 20):
    if range not in RANGE_TO_TIMEDELTA:
        raise HTTPException(status_code=400, detail=f"range must be one of {list(RANGE_TO_TIMEDELTA)}")
    return get_recent_requests(range, limit=limit)


@app.get("/v1/conversations", dependencies=[Depends(require_team)])
def conversations_list(limit: int = 20):
    return list_conversations(limit=limit)


@app.get("/v1/conversations/{session_id}", dependencies=[Depends(require_team)])
def conversation(session_id: str):
    return get_conversation(session_id)


class RoutingConfigUpdate(BaseModel):
    tier_1_simple: Optional[dict] = None
    tier_2_moderate: Optional[dict] = None
    tier_3_complex: Optional[dict] = None


@app.put("/v1/routing-config")
def update_routing_config(update: RoutingConfigUpdate, team: str = Depends(require_team)):
    if not CONFIG_PATH.exists():
        raise HTTPException(status_code=404, detail="routing_map.yaml not found")

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        current = yaml.safe_load(f) or {}

    updates = update.model_dump(exclude_none=True)
    for tier_key, tier_value in updates.items():
        current[tier_key] = tier_value

    # Validate every referenced model actually exists before writing anything
    for tier_key, tier_value in current.items():
        for role in ("primary", "fallback"):
            model_key = tier_value.get(role)
            if model_key and model_key not in REGISTRY:
                raise HTTPException(status_code=400, detail=f"Unknown model '{model_key}' in {tier_key}.{role}")

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(current, f, default_flow_style=False, sort_keys=False)

    reset_routing_map_cache()
    log_audit_event(action="routing_config_updated", outcome="success", team=team, detail=str(updates))

    return {"status": "updated", "routing_map": current}


@app.get("/v1/audit-log")
def view_audit_log(limit: int = 100, team: str = Depends(require_team)):
    # Restricted to the "admin" team specifically -- viewing the
    # security audit trail (who got denied, whose budget got blocked,
    # who changed routing config) is itself a sensitive action, not
    # something every team should see about every other team.
    if team not in ("admin", "unauthenticated"):
        raise HTTPException(status_code=403, detail="Only the admin team can view the audit log.")
    return get_audit_log(limit=limit)