"""
Phase 3: Async quality verification loop.

Purpose:
    After a cheap model has already answered and the response has been
    returned to the user, check in the background whether that answer
    was actually good enough. If not, log it as a routing failure and
    make a better answer available to escalate to.

Design decisions worth knowing:

    - ONE extra call to the reference (top-tier) model does double duty:
      it scores how good the cheap model's answer was AND produces a
      best-effort answer of its own, in the same request. If we do end
      up escalating, we already have the better answer in hand -- no
      second round trip needed. This keeps verification to exactly one
      extra API call per checked request, not two or three.

    - Verification never blocks the user. This module is meant to be
      called from a background task (FastAPI's BackgroundTasks in
      Phase 5) AFTER the original response has already gone out.

    - One global agreement threshold, not per-task-type thresholds.
      The original project plan called for per-use-case thresholds
      (extraction vs summarization vs classification). That's real
      complexity for a V1 that doesn't earn its keep yet -- a single
      threshold is simpler, ships today, and can be split into
      per-tier or per-task thresholds later using the feature flags
      already sitting in complexity.py (has_structured_keyword, etc.)
      without needing a new system.

    - Fails open. If the verifier's own API call errors out, we assume
      the original answer was fine rather than blocking anything or
      crashing the request. Verification is a safety net, not a gate --
      it should never be the thing that takes the system down.
"""

import csv
import json
import re
import random
import asyncio
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from llm_autopilot.llm_client import send_request, Response
from llm_autopilot.model_registry import get_model
from llm_autopilot.complexity import ComplexityTier


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
LOG_PATH = PROJECT_ROOT / "data" / "verification_log.jsonl"
FAILURES_PATH = PROJECT_ROOT / "data" / "verifier_failures.csv"

# The model used both to judge the cheap model's answer and, if needed,
# to supply the escalated answer. Should be your highest quality_tier model.
REFERENCE_MODEL_KEY = "gpt-4o"

# Below this agreement score (0.0-1.0), we treat the original routing
# decision as a failure and escalate.
AGREEMENT_THRESHOLD = 0.75

# Verification is expensive relative to a cheap model's own answer (a
# full extra top-tier call), so we don't run it on every request --
# only where it's most likely to catch something real.
#
# Raised from 0.70 to 0.85: testing against independently-phrased
# prompts (not from the same LLM-generation source as training data)
# found the classifier's confidence on WRONG Tier 1/2 predictions
# reaching as high as 0.83-0.98 -- the old 0.70 threshold would have
# let most of these slip through unverified. Based on measured
# evidence, not a guess.
LOW_CONFIDENCE_THRESHOLD = 0.85   # always verify below this
RANDOM_SAMPLE_RATE = 0.05          # otherwise, spot-check this fraction


@dataclass
class VerificationResult:
    prompt: str
    original_model: str
    original_cost: float
    reference_model: str
    verification_cost: float
    agreement_score: float
    reasoning: str
    escalated: bool
    verified_at: str
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None


JUDGE_PROMPT_TEMPLATE = """You are checking the quality of an AI assistant's answer.

Original user prompt:
---
{prompt}
---

Candidate answer (from a cheaper, faster model):
---
{candidate_answer}
---

Do two things:
1. Score how good the candidate answer is on its own merits, from 0.0 (wrong or unusable) to 1.0 (fully correct and complete), as if graded by an expert in the relevant field.
2. Write your own best-effort answer to the original prompt, independent of the candidate.

Respond with ONLY a JSON object, no other text, no markdown fences:
{{"agreement_score": <float 0.0-1.0>, "reasoning": "<one sentence on what's missing or wrong, or why it's good>", "best_answer": "<your own full answer to the original prompt>"}}
"""


def _extract_json(text: str) -> dict:
    """LLMs often wrap JSON in markdown fences or add stray text around it.
    Pull out the first {...} block rather than assuming the response is
    clean JSON on its own."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in verifier response")

    return json.loads(match.group(0))


def _judge(prompt: str, candidate_answer: str) -> tuple[float, str, str, float, Optional[str]]:
    """Makes the single extra call to the reference model. Returns
    (score, reasoning, best_answer, cost_usd, error)."""

    reference_cfg = get_model(REFERENCE_MODEL_KEY)
    judge_prompt = JUDGE_PROMPT_TEMPLATE.format(prompt=prompt, candidate_answer=candidate_answer)

    resp = send_request(judge_prompt, REFERENCE_MODEL_KEY, reference_cfg, max_tokens=1500)

    if not resp.ok:
        # Fail open: don't punish the original answer just because the
        # verifier itself couldn't run this time.
        return 1.0, f"verifier call failed, assuming pass: {resp.error}", "", 0.0, resp.error

    try:
        data = _extract_json(resp.text)
        score = float(data.get("agreement_score", 1.0))
        score = max(0.0, min(1.0, score))  # clamp, don't trust the model blindly
        reasoning = str(data.get("reasoning", ""))
        best_answer = str(data.get("best_answer", ""))
        return score, reasoning, best_answer, resp.cost_usd, None
    except (ValueError, TypeError, json.JSONDecodeError) as e:
        return 1.0, f"could not parse verifier response, assuming pass: {e}", "", resp.cost_usd, str(e)


def should_verify(confidence: float) -> bool:
    """
    Decides whether a completed request is worth spending an extra
    top-tier API call to check. Call this BEFORE verify_response(),
    using the confidence score from routing.route_prompt_with_confidence().

    Always verifies anything the classifier was genuinely unsure about;
    otherwise only spot-checks a small random slice of confident routes,
    since those are already unlikely to be wrong.
    """
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        return True
    return random.random() < RANDOM_SAMPLE_RATE


def verify_response(
    prompt: str,
    original_model_key: str,
    original_response: Response,
    tier: ComplexityTier,
) -> tuple[VerificationResult, Optional[str]]:
    """
    Runs the quality check for one completed request. Call this AFTER
    the original response has already been returned to the user -- it
    is not meant to sit on the critical path.

    Returns (verification_result, escalated_answer_text_or_None).
    The caller decides what to do with an escalated answer (e.g. show
    it in a "we found a better answer" UI affordance, or just log it).
    """

    now = datetime.now(timezone.utc).isoformat()

    if original_model_key == REFERENCE_MODEL_KEY:
        # Already the top-tier model -- nothing meaningful to compare against.
        result = VerificationResult(
            prompt=prompt,
            original_model=original_model_key,
            original_cost=original_response.cost_usd,
            reference_model=REFERENCE_MODEL_KEY,
            verification_cost=0.0,
            agreement_score=1.0,
            reasoning="original response was already from the reference model",
            escalated=False,
            verified_at=now,
        )
        _log(result)
        return result, None

    score, reasoning, best_answer, verification_cost, error = _judge(prompt, original_response.text)
    escalated = score < AGREEMENT_THRESHOLD

    result = VerificationResult(
        prompt=prompt,
        original_model=original_model_key,
        original_cost=original_response.cost_usd,
        reference_model=REFERENCE_MODEL_KEY,
        verification_cost=verification_cost,
        agreement_score=score,
        reasoning=reasoning,
        escalated=escalated,
        verified_at=now,
        error=error,
    )

    _log(result)

    if escalated:
        _record_failure_for_retraining(prompt, tier)

    escalated_answer = best_answer if (escalated and best_answer.strip()) else None
    return result, escalated_answer


async def verify_response_async(
    prompt: str,
    original_model_key: str,
    original_response: Response,
    tier: ComplexityTier,
) -> tuple[VerificationResult, Optional[str]]:
    """Async wrapper so this can be scheduled from FastAPI's async routes
    (Phase 5) without blocking the event loop -- send_request itself is
    synchronous (blocking network I/O), so this hands it off to a thread."""
    return await asyncio.to_thread(verify_response, prompt, original_model_key, original_response, tier)


def _log(result: VerificationResult) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(result)) + "\n")


def _record_failure_for_retraining(prompt: str, tier: ComplexityTier) -> None:
    """
    Appends this prompt to a failures file, labeled with the tier ONE
    STEP UP from what was originally guessed -- escalation means the
    classifier under-estimated complexity, so the corrected label
    nudges training data in the direction that would have avoided it.

    This file is meant to be merged into data/labeled_prompts.csv
    before the next run of train_classifier.py -- that merge + retrain
    step is the "feed failures back to the classifier" loop from the
    original project design. Not automated yet (no scheduler); run it
    manually or wire up a weekly cron/task once this is stable.
    """
    FAILURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = FAILURES_PATH.exists()

    corrected_tier = min(int(tier) + 1, 3)

    with open(FAILURES_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["prompt", "tier"])
        writer.writerow([prompt, corrected_tier])


if __name__ == "__main__":
    # Manual smoke test against a real API -- costs a small amount of
    # real money (one gpt-4o call), so run deliberately, not in CI.
    import sys
    from pathlib import Path as _Path
    sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

    from llm_autopilot.model_registry import get_model as _get_model
    from llm_autopilot.routing import route_prompt

    test_prompt = "Design a caching strategy for a high-traffic API"
    tier, model_key, cfg = route_prompt(test_prompt)
    print(f"Routed to: {model_key} (tier {tier.name})")

    original = send_request(test_prompt, model_key, cfg)
    print(f"Original response ({model_key}): {original.text[:200]}...")

    result, escalated_answer = verify_response(test_prompt, model_key, original, tier)
    print()
    print(f"Agreement score : {result.agreement_score:.2f}")
    print(f"Reasoning       : {result.reasoning}")
    print(f"Escalated       : {result.escalated}")
    print(f"Verification $  : {result.verification_cost:.5f}")
    if escalated_answer:
        print(f"\nEscalated answer: {escalated_answer[:300]}...")