"""
Phase 8: inference-time routing predictor.

Given a prompt and a list of candidate model keys (from routing_map.yaml
-- typically [primary, fallback] for the classified tier), picks the
best one using the trained capability-based pairwise model.

SAFE BY DESIGN: if models/routing_predictor.joblib doesn't exist yet
(you haven't run prepare_kairos.py + train_router.py on your own
machine), this transparently falls back to the first candidate -- the
exact behavior the system already has today. Nothing breaks while
this feature is being built out; it only activates once you've
actually trained it.
"""

from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from llm_autopilot.complexity import extract_features
from llm_autopilot.model_registry import get_model, CAPABILITY_VECTOR_NAMES

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "routing_predictor.joblib"

# Load test (60 real requests) found the predictor escalating from a
# cheap primary to a pricier fallback on ANY win probability above 0.5
# -- effectively a coin flip -- which erased most of the cost savings.
# Investigating further: across multiple real candidate pairs and wildly
# different prompts (one word vs. multi-paragraph), the trained model's
# win probability barely moves (~0.50-0.54 range) -- prompt complexity
# has very little practical influence; the capability-vector GAP between
# two models dominates the signal almost entirely. This is a real,
# documented limitation of this training run (1M+ rows spanning 64
# very different models likely makes cross-model capability differences
# a far stronger training signal than prompt-specific complexity).
#
# Given real observed confidence sits around 0.50-0.54, this threshold
# is set high enough that the predictor defaults to the cheap candidate
# in practice -- cost-safe given current evidence -- while the
# architecture stays in place for future improvement (e.g. training on
# cost-adjusted utility labels instead of pure quality preference).
ESCALATION_CONFIDENCE_THRESHOLD = 0.90

_bundle = None
_bundle_load_attempted = False


def _get_bundle() -> Optional[dict]:
    global _bundle, _bundle_load_attempted
    if _bundle_load_attempted:
        return _bundle
    _bundle_load_attempted = True
    if MODEL_PATH.exists():
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def is_available() -> bool:
    """Whether a trained routing predictor actually exists. Useful for
    a status endpoint or the dashboard to show honestly whether this
    feature is live or still falling back to the static YAML choice."""
    return _get_bundle() is not None


def total_cost(key: str) -> float:
    cfg = get_model(key)
    return cfg.cost_per_1m_input + cfg.cost_per_1m_output


def win_probability(prompt: str, a_key: str, b_key: str) -> float:
    """
    Probability that a_key beats b_key for this prompt, per the trained
    model. Exposed as a real function (not buried inside
    pick_best_candidate) so you can inspect the RAW confidence values
    directly when calibrating ESCALATION_CONFIDENCE_THRESHOLD, instead
    of only seeing the final yes/no decision.
    """
    bundle = _get_bundle()
    if bundle is None:
        raise RuntimeError("No trained routing predictor available.")

    model = bundle["model"]
    complexity_vec = np.array(extract_features(prompt).to_vector(), dtype=np.float32)
    a_vec = np.array(get_model(a_key).to_capability_vector(), dtype=np.float32)
    b_vec = np.array(get_model(b_key).to_capability_vector(), dtype=np.float32)
    diff = a_vec - b_vec
    features = np.concatenate([complexity_vec, a_vec, b_vec, diff]).reshape(1, -1)
    return float(model.predict_proba(features)[0][1])


def pick_best_candidate(prompt: str, candidate_keys: list[str]) -> tuple[str, bool]:
    """
    Returns (chosen_model_key, used_predictor).

    used_predictor=False means the trained model wasn't available and
    this fell back to candidate_keys[0] -- exactly today's YAML
    "primary" behavior. Callers can log this flag to know how much of
    their traffic is actually being routed by the smarter predictor
    versus the static fallback, which matters for judging whether
    training on the real data was worth it.
    """
    if len(candidate_keys) <= 1:
        return candidate_keys[0], False

    bundle = _get_bundle()
    if bundle is None:
        return candidate_keys[0], False

    if "capability_columns" not in bundle:
        raise RuntimeError(
            "routing_predictor.joblib is missing 'capability_columns' -- "
            "this usually means the file is stale, incomplete, or from an "
            "interrupted training run. Retrain with scripts/train_router.py."
        )
    expected_cap_dims = len(bundle["capability_columns"])
    actual_cap_dims = len(get_model(candidate_keys[0]).to_capability_vector())
    if expected_cap_dims != actual_cap_dims:
        raise RuntimeError(
            f"Capability vector shape mismatch: routing_predictor.joblib "
            f"was trained on {expected_cap_dims} capability dims, but "
            f"model_registry.py's ModelConfig now produces {actual_cap_dims}. "
            f"Retrain the router, or fix CAPABILITY_VECTOR_NAMES to match."
        )

    # Start from the CHEAPEST candidate, not an unconstrained argmax.
    # Only climb to a pricier candidate when the model is genuinely
    # confident it wins -- not on a bare >50% coin flip, which is what
    # let the tier-2 traffic drift entirely to the expensive fallback
    # during load testing. Candidates are walked cheapest-to-priciest
    # so each step is a deliberate "is this extra cost worth it" check.
    ordered = sorted(candidate_keys, key=total_cost)
    chosen = ordered[0]

    for candidate in ordered[1:]:
        confidence = win_probability(prompt, candidate, chosen)
        if confidence >= ESCALATION_CONFIDENCE_THRESHOLD:
            chosen = candidate
        # else: not confident enough to justify the extra cost, stay put

    return chosen, True