"""
Loads routing_map.yaml and uses the trained complexity classifier to
resolve a prompt into a ComplexityTier and ModelConfig.
"""

from pathlib import Path
import yaml
import joblib

from llm_autopilot.complexity import ComplexityTier, FEATURE_NAMES, extract_features
from llm_autopilot.model_registry import ModelConfig, get_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "routing_map.yaml"
MODEL_PATH = PROJECT_ROOT / "models" / "complexity_classifier.joblib"
FEATURE_VERSION = "v2"

TIER_TO_YAML_KEY = {
    ComplexityTier.TIER_1_SIMPLE: "tier_1_simple",
    ComplexityTier.TIER_2_MODERATE: "tier_2_moderate",
    ComplexityTier.TIER_3_COMPLEX: "tier_3_complex",
}

_classifier_bundle = None
_routing_map = None


def load_routing_map() -> dict:
    global _routing_map
    if _routing_map is None:
        if not CONFIG_PATH.exists():
            raise FileNotFoundError(f"Routing map not found: {CONFIG_PATH}")
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            _routing_map = yaml.safe_load(f)
        if not isinstance(_routing_map, dict):
            raise ValueError("routing_map.yaml must contain a mapping.")
    return _routing_map


def reset_routing_map_cache() -> None:
    """Call this after routing_map.yaml is changed on disk (e.g. by the
    PUT /v1/routing-config endpoint) so the next request picks up the
    new config instead of the stale in-memory copy."""
    global _routing_map
    _routing_map = None


def _get_classifier_bundle() -> dict:
    global _classifier_bundle
    if _classifier_bundle is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Classifier not found: {MODEL_PATH}. Run train_classifier.py first.")
        _classifier_bundle = joblib.load(MODEL_PATH)
        if not isinstance(_classifier_bundle, dict) or "model" not in _classifier_bundle:
            raise ValueError("Invalid classifier bundle.")
    return _classifier_bundle


def _get_classifier():
    return _get_classifier_bundle()["model"]


def _validate_features():
    bundle = _get_classifier_bundle()
    trained_version = bundle.get("feature_version")
    trained_features = bundle.get("feature_names")
    trained_count = bundle.get("num_features")

    if trained_version and trained_version != FEATURE_VERSION:
        raise RuntimeError(f"Feature version mismatch: classifier={trained_version}, current={FEATURE_VERSION}. Retrain the classifier.")

    if trained_features and list(trained_features) != list(FEATURE_NAMES):
        raise RuntimeError("Feature names/order mismatch. Retrain the classifier.")

    if trained_count and trained_count != len(FEATURE_NAMES):
        raise RuntimeError(f"Feature count mismatch: classifier={trained_count}, current={len(FEATURE_NAMES)}.")


def classify(prompt: str) -> ComplexityTier:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    _validate_features()
    features = extract_features(prompt).to_vector()

    if len(features) != len(FEATURE_NAMES):
        raise RuntimeError("Feature vector size does not match FEATURE_NAMES.")

    tier_int = _get_classifier().predict([features])[0]

    try:
        return ComplexityTier(int(tier_int))
    except ValueError as exc:
        raise RuntimeError(f"Classifier returned invalid tier: {tier_int}") from exc


def classify_with_confidence(prompt: str) -> tuple[ComplexityTier, float]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    _validate_features()
    model = _get_classifier()
    features = extract_features(prompt).to_vector()
    tier = ComplexityTier(int(model.predict([features])[0]))

    if not hasattr(model, "predict_proba"):
        return tier, 1.0

    confidence = float(max(model.predict_proba([features])[0]))
    return tier, confidence


def route_prompt(prompt: str) -> tuple[ComplexityTier, str, ModelConfig]:
    tier = classify(prompt)
    routing_map = load_routing_map()
    yaml_key = TIER_TO_YAML_KEY[tier]
    tier_config = routing_map.get(yaml_key)

    if not tier_config:
        raise RuntimeError(f"Missing routing configuration: {yaml_key}")

    model_key = tier_config.get("primary")
    if not model_key:
        raise RuntimeError(f"No primary model configured for: {yaml_key}")

    return tier, model_key, get_model(model_key)


def route_prompt_with_predictor(prompt: str) -> tuple[ComplexityTier, str, ModelConfig, float, bool]:
    """
    Same tier classification as route_prompt_with_confidence(), but lets
    the (optional) routing predictor choose between the tier's primary
    and fallback models, instead of always picking primary.

    DELIBERATELY BOUNDED: the predictor only ever chooses among THIS
    TIER's own candidates -- never across the full registry. Tested
    directly: given free rein across all models, the predictor picks
    the most capable (priciest) option even for trivial prompts, since
    it was trained on answer quality with no cost signal. Restricting
    it to the tier's own pre-vetted, already-cost-appropriate pair is
    what keeps the cost-optimization guarantee intact while still
    letting it make a smarter choice than a hardcoded "always primary."
    """
    from llm_autopilot import routing_predictor

    tier, confidence = classify_with_confidence(prompt)
    routing_map = load_routing_map()
    yaml_key = TIER_TO_YAML_KEY[tier]
    tier_config = routing_map.get(yaml_key)

    if not tier_config:
        raise RuntimeError(f"Missing routing configuration: {yaml_key}")

    primary = tier_config.get("primary")
    fallback = tier_config.get("fallback")
    if not primary:
        raise RuntimeError(f"No primary model configured for: {yaml_key}")

    candidates = [primary] + ([fallback] if fallback and fallback != primary else [])
    model_key, used_predictor = routing_predictor.pick_best_candidate(prompt, candidates)

    return tier, model_key, get_model(model_key), confidence, used_predictor


def route_prompt_with_confidence(prompt: str) -> tuple[ComplexityTier, str, ModelConfig, float]:
    tier, confidence = classify_with_confidence(prompt)
    routing_map = load_routing_map()
    yaml_key = TIER_TO_YAML_KEY[tier]
    tier_config = routing_map.get(yaml_key)

    if not tier_config:
        raise RuntimeError(f"Missing routing configuration: {yaml_key}")

    model_key = tier_config.get("primary")
    if not model_key:
        raise RuntimeError(f"No primary model configured for: {yaml_key}")

    return tier, model_key, get_model(model_key), confidence