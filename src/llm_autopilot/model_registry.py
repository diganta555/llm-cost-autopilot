"""
Model registry: the single source of truth for which models exist,
what they cost, how good they are, and (new) their capability profile.

Pricing is per 1M tokens (USD), checked August 2026. Prices change --
treat this as config to refresh periodically, not a constant.
"""

from dataclasses import dataclass
from enum import Enum


class QualityTier(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"


@dataclass(frozen=True)
class ModelConfig:
    provider: Provider
    model_id: str
    cost_per_1m_input: float
    cost_per_1m_output: float
    avg_latency_ms: int
    quality_tier: QualityTier
    # Capability fields, added for the routing predictor. These describe
    # what a model CAN do, independent of its name -- this is what lets a
    # model trained on OTHER providers' models still make a sensible call
    # about YOUR models, fixing the identity-mismatch problem the earlier
    # Kairos-based router hit.
    context_window: int = 128_000
    # 0.0-1.0, a rough stand-in for real benchmark scores (MMLU-Pro, GPQA,
    # etc.) when you don't have published numbers handy -- honest
    # approximation, not a verified figure. Swap in real benchmark
    # results for higher-fidelity routing if you have them.
    capability_score: float = 0.6

    def cost_for(self, input_token: int, output_token: int) -> float:
        return (
            (input_token / 1_000_000) * self.cost_per_1m_input
            + (output_token / 1_000_000) * self.cost_per_1m_output
        )

    def to_capability_vector(self) -> list[float]:
        """Fixed-order numeric vector describing this model's capability
        profile -- used by the routing predictor instead of the model's
        name, so it generalizes to models it never saw during training.
        MUST match CAPABILITY_COLUMNS in scripts/train_router.py exactly
        -- same discipline as complexity.py's FEATURE_NAMES."""
        return [
            self.cost_per_1m_input,
            self.cost_per_1m_output,
            float(self.context_window),
            self.capability_score,
        ]


CAPABILITY_VECTOR_NAMES = [
    "cost_per_1m_input",
    "cost_per_1m_output",
    "context_window",
    "capability_score",
]


REGISTRY: dict[str, ModelConfig] = {
    "gpt-4o": ModelConfig(
        provider=Provider.OPENAI, model_id="gpt-4o",
        cost_per_1m_input=2.50, cost_per_1m_output=10.00,
        avg_latency_ms=1500, quality_tier=QualityTier.HIGH,
        context_window=128_000, capability_score=0.90,
    ),
    "gpt-4o-mini": ModelConfig(
        provider=Provider.OPENAI, model_id="gpt-4o-mini",
        cost_per_1m_input=0.15, cost_per_1m_output=0.60,
        avg_latency_ms=800, quality_tier=QualityTier.MEDIUM,
        context_window=128_000, capability_score=0.62,
    ),
    "claude-sonnet": ModelConfig(
        provider=Provider.ANTHROPIC, model_id="claude-sonnet-5",
        cost_per_1m_input=2.00, cost_per_1m_output=10.00,
        avg_latency_ms=1400, quality_tier=QualityTier.HIGH,
        context_window=200_000, capability_score=0.92,
    ),
    "claude-haiku": ModelConfig(
        provider=Provider.ANTHROPIC, model_id="claude-haiku-4-5-20251001",
        cost_per_1m_input=1.00, cost_per_1m_output=5.00,
        avg_latency_ms=600, quality_tier=QualityTier.MEDIUM,
        context_window=200_000, capability_score=0.65,
    ),
    "gemini-flash": ModelConfig(
        provider=Provider.GEMINI, model_id="gemini-2.5-flash-lite",
        cost_per_1m_input=0.0, cost_per_1m_output=0.0,
        avg_latency_ms=700, quality_tier=QualityTier.LOW,
        context_window=1_000_000, capability_score=0.55,
    ),
}


def get_model(name: str) -> ModelConfig:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown model '{name}'. Known: {list(REGISTRY)}")