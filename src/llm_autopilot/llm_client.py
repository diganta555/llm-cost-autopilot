"""
The unified abstraction layer. send_request() is the ONLY function the
rest of the system (classifier, router, verifier, dashboard) should
ever call -- it hides three SDKs behind one interface and always
returns a Response with the same shape.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from llm_autopilot.model_registry import ModelConfig, Provider
from llm_autopilot import config

# Load testing at ~500-request scale found real, transient network
# failures (connection errors, read timeouts) -- confirmed transient
# because local (Ollama) calls never failed during the same window,
# only calls to external provider APIs did. Retrying a couple of times
# with a short backoff is the correct fix for THIS class of failure --
# it is deliberately NOT applied to things like auth or bad-request
# errors, which retrying can't fix and would just waste time.
MAX_RETRIES = 2
RETRY_BACKOFF_SECONDS = 1.5


def _is_retryable(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return (
        "connection" in name or "timeout" in name
        or "connection" in msg or "timed out" in msg
    )


@dataclass
class Response:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    model_id: str
    model_key: str
    error: Optional[str] = field(default=None)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def ok(self) -> bool:
        return self.error is None


def send_request(prompt: str, model_key: str, cfg: ModelConfig, max_tokens: int = 1024) -> Response:
    start = time.perf_counter()
    last_error: Optional[Exception] = None

    for attempt in range(MAX_RETRIES + 1):
        try:
            if cfg.provider == Provider.OPENAI:
                text, in_tok, out_tok = _call_openai(prompt, cfg.model_id, max_tokens)
            elif cfg.provider == Provider.ANTHROPIC:
                text, in_tok, out_tok = _call_anthropic(prompt, cfg.model_id, max_tokens)
            elif cfg.provider == Provider.GEMINI:
                text, in_tok, out_tok = _call_gemini(prompt, cfg.model_id, max_tokens)
            else:
                raise ValueError(f"No handler for provider {cfg.provider}")

            latency_ms = (time.perf_counter() - start) * 1000
            cost = cfg.cost_for(in_tok, out_tok)

            return Response(
                text=text, input_tokens=in_tok, output_tokens=out_tok,
                latency_ms=latency_ms, cost_usd=cost,
                model_id=cfg.model_id, model_key=model_key,
            )

        except Exception as e:
            last_error = e
            is_last_attempt = attempt == MAX_RETRIES
            if not is_last_attempt and _is_retryable(e):
                time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
                continue
            break  # non-retryable error, or out of retries -- stop here

    latency_ms = (time.perf_counter() - start) * 1000
    return Response(
        text="", input_tokens=0, output_tokens=0,
        latency_ms=latency_ms, cost_usd=0.0,
        model_id=cfg.model_id, model_key=model_key,
        error=f"{type(last_error).__name__}: {last_error}",
    )


def _call_openai(prompt: str, model_id: str, max_tokens: int) -> tuple[str, int, int]:
    from openai import OpenAI
    client = OpenAI(api_key=config.require("OPENAI_API_KEY", config.OPENAI_API_KEY))
    resp = client.chat.completions.create(
        model=model_id,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
    )
    text = resp.choices[0].message.content or ""
    return text, resp.usage.prompt_tokens, resp.usage.completion_tokens


def _call_anthropic(prompt: str, model_id: str, max_tokens: int) -> tuple[str, int, int]:
    import anthropic
    client = anthropic.Anthropic(api_key=config.require("ANTHROPIC_API_KEY", config.ANTHROPIC_API_KEY))
    resp = client.messages.create(
        model=model_id, max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    # resp.content[0] isn't always the text -- Claude can return a
    # ThinkingBlock first (extended reasoning) followed by the real
    # text block. Find the first block that actually has .text instead
    # of blindly indexing [0], which crashed on exactly this case
    # during load testing.
    text = next((block.text for block in resp.content if hasattr(block, "text")), "")
    return text, resp.usage.input_tokens, resp.usage.output_tokens


def _call_gemini(prompt: str, model_id: str, max_tokens: int) -> tuple[str, int, int]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=config.require("GEMINI_API_KEY", config.GEMINI_API_KEY))
    resp = client.models.generate_content(
        model=model_id,
        contents=prompt,
        config=types.GenerateContentConfig(max_output_tokens=max_tokens),
    )
    text = resp.text or ""
    # usage_metadata is None on some free-tier error responses -- guard it
    # so a malformed reply doesn't crash the whole abstraction layer.
    usage = resp.usage_metadata
    in_tok = usage.prompt_token_count if usage else 0
    out_tok = usage.candidates_token_count if usage else 0
    return text, in_tok, out_tok