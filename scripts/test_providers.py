"""
Phase 1, Step 3: send the same 10 prompts to every model in the registry.

Run from the project root:
    uv run python scripts/test_providers.py
"""

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# allow running this script directly without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from llm_autopilot.model_registry import REGISTRY
from llm_autopilot.llm_client import send_request

TEST_PROMPTS = [
    "Extract the date, amount, and vendor from this text: 'Invoice #4471, paid to Northwind Traders on 2026-03-14 for $1,240.00'",
    "Summarize the following in one sentence: 'The committee reviewed three proposals for the new transit line...'",
    "Is this review positive or negative? 'The battery life is disappointing but the screen is gorgeous.'",
    "Reformat this list alphabetically: banana, apple, cherry, date",
    "What is the capital of Australia?",
    "Compare the tradeoffs of microservices vs a monolith for a 5-person startup.",
    "Write a short, creative product description for a reusable coffee cup.",
    "Given this JSON, tell me if the 'status' field is 'active': {\"id\": 1, \"status\": \"active\"}",
    "Analyze the likely root cause of this error log and suggest a fix: 'ConnectionResetError: [Errno 104]'",
    "Draft a two-sentence apology email for a delayed shipment, empathetic tone.",
]

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def run_baseline():
    DATA_DIR.mkdir(exist_ok=True)
    results = []

    for model_key, cfg in REGISTRY.items():
        print(f"\n--- {model_key} ({cfg.model_id}) ---")
        for i, prompt in enumerate(TEST_PROMPTS, 1):
            resp = send_request(prompt, model_key, cfg)
            status = "OK" if resp.ok else f"ERROR: {resp.error}"
            print(f"  [{i:02d}] {status} | {resp.latency_ms:.0f}ms | "
                  f"${resp.cost_usd:.6f} | {resp.total_tokens} tok")

            results.append({
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_key": model_key,
                "model_id": resp.model_id,
                "prompt_index": i,
                "prompt": prompt,
                "output": resp.text,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "latency_ms": resp.latency_ms,
                "cost_usd": resp.cost_usd,
                "error": resp.error,
            })

    out_path = DATA_DIR / "baseline_results.jsonl"
    with open(out_path, "w") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")

    print(f"\nWrote {len(results)} rows to {out_path}")
    print_summary(results)


def print_summary(results: list[dict]):
    by_model: dict[str, list[dict]] = {}
    for r in results:
        by_model.setdefault(r["model_key"], []).append(r)

    print("\n=== Baseline summary ===")
    print(f"{'model':<15}{'avg latency (ms)':<20}{'avg cost/call ($)':<20}{'errors'}")
    
    for model_key, rows in by_model.items():
        ok_rows = [r for r in rows if r["error"] is None]
        n_err = len(rows) - len(ok_rows)
        avg_latency = sum(r["latency_ms"] for r in ok_rows) / max(len(ok_rows), 1)
        avg_cost = sum(r["cost_usd"] for r in ok_rows) / max(len(ok_rows), 1)
        print(f"{model_key:<15}{avg_latency:<20.0f}{avg_cost:<20.6f}{n_err}")


if __name__ == "__main__":
    run_baseline()