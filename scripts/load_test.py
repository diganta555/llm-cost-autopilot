"""
Phase 6: Load test.

Sends a diverse batch of real prompts through your LIVE FastAPI server
(not a mock -- this hits real provider APIs and costs real money) and
prints a summary pulled from /v1/stats afterward.

Run: uv run python scripts/load_test.py
Requires uvicorn already running: uv run uvicorn llm_autopilot.api:app --port 8000

SAFETY: prints an estimated cost and asks for confirmation before
sending anything. Default batch is 60 prompts (a representative mix
across all three tiers) -- scale up toward the original doc's 500-1000
only once you've seen what a real run actually costs on your account.
"""

import argparse
import time
import requests

API_BASE = "http://localhost:8001"

# A genuinely diverse mix, not just templated variations -- real
# phrasing across all three complexity tiers, since that's what a
# load test is supposed to represent, not just volume.
PROMPT_BANK = {
    "tier_1_simple": [
        "What is the capital of Japan?",
        "Convert 100 Fahrenheit to Celsius.",
        "What is 47 times 6?",
        "Reformat this list alphabetically: zebra, apple, mango, banana",
        "Is 'recieve' spelled correctly?",
        "What year did World War 2 end?",
        "Turn this into uppercase: hello world",
        "What is the plural of 'octopus'?",
        "How many continents are there?",
        "What's 15% of 340?",
    ],
    "tier_2_moderate": [
        "Summarize this in one sentence: quarterly revenue grew 12% driven by enterprise adoption, though churn also rose 3%.",
        "Is this review positive or negative: 'Battery life is disappointing but the screen is gorgeous.'",
        "Classify this as a bug report or feature request: 'the export button does nothing when clicked'",
        "What's the difference between a list and a tuple in Python?",
        "Explain what a load balancer does in plain terms.",
        "Group these into fruits vs vegetables: apple, carrot, banana, potato",
        "What are three common causes of API timeouts?",
        "Rate this feedback as helpful or not: 'meh, could be better'",
        "Give a one-line summary of what OAuth2 does.",
        "What's a reasonable way to structure a REST API for a blog?",
    ],
    "tier_3_complex": [
        "Design a rate-limiting strategy for a public API with free and paid tiers.",
        "Should we hire two seniors or four juniors on the same budget? Walk through the tradeoffs.",
        "Our checkout conversion is 40% worse on mobile than desktop -- how would you investigate why?",
        "Propose a database schema for a multi-tenant SaaS app and explain your isolation strategy.",
        "Write a short story about an astronaut who forgot why they left Earth.",
        "Argue both sides of remote-first vs office-first hiring, then give your recommendation.",
        "Draft a post-mortem structure for an incident where the root cause is still unknown.",
        "Design a caching strategy for a high-traffic read-heavy API.",
        "Compare Kafka vs RabbitMQ for an order-processing pipeline and recommend one.",
        "Brainstorm a launch strategy for a niche B2B tool with zero marketing budget.",
    ],
}

# Rough cost-per-call estimates by tier, based on typical token counts --
# used only to give you a ballpark BEFORE spending anything, not exact.
ROUGH_COST_PER_CALL = {
    "tier_1_simple": 0.0002,
    "tier_2_moderate": 0.0008,
    "tier_3_complex": 0.02,
}


def build_batch(count: int) -> list[tuple[str, str]]:
    """Cycles through the prompt bank to reach the requested count,
    keeping the tier mix roughly even."""
    tiers = list(PROMPT_BANK.keys())
    batch = []
    i = 0
    while len(batch) < count:
        tier = tiers[i % len(tiers)]
        prompts = PROMPT_BANK[tier]
        prompt = prompts[(i // len(tiers)) % len(prompts)]
        batch.append((tier, prompt))
        i += 1
    return batch


def estimate_cost(batch: list[tuple[str, str]]) -> float:
    return sum(ROUGH_COST_PER_CALL[tier] for tier, _ in batch)


def run_load_test(count: int, session_prefix: str = "loadtest"):
    batch = build_batch(count)
    estimated = estimate_cost(batch)

    print("=" * 70)
    print("LOAD TEST")
    print("=" * 70)
    print(f"Prompts to send : {count}")
    print(f"Rough cost estimate: ${estimated:.4f} (this is a BALLPARK, not exact)")
    print()
    confirm = input("Proceed and spend real API money? [y/N]: ").strip().lower()
    if confirm != "y":
        print("Cancelled.")
        return

    results = {"ok": 0, "error": 0}
    start = time.time()

    for i, (tier_label, prompt) in enumerate(batch, 1):
        try:
            resp = requests.post(
                f"{API_BASE}/v1/completions",
                json={"prompt": prompt, "session_id": f"{session_prefix}-{i}"},
                timeout=60,
            )
            if resp.status_code == 200:
                data = resp.json()
                results["ok"] += 1
                print(f"[{i:03d}/{count}] OK   {data['model_key']:<15} tier={data['tier']} "
                      f"${data['cost_usd']:.5f} predictor={data['used_predictor']}")
            else:
                results["error"] += 1
                print(f"[{i:03d}/{count}] FAIL status={resp.status_code} {resp.text[:100]}")
        except requests.RequestException as e:
            results["error"] += 1
            print(f"[{i:03d}/{count}] FAIL {e}")

    elapsed = time.time() - start

    print()
    print("=" * 70)
    print("LOAD TEST COMPLETE")
    print("=" * 70)
    print(f"Successful: {results['ok']} | Failed: {results['error']}")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed / max(count, 1):.2f}s/request avg)")

    # Pull the real, authoritative numbers from your own stats endpoint --
    # don't recompute cost client-side, the backend already has the truth.
    try:
        stats_resp = requests.get(f"{API_BASE}/v1/stats?range=day", timeout=10)
        stats = stats_resp.json()
        print()
        print("=== Real numbers from /v1/stats (today) ===")
        print(f"Total calls today   : {stats['call_count']}")
        print(f"Actual cost         : ${stats['actual_cost']:.4f}")
        print(f"Baseline (all-gpt-4o): ${stats['baseline_cost']:.4f}")
        print(f"Saved               : ${stats['saved']:.4f} ({stats['saved_pct']:.1f}%)")
        print(f"Escalation rate     : {stats['escalation_rate']:.1f}%")
        print(f"Predictor usage rate: {stats['predictor_usage_rate']:.1f}%")
        print(f"Tier distribution   : {stats['tier_distribution']}")
    except requests.RequestException:
        print("\n(Could not fetch /v1/stats -- check it manually.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=60, help="Number of prompts to send (default 60)")
    args = parser.parse_args()
    run_load_test(args.count)