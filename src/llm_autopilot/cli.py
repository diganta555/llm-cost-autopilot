"""
LLM Cost Autopilot CLI -- send prompts and view stats from the terminal.

Usage:
    autopilot ask "your prompt here"
    autopilot stats
    autopilot models

Configuration (environment variables):
    AUTOPILOT_API_URL   -- default: http://localhost:8001
    AUTOPILOT_API_KEY   -- required if the server has one configured
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

DEFAULT_API_URL = "http://localhost:8001"


def get_config():
    api_url = os.environ.get("AUTOPILOT_API_URL", DEFAULT_API_URL).rstrip("/")
    api_key = os.environ.get("AUTOPILOT_API_KEY")
    return api_url, api_key


def make_request(method: str, path: str, api_url: str, api_key: str | None, body: dict | None = None):
    url = f"{api_url}{path}"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["X-API-Key"] = api_key

    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        error_body = e.read().decode("utf-8")
        try:
            detail = json.loads(error_body).get("detail", error_body)
        except json.JSONDecodeError:
            detail = error_body
        print(f"Error ({e.code}): {detail}", file=sys.stderr)
        sys.exit(1)
    except urllib.error.URLError as e:
        print(f"Could not reach {api_url} -- is the server running? ({e.reason})", file=sys.stderr)
        sys.exit(1)


def cmd_ask(args):
    api_url, api_key = get_config()
    result = make_request(
        "POST", "/v1/completions", api_url, api_key,
        body={"prompt": args.prompt, "session_id": args.session},
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(result["text"])
    print()
    print(f"  Model: {result['model_key']} | Tier: {result['tier']} | "
          f"Cost: ${result['cost_usd']:.5f} | Latency: {result['latency_ms']:.0f}ms")
    print(f"  Session: {result['session_id']}")


def cmd_stats(args):
    api_url, api_key = get_config()
    result = make_request("GET", f"/v1/stats?range={args.range}", api_url, api_key)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print(f"Stats for: {result['range']}")
    print(f"  Total calls    : {result['call_count']}")
    print(f"  Actual cost    : ${result['actual_cost']:.4f}")
    print(f"  Baseline cost  : ${result['baseline_cost']:.4f}")
    print(f"  Saved          : ${result['saved']:.4f} ({result['saved_pct']:.1f}%)")
    print(f"  Escalation rate: {result['escalation_rate']:.1f}%")


def cmd_models(args):
    api_url, api_key = get_config()
    result = make_request("GET", "/v1/models", api_url, api_key)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    for key, model in result.items():
        print(f"{key:<15} {model['provider']:<10} "
              f"${model['cost_per_1m_input']}/{model['cost_per_1m_output']} per 1M  "
              f"[{model['quality_tier']}]")


def main():
    parser = argparse.ArgumentParser(prog="autopilot", description="LLM Cost Autopilot CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Send a prompt through the router")
    ask_parser.add_argument("prompt", help="The prompt to send")
    ask_parser.add_argument("--session", default=None, help="Reuse an existing session ID")
    ask_parser.add_argument("--json", action="store_true", help="Output raw JSON")
    ask_parser.set_defaults(func=cmd_ask)

    stats_parser = subparsers.add_parser("stats", help="View cost/savings stats")
    stats_parser.add_argument("--range", default="day", choices=["day", "week", "month", "year"])
    stats_parser.add_argument("--json", action="store_true")
    stats_parser.set_defaults(func=cmd_stats)

    models_parser = subparsers.add_parser("models", help="List available models")
    models_parser.add_argument("--json", action="store_true")
    models_parser.set_defaults(func=cmd_models)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()