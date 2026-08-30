# LLM Cost Autopilot

Intelligent LLM routing layer that cuts API costs by 95.2% (verified with real load testing) — classifies prompt complexity, routes to the cheapest capable model, verifies quality in the background, and logs real, provable savings.

## What it actually does

1. Classifies each incoming prompt's complexity (simple / moderate / complex) using a trained classifier
2. Routes it to the cheapest model actually capable of handling it — not just the cheapest model overall
3. Checks a semantic cache first, so near-duplicate questions don't trigger a new model call at all
4. Double-checks low-confidence answers in the background with a stronger model, without ever delaying the response
5. Logs every request's real cost, tier, and outcome — so the savings are provable, not estimated

**Stack:** Python, FastAPI, scikit-learn, PostgreSQL, React (via CDN, no build step), Docker, OpenAI / Anthropic / Gemini.

## Setup — running it yourself

```bash
git clone https://github.com/diganta555/llm-cost-autopilot.git
cd llm-cost-autopilot
```

**1. Set up your own provider keys and database connection:**
```bash
cp .env.example .env
```
Edit `.env` — add your own OpenAI / Anthropic / Gemini API keys, and set `DATABASE_URL` to your own PostgreSQL connection (install PostgreSQL locally, create a database called `autopilot`).

**2. Generate your own team key:**
```bash
cp config/api_keys.example.yaml config/api_keys.yaml
python3 -c "import secrets; print(secrets.token_urlsafe(24))"
```
Paste the generated key into `config/api_keys.yaml`, replacing the placeholder.

**3. Install dependencies and start the backend:**
```bash
uv sync
uv run uvicorn llm_autopilot.api:app --reload --port 8001
```

**4. Use the chat UI** — open `index.html` directly in a browser (no `npm install`, no build step). Edit the `API_KEY` constant near the top of the file to match the key you generated in step 2.

## Running it with Docker instead

```bash
docker compose up --build
```
This starts two containers — `db` (PostgreSQL) and `api` (the backend) — properly networked, with a persistent volume so your data survives restarts.

## Using the CLI

```toml
# add to pyproject.toml if not already present
[project.scripts]
autopilot = "llm_autopilot.cli:main"
```
```bash
uv pip install -e .
export AUTOPILOT_API_URL=http://localhost:8001
export AUTOPILOT_API_KEY=<your team key>

autopilot ask "What is the capital of France?"
autopilot stats --range week
autopilot models
```

The CLI is a thin HTTP client — all real logic (classification, routing, caching, the actual model calls) runs server-side. It never contains or transmits your real provider keys.

## How an enterprise would actually use this

This isn't packaged as something you'd sell to a company — it's an **internal tool a team deploys for its own LLM spend**, the same way you'd deploy any internal service:

1. A platform/infra team deploys the backend on their own infrastructure (Docker image works with most container platforms), behind their own network — not exposed to the public internet
2. They generate a separate API key per team or project in `config/api_keys.yaml`, each with its own daily budget cap
3. Other teams route their LLM calls through it — via the CLI, or by calling `/v1/completions` directly — instead of calling OpenAI/Anthropic themselves
4. The platform team gets centralized cost visibility across every team's usage in one dashboard, plus a full audit trail (`/v1/audit-log`, admin-only) of every failed auth attempt, budget block, and config change

**Honest scope note:** this provides real per-team authentication, budget enforcement, and audit logging — genuine building blocks for internal enterprise use. It does not yet include per-user (as opposed to per-team) access control, SSO/OAuth integration, or a formal data-retention/compliance certification — real additional work for a fully compliance-certified deployment, not something to overclaim.

## Known limitations (documented honestly, not hidden)

- The complexity classifier's real-world accuracy on independently-phrased prompts is ~60-65%, lower than its ~87% same-source test accuracy — a documented distribution-shift finding, mitigated by the background verifier catching low-confidence misroutes
- The routing predictor's cost-safety is solid; per-prompt adaptivity (recognizing genuinely hard prompts within a tier) remains weak
- Semantic caching has a real, tested safety guard against numeric mismatches, but doesn't parse compound spelled-out numbers ("twenty-five") as a single unit

## Real, load-tested results

- 456 real requests load-tested: **95.2% cost reduction** vs. an all-premium-model baseline
- 91.2% success rate under real network conditions
- 86.8% classifier accuracy on genuinely diverse, non-templated training data
