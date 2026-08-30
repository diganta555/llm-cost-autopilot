# LLM Cost Autopilot -- backend container.
#
# Packages the FastAPI backend (routing, verification, semantic
# caching, logging) using OpenAI, Anthropic, and Gemini -- pure cloud
# APIs, no host-machine dependencies. (Ollama/llama-local support was
# removed from the project entirely -- it was the one provider that
# needed something running on the host instead of a plain API call,
# which didn't fit this container-first, CLI-first direction.)
#
# The `autopilot` CLI (src/llm_autopilot/cli.py) is installed as part
# of `uv sync` below, since pyproject.toml registers it as a real
# console script. Once running, you can use it two ways:
#   - From inside the container:  docker exec -it <container> autopilot stats
#   - From your host machine: point AUTOPILOT_API_URL at this
#     container's exposed port and run `autopilot` locally -- no need
#     to be inside the container at all.

FROM python:3.12-slim

# System deps: uv needs curl to install itself, and CA certs for
# HTTPS calls to the real provider APIs.
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install uv itself, matching the exact tool this project already uses
# locally -- no switching to pip/requirements.txt inside the container.
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Copy everything uv needs to build this project BEFORE running sync.
# pyproject.toml declares this as a real installable package (not
# just a dependency list), so uv needs the actual source code present
# to build it -- confirmed directly: an earlier version of this
# Dockerfile copied only pyproject.toml/uv.lock first (for better
# layer caching) and failed with "Expected a Python module at:
# src/llm_autopilot/__init__.py" because the source wasn't there yet.
COPY pyproject.toml uv.lock README.md ./
COPY src/ ./src/
COPY config/ ./config/
COPY models/ ./models/

RUN uv sync --frozen --no-dev

RUN mkdir -p /app/data

EXPOSE 8000

# Real API keys are provided at `docker run` time via --env-file or -e,
# never baked into the image -- there is deliberately no .env file
# copied here.
CMD ["uv", "run", "uvicorn", "llm_autopilot.api:app", "--host", "0.0.0.0", "--port", "8000"]