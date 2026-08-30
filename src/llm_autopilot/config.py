"""
Single place that reads .env and exposes config as constants.

Everything else in the package imports FROM HERE, not from os.environ
directly -- so if you add a provider (Gemini) or rename a key later,
you change it in exactly one place instead of hunting through every
file that calls os.environ.get().
"""

import os
from dotenv import load_dotenv

load_dotenv()  # reads .env in the project root into the process environment

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")  # optional, fine if unset

# Protects your own API endpoints from unauthenticated use -- separate
# from the provider keys above, which protect OpenAI/Anthropic's APIs.
# Set this in .env before exposing the server beyond localhost.
AUTOPILOT_API_KEY = os.environ.get("AUTOPILOT_API_KEY")

# PostgreSQL connection string. Falls back to a sensible local default
# so this doesn't silently break local dev if unset -- but you should
# set this explicitly for anything beyond your own machine.
DATABASE_URL = os.environ.get(
    "DATABASE_URL",
    "postgresql://postgres:postgres@localhost:5432/autopilot",
)


def require(key_name: str, value: str | None) -> str:
    """Fail loudly and early if a required key is missing, instead of
    letting a cryptic 401 surface three layers deep inside an SDK call."""
    if not value:
        raise RuntimeError(
            f"{key_name} is not set. Add it to your .env file at the project root."
        )
    return value