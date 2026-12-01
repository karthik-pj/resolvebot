"""
config.py - every setting comes from environment variables (or a .env file).

Why: the reviewers run the service with THEIR data folder, THEIR API key and
maybe a different APP_TODAY. Nothing here is hard-coded business logic.
"""
import os
from datetime import date

from dotenv import load_dotenv

# Load .env if it exists (does nothing if it doesn't). Real env vars win.
load_dotenv(override=False)


def env_flag(name: str, default: bool = False) -> bool:
    """True only for 1 / true / yes / on (any case). Unset or anything else -> default."""
    value = os.getenv(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")

# ---- Data files -----------------------------------------------------------
POLICIES_PATH = os.getenv("POLICIES_PATH", "./data/policies.md")
MANIFEST_PATH = os.getenv("MANIFEST_PATH", "./data/manifest.json")
DB_PATH = os.getenv("DB_PATH", "./data/shopsphere.db")

# ---- "Today" ----------------------------------------------------------------
# The task says: NEVER use the computer clock for business dates.
APP_TODAY: date = date.fromisoformat(os.getenv("APP_TODAY", "2026-07-01"))

# ---- LLM --------------------------------------------------------------------
# groq | openai | gemini | anthropic | ollama | any OpenAI-compatible server (LLM_BASE_URL)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").strip().lower()
LLM_MODEL = os.getenv("LLM_MODEL", "").strip()          # empty -> provider default
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").strip()    # empty -> provider default
# Only used for reasoning models such as openai/gpt-oss-*: low | medium | high
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low").strip().lower()
# Optional, OFF by default: on Groq + openai/gpt-oss-120b, send the model's own `reasoning`
# back (unchanged) on the assistant tool-call message of the next request in the SAME turn,
# as OpenAI's gpt-oss guidance recommends. Groq does not document this field on input messages.
LLM_REASONING_PASSTHROUGH = env_flag("LLM_REASONING_PASSTHROUGH", default=False)
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "20"))
# The PDF says: reply within 30 seconds. The tool loop stops calling the LLM
# once this many seconds have passed and answers politely instead.
REPLY_DEADLINE_SECONDS = float(os.getenv("REPLY_DEADLINE_SECONDS", "25"))

# ---- Agent limits -----------------------------------------------------------
MAX_TOOL_CALLS = int(os.getenv("MAX_TOOL_CALLS", "6"))   # per customer message
MAX_HISTORY_MESSAGES = int(os.getenv("MAX_HISTORY_MESSAGES", "20"))
POLICY_TOP_K = int(os.getenv("POLICY_TOP_K", "4"))
