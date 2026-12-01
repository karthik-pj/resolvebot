"""
llm.py - one small wrapper so the rest of the code doesn't care which provider
is used. Groq, OpenAI, Ollama, Google Gemini and Anthropic all offer the OpenAI
"chat completions with tools" protocol, so a single client (the `openai`
package) covers all of them. Switch with LLM_PROVIDER + the matching API key.
"""
import contextvars
import logging
import os
import re
import time

from openai import OpenAI, RateLimitError

from app import config

log = logging.getLogger("resolvebot")

PROVIDERS = {
    #  provider  : (base_url,                                                  api-key env vars,                   default model)
    "groq":      ("https://api.groq.com/openai/v1",                            ("GROQ_API_KEY",),                  "openai/gpt-oss-120b"),
    "openai":    (None,                                                        ("OPENAI_API_KEY",),                "gpt-4o-mini"),
    "gemini":    ("https://generativelanguage.googleapis.com/v1beta/openai/",  ("GOOGLE_API_KEY", "GEMINI_API_KEY"), "gemini-2.5-flash"),
    "anthropic": ("https://api.anthropic.com/v1/",                             ("ANTHROPIC_API_KEY",),             "claude-sonnet-4-5"),
    "ollama":    ("http://localhost:11434/v1",                                 ("OLLAMA_API_KEY",),                "qwen2.5:7b"),
}
PROVIDERS["google"] = PROVIDERS["gemini"]       # alias

# ---------------------------------------------------------------------------
# Request-scoped count of requests sent to the LLM provider.
# A ContextVar is per request: FastAPI runs each chat in a worker thread with
# its own copy of the context, so concurrent chats never share a counter.
# The agent starts it at the top of every chat and resets it in `finally`.
# ---------------------------------------------------------------------------
_llm_calls: contextvars.ContextVar[list | None] = contextvars.ContextVar("llm_calls", default=None)


def start_llm_call_count() -> contextvars.Token:
    """Begin counting for the current request. Returns a token for stop_llm_call_count()."""
    return _llm_calls.set([0])


def llm_call_count() -> int:
    box = _llm_calls.get()
    return box[0] if box is not None else 0


def stop_llm_call_count(token: contextvars.Token) -> None:
    _llm_calls.reset(token)


def _count_llm_call() -> None:
    box = _llm_calls.get()
    if box is not None:
        box[0] += 1


def _api_key(env_names: tuple[str, ...]) -> str:
    for name in (*env_names, "LLM_API_KEY"):
        if os.getenv(name):
            return os.getenv(name)
    return "missing-key"                         # Ollama needs no key; others fail with a clear 401


class LLM:
    def __init__(self):
        base_url, key_envs, default_model = PROVIDERS.get(config.LLM_PROVIDER, (None, (), ""))
        self.model = config.LLM_MODEL or default_model
        self.client = OpenAI(
            base_url=config.LLM_BASE_URL or base_url,
            api_key=_api_key(key_envs),
            timeout=config.LLM_TIMEOUT_SECONDS,
            max_retries=0,                       # retries would break the 30-second reply limit
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None, timeout: float | None = None):
        """Returns the assistant message object (has .content and .tool_calls).
        `timeout` = seconds left before the reply deadline; every wait stays inside it.
        On HTTP 429 (rate limit) we wait the time the provider asks for, if it still fits."""
        kwargs = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if "gpt-oss" in self.model:
            # gpt-oss "thinks" before answering; low effort = far fewer tokens and faster replies.
            kwargs["extra_body"] = {"reasoning_effort": config.LLM_REASONING_EFFORT}
        deadline = time.monotonic() + (timeout if timeout is not None else config.LLM_TIMEOUT_SECONDS)
        while True:
            left = deadline - time.monotonic()
            kwargs["timeout"] = max(1.0, min(left, config.LLM_TIMEOUT_SECONDS))
            try:
                _count_llm_call()                    # every request actually sent (incl. 429 retries)
                resp = self.client.chat.completions.create(**kwargs)
                return resp.choices[0].message
            except RateLimitError as exc:
                wait = _retry_after(exc)
                if wait is None or wait + 2 > deadline - time.monotonic():
                    raise                            # no time left - let the agent answer politely
                log.info("Rate limited by the LLM provider, waiting %.1fs", wait)
                time.sleep(wait)


def _retry_after(exc: RateLimitError) -> float | None:
    """Seconds to wait: the Retry-After header, or 'try again in 4.5s / 750ms' in the message."""
    headers = getattr(getattr(exc, "response", None), "headers", None) or {}
    try:
        if headers.get("retry-after"):
            return float(headers["retry-after"]) + 0.5
    except ValueError:
        pass
    m = re.search(r"try again in\s*([\d.]+)\s*(ms|s)", str(exc))
    if not m:
        return None
    value = float(m.group(1))
    return (value / 1000 if m.group(2) == "ms" else value) + 0.5
