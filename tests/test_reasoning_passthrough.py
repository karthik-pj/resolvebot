"""
Optional GPT-OSS reasoning passthrough (LLM_REASONING_PASSTHROUGH, OFF by default).

When ON, and only for provider=groq + model=openai/gpt-oss-120b, the model's own `reasoning`
string is sent back UNCHANGED on the assistant tool-call echo inside the same turn. It must never
reach session history, API responses or logs.

The REAL app.llm.LLM class is used; only the network call is replaced by a recorder that keeps a
deep copy of every request payload that would have been sent.
"""
import copy
import json
import logging
from types import SimpleNamespace as NS

import pytest

from app import config
from app.llm import LLM
from tests.test_api_flow import client  # noqa: F401

SECRET = "  REASONING-SECRET-7731: need SS-10512 data\n→ call get_orders, then answer.  "   # odd spacing on purpose
SECRET_2 = "REASONING-SECRET-2: now search the delay policy."
MARKERS = ("REASONING-SECRET-7731", "REASONING-SECRET-2", "REASONING-SECRET-FINAL")


def tool_reply(i, name, args, reasoning=...):
    msg = NS(content=None, tool_calls=[NS(id=f"call_{i}", type="function",
                                          function=NS(name=name, arguments=json.dumps(args)))])
    if reasoning is not ...:                       # ... = attribute absent (like a provider without it)
        msg.reasoning = reasoning
    return NS(choices=[NS(message=msg)])


def final_reply(answer, reasoning=None):
    msg = NS(tool_calls=None, reasoning=reasoning,
             content=json.dumps({"route": "answer", "answer": answer, "citations": []}))
    return NS(choices=[NS(message=msg)])


@pytest.fixture()
def recorder(client, monkeypatch, caplog):
    """(post, sent, script, configure) - sent[i] is the payload of the i-th LLM request."""
    import main
    c, _fake, db = client
    monkeypatch.setenv("GROQ_API_KEY", "gsk_TEST_ONLY")
    llm = LLM()
    sent, script = [], []

    def create(**kwargs):
        sent.append(copy.deepcopy(kwargs))
        return script.pop(0)

    llm.client.chat.completions.create = create
    monkeypatch.setattr(main.agent, "llm", llm)
    caplog.set_level(logging.DEBUG)

    def configure(flag, provider="groq", model="openai/gpt-oss-120b"):
        monkeypatch.setattr(config, "LLM_REASONING_PASSTHROUGH", flag)
        monkeypatch.setattr(config, "LLM_PROVIDER", provider)
        monkeypatch.setattr(llm, "model", model)

    def post(sid, msg, cid="C1009"):
        r = c.post("/chat", headers={"X-Customer-Id": cid}, json={"session_id": sid, "message": msg})
        return r

    return post, sent, script, configure


def has_reasoning(payload) -> bool:
    """True if any message in the request carries a `reasoning` field. (Only the messages are
    checked: the request also has the unrelated extra_body {"reasoning_effort": ...}.)"""
    return any("reasoning" in m for m in payload["messages"])


def echo_of(payload):
    """The assistant tool-call echo inside a request payload (there is one per earlier tool step)."""
    echoes = [m for m in payload["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert echoes, "expected an assistant tool-call echo in this request"
    return echoes


# --------------------------------------------------------------------------- default / flag OFF
def test_flag_is_off_by_default(monkeypatch):
    monkeypatch.delenv("LLM_REASONING_PASSTHROUGH", raising=False)
    assert config.env_flag("LLM_REASONING_PASSTHROUGH") is False
    for value, expected in [("true", True), ("1", True), ("ON", True), ("yes", True),
                            ("false", False), ("0", False), ("off", False), ("", False), ("maybe", False)]:
        monkeypatch.setenv("LLM_REASONING_PASSTHROUGH", value)
        assert config.env_flag("LLM_REASONING_PASSTHROUGH") is expected, value


def test_flag_off_request_payload_is_unchanged(recorder):
    post, sent, script, configure = recorder
    configure(flag=False)                                     # Groq + gpt-oss-120b, but flag OFF
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=SECRET),
                 final_reply("In transit.")]
    assert post("off-1", "Where is order SS-10512?").json()["answer"] == "In transit."
    # exactly the echo the code produced before this feature
    assert echo_of(sent[1]) == [{"role": "assistant", "content": "",
                                 "tool_calls": [{"id": "call_1", "type": "function",
                                                 "function": {"name": "get_orders",
                                                              "arguments": '{"order_id": "SS-10512"}'}}]}]
    assert not any(has_reasoning(p) for p in sent)
    assert sent[1]["extra_body"] == {"reasoning_effort": config.LLM_REASONING_EFFORT}   # unrelated, unchanged
    assert set(sent[1]) == {"model", "messages", "temperature", "tools", "tool_choice", "extra_body", "timeout"}


# --------------------------------------------------------------------------- flag ON
def test_flag_on_passes_reasoning_unchanged(recorder):
    post, sent, script, configure = recorder
    configure(flag=True)
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=SECRET),
                 tool_reply(2, "search_policy", {"query": "shipping delays"}, reasoning=SECRET_2),
                 final_reply("In transit.", reasoning="REASONING-SECRET-FINAL")]
    assert post("on-1", "Where is order SS-10512?").json()["answer"] == "In transit."
    assert len(sent) == 3
    assert not has_reasoning(sent[0])                                       # nothing to pass yet
    assert [e.get("reasoning") for e in echo_of(sent[1])] == [SECRET]        # byte-for-byte unchanged
    assert [e.get("reasoning") for e in echo_of(sent[2])] == [SECRET, SECRET_2]
    for payload in sent:                                                    # only on tool-call echoes
        for m in payload["messages"]:
            if "reasoning" in m:
                assert m["role"] == "assistant" and m["tool_calls"]


@pytest.mark.parametrize("reasoning", [..., None, "", "   ", "\n\t", 42, ["a"], {"text": "x"}],
                         ids=["absent", "none", "empty", "spaces", "whitespace", "int", "list", "dict"])
def test_missing_empty_or_non_string_reasoning_is_omitted(recorder, reasoning):
    post, sent, script, configure = recorder
    configure(flag=True)
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=reasoning),
                 final_reply("In transit.")]
    post("miss-1", "Where is order SS-10512?")
    assert all("reasoning" not in m for m in sent[1]["messages"])


@pytest.mark.parametrize("provider", ["openai", "gemini", "anthropic", "ollama"])
def test_non_groq_provider_omits_reasoning(recorder, provider):
    post, sent, script, configure = recorder
    configure(flag=True, provider=provider)
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=SECRET),
                 final_reply("In transit.")]
    post("prov-1", "Where is order SS-10512?")
    assert not any(has_reasoning(p) for p in sent)


@pytest.mark.parametrize("model", ["openai/gpt-oss-20b", "llama-3.3-70b-versatile", "qwen/qwen3.8-27b",
                                   "OPENAI/GPT-OSS-120B", "openai/gpt-oss-120b-preview"])
def test_non_gpt_oss_120b_model_omits_reasoning(recorder, model):
    post, sent, script, configure = recorder
    configure(flag=True, model=model)
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=SECRET),
                 final_reply("In transit.")]
    post("model-1", "Where is order SS-10512?")
    assert all("reasoning" not in m for p in sent for m in p["messages"])


# --------------------------------------------------------------------------- no leakage
def test_reasoning_never_leaks_to_response_history_or_logs(recorder, caplog):
    import main
    post, sent, script, configure = recorder
    configure(flag=True)
    script[:] = [tool_reply(1, "get_orders", {"order_id": "SS-10512"}, reasoning=SECRET),
                 final_reply("In transit.", reasoning="REASONING-SECRET-FINAL")]
    r = post("leak-1", "Where is order SS-10512?")
    assert [e.get("reasoning") for e in echo_of(sent[1])] == [SECRET]       # it WAS used in the request

    # second message in the same chat: the earlier reasoning must not come back via history
    script[:] = [final_reply("You're welcome.")]
    r2 = post("leak-1", "thanks")
    session = main.sessions.get_or_create("leak-1", "C1009")
    stored = json.dumps(session.history, ensure_ascii=False)
    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    next_request = json.dumps(sent[-1], ensure_ascii=False)
    for marker in MARKERS:
        assert marker not in r.text and marker not in r2.text, "leaked into an API response"
        assert marker not in stored, "leaked into session history"
        assert marker not in logged, "leaked into application logs"
        assert marker not in next_request, "leaked into the next turn's request"


def test_reasoning_never_leaks_through_proposal_and_confirmation(recorder, caplog):
    """Proposal turn (tool step with reasoning), then the confirmed 'yes' write."""
    import main
    post, sent, script, configure = recorder
    configure(flag=True)
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    script[:] = [tool_reply(1, "create_return_request", args, reasoning=SECRET),
                 final_reply("You can return it.")]
    r1 = post("leak-2", "Return the speaker from SS-10458, I changed my mind.")
    assert r1.json()["pending_confirmation"] is True
    r2 = post("leak-2", "yes")
    assert r2.json()["tool_calls"][0]["status"] == "success"
    session = main.sessions.get_or_create("leak-2", "C1009")
    everything = r1.text + r2.text + json.dumps(session.history) + json.dumps(session.pending) + \
        "\n".join(rec.getMessage() for rec in caplog.records)
    assert "REASONING-SECRET-7731" not in everything
