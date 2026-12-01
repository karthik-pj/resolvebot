"""
Request-scoped LLM call counting + one summary log line per chat request.

These tests use the REAL app.llm.LLM class. Only the network call
(llm.client.chat.completions.create) is replaced by a scripted function, so
`llm_calls` is counted exactly where a request to Groq would be sent -
including 429 retries and the "retry without tools" recovery.
"""
import asyncio
import json
import logging
import re
import threading
from types import SimpleNamespace as NS

import httpx
import openai
import pytest

from app import llm as llm_module
from app.llm import LLM
from tests.test_api_flow import client, new_rows, snapshot  # noqa: F401

SUMMARY = re.compile(r"chat request_id=(?P<request_id>\S+) path=(?P<path>\S+) llm_calls=(?P<llm_calls>\d+) "
                     r"tool_calls=(?P<tool_calls>\d+) route=(?P<route>\S+) "
                     r"pending_confirmation=(?P<pending>true|false) elapsed_ms=(?P<ms>\d+)")
SPEAKER = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
FAKE_KEY = "gsk_TEST_SECRET_KEY_123456"
GROQ_URL = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


# --------------------------------------------------------------------------- helpers
def reply(tool_calls=None, content=None):
    """Shape of an OpenAI-SDK chat completion response."""
    return NS(choices=[NS(message=NS(tool_calls=tool_calls, content=content))])


def call(i, name, args):
    return NS(id=f"call_{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def final(route, answer, citations=()):
    return reply(content=json.dumps({"route": route, "answer": answer, "citations": list(citations)}))


def rate_limited():
    return openai.RateLimitError("Rate limit reached. Please try again in 1ms.",
                                 response=httpx.Response(429, request=GROQ_URL, headers={"retry-after": "0"}),
                                 body=None)


def invented_tool():
    return openai.BadRequestError("Tool call validation failed: attempted to call tool 'answer' "
                                  "which was not in request.tools",
                                  response=httpx.Response(400, request=GROQ_URL),
                                  body={"error": {"code": "tool_use_failed"}})


@pytest.fixture()
def real_llm(client, monkeypatch, caplog):
    """The real LLM class wired into the app; returns (client, llm, script, db)."""
    import main
    c, _fake, db = client
    monkeypatch.setenv("GROQ_API_KEY", FAKE_KEY)
    llm = LLM()
    script = []

    def create(**kwargs):                      # what would be sent to Groq
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step(kwargs) if callable(step) else step

    llm.client.chat.completions.create = create
    monkeypatch.setattr(main.agent, "llm", llm)
    caplog.set_level(logging.INFO, logger="resolvebot")
    return c, llm, script, db


def post(c, sid, msg, cid="C1009"):
    return c.post("/chat", headers={"X-Customer-Id": cid}, json={"session_id": sid, "message": msg}).json()


def summary_for(caplog, request_id):
    lines = [m for m in (SUMMARY.search(r.getMessage()) for r in caplog.records) if m]
    found = [m.groupdict() for m in lines if m["request_id"] == request_id]
    assert len(found) == 1, f"expected exactly one summary line for {request_id}, got {found}"
    return found[0]


def propose(c, script, sid):
    script[:] = [reply([call(1, "create_return_request", SPEAKER)]), final("answer", "I can create it.")]
    r = post(c, sid, "Return the speaker from SS-10458, I changed my mind.")
    assert r["pending_confirmation"] is True and script == []
    return r


# --------------------------------------------------------------------------- tests
def test_do_it_with_pending_proposal_logs_rejected_do_it_and_zero_llm_calls(real_llm, caplog):
    c, llm, script, db = real_llm
    before = snapshot(db, "return_requests")
    r1 = propose(c, script, "log1")
    s1 = summary_for(caplog, r1["request_id"])
    assert (s1["path"], s1["llm_calls"], s1["pending"]) == ("tool_loop", "2", "true")

    trap = [reply([call(2, "create_return_request", SPEAKER)]), final("answer", "Created!")]
    script[:] = list(trap)                       # used only if something calls Groq
    r2 = post(c, "log1", "just do it")
    s2 = summary_for(caplog, r2["request_id"])
    assert s2 == {**s2, "path": "rejected_do_it", "llm_calls": "0", "tool_calls": "0",
                  "route": "clarify", "pending": "false"}
    assert script == trap, "no request may reach the LLM for a rejected 'do it'"
    assert new_rows(db, "return_requests", before) == []


def test_normal_request_records_actual_number_of_llm_calls(real_llm, caplog):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10512"})]),
                 reply([call(2, "search_policy", {"query": "shipping delays"})]),
                 final("answer", "It is in transit.")]
    r = post(c, "log2", "Where is order SS-10512?")
    s = summary_for(caplog, r["request_id"])
    assert (s["path"], s["llm_calls"], s["tool_calls"], s["route"], s["pending"]) == \
        ("tool_loop", "3", "2", "answer", "false")
    assert int(s["ms"]) >= 0


def test_rate_limit_retry_is_counted(real_llm, caplog):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10512"})]),
                 rate_limited(),                  # 429 -> waits retry-after, sends again
                 final("answer", "It is in transit.")]
    r = post(c, "log3", "Where is order SS-10512?")
    assert r["answer"] == "It is in transit."
    assert summary_for(caplog, r["request_id"])["llm_calls"] == "3"


def test_recovery_retry_without_tools_is_counted(real_llm, caplog):
    c, llm, script, db = real_llm
    seen_tools = []

    def final_without_tools(kwargs):
        seen_tools.append("tools" in kwargs)
        return final("answer", "You have 30 days.")

    script[:] = [reply([call(1, "search_policy", {"query": "return window"})]),
                 invented_tool(),                 # 400 'answer' tool, no payload -> retry WITHOUT tools
                 final_without_tools]
    r = post(c, "log4", "How many days to return?")
    assert r["answer"] == "You have 30 days." and seen_tools == [False]
    assert summary_for(caplog, r["request_id"])["llm_calls"] == "3"


def test_summary_log_contains_no_sensitive_request_data(real_llm, caplog):
    c, llm, script, db = real_llm
    session_id = "private-session-7f3a9"
    message = "Return the speaker from SS-10458, I changed my mind. My phone is 9876543210"
    answer = "Unique answer text 4b8e1d for the customer."
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10458"})]),
                 reply([call(2, "check_return_eligibility", SPEAKER)]),
                 final("answer", answer)]
    r = post(c, session_id, message)
    assert r["answer"].startswith("Unique answer text")
    logged = "\n".join(rec.getMessage() for rec in caplog.records)
    assert summary_for(caplog, r["request_id"])
    for secret in [message, "9876543210", "C1009", session_id, "SS-10458", "SS-10458-1",
                   "changed_mind", answer, FAKE_KEY, "Nimbra"]:
        assert secret not in logged, f"log leaked: {secret}"


def test_concurrent_requests_do_not_share_counters(real_llm, caplog):
    """Two chats run at the same time through the real ASGI app (worker threads).
    A barrier forces both to be inside an LLM call simultaneously."""
    import main
    c, llm, script, db = real_llm
    both_inside = threading.Barrier(2, timeout=10)
    plan = {"fast": [final("answer", "Fast reply.")],                                    # 1 call
            "slow": [reply([call(1, "get_orders", {"order_id": "SS-10512"})]),
                     reply([call(2, "search_policy", {"query": "delays"})]),
                     final("answer", "Slow reply.")]}                                     # 3 calls
    first_call = {"fast": True, "slow": True}
    lock = threading.Lock()

    def create(**kwargs):
        which = "fast" if "fast" in kwargs["messages"][-1]["content"] or any(
            m.get("content") == "fast question" for m in kwargs["messages"] if m["role"] == "user") else "slow"
        with lock:
            is_first, first_call[which] = first_call[which], False
        if is_first:
            both_inside.wait()                    # both requests are now counting at the same time
        with lock:
            return plan[which].pop(0)

    llm.client.chat.completions.create = create

    async def run_both():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            async def send(sid, cid, msg):
                r = await ac.post("/chat", headers={"X-Customer-Id": cid},
                                  json={"session_id": sid, "message": msg})
                return r.json()
            return await asyncio.gather(send("conc-fast", "C1001", "fast question"),
                                        send("conc-slow", "C1009", "slow question about SS-10512"))

    fast, slow = asyncio.run(run_both())
    assert (fast["answer"], slow["answer"]) == ("Fast reply.", "Slow reply.")
    assert summary_for(caplog, fast["request_id"])["llm_calls"] == "1"
    assert summary_for(caplog, slow["request_id"])["llm_calls"] == "3"


def test_counter_is_reset_after_every_request_including_exceptions(real_llm, caplog, monkeypatch):
    import main
    c, llm, script, db = real_llm

    def boom(*args, **kwargs):
        llm.chat([{"role": "user", "content": "x"}])      # one real (scripted) LLM call ...
        raise RuntimeError("unexpected failure")           # ... then the turn crashes

    script[:] = [final("answer", "ignored")]
    monkeypatch.setattr(main.agent, "_tool_loop", boom)
    r = post(c, "log7", "hello")
    assert r["answer"].startswith("Sorry, something went wrong")        # main.py's safe 200 reply
    errors = [m.groupdict() for m in (SUMMARY.search(x.getMessage()) for x in caplog.records) if m]
    assert errors[-1]["path"] == "error" and errors[-1]["llm_calls"] == "1"

    monkeypatch.undo()                                                    # restore _tool_loop (and env)
    monkeypatch.setattr(main.agent, "llm", llm)
    script[:] = [final("answer", "Fresh.")]
    r2 = post(c, "log8", "hello again")
    assert summary_for(caplog, r2["request_id"])["llm_calls"] == "1"     # starts from 0 again


def test_counter_is_reset_in_the_calling_context_after_success_and_exception(real_llm, monkeypatch):
    """Call agent.handle() directly in THIS thread (no worker-thread context copy), so a
    missing reset would leave the counter behind in this context."""
    import main
    from app.sessions import Session
    c, llm, script, db = real_llm
    customer = {"customer_id": "C1009", "full_name": "Test Customer"}
    assert llm_module._llm_calls.get() is None

    script[:] = [final("answer", "Hello.")]
    main.agent.handle(Session("direct-1", "C1009"), customer, "hello")
    assert llm_module._llm_calls.get() is None                   # reset after success

    def boom(*args, **kwargs):
        llm.chat([{"role": "user", "content": "x"}])
        raise RuntimeError("unexpected failure")

    script[:] = [final("answer", "ignored")]
    monkeypatch.setattr(main.agent, "_tool_loop", boom)
    with pytest.raises(RuntimeError):
        main.agent.handle(Session("direct-2", "C1009"), customer, "hello")
    assert llm_module._llm_calls.get() is None                   # reset after an exception
