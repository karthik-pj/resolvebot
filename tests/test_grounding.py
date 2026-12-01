"""
G1 / G2 / G3 - invalid tool-call recovery must never produce ungrounded order answers or false
success claims (audit cases A-F), and the recovery path is logged without sensitive data.

Uses the REAL app.llm.LLM class; only the network call is scripted (see test_logging.py).
A Groq 400 for an invented tool ('answer' / 'json') is simulated with the payload Groq puts in
`failed_generation`.
"""
import json
import logging

import httpx
import openai
import pytest

from app.agent import NO_WRITE_TEXT, UNGROUNDED_TEXT
from tests.test_api_flow import client, new_rows, snapshot  # noqa: F401
from tests.test_logging import GROQ_URL, call, final, real_llm, reply, summary_for  # noqa: F401

SPEAKER = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}   # C1009


def invented(payload=None, name="answer"):
    """Groq's 400 when the model calls a tool we never sent. payload -> failed_generation."""
    body = {"error": {"code": "tool_use_failed"}}
    if payload is not None:
        body["error"]["failed_generation"] = payload
    return openai.BadRequestError(f"Tool call validation failed: attempted to call tool '{name}' "
                                  "which was not in request.tools",
                                  response=httpx.Response(400, request=GROQ_URL), body=body)


def wrapped(route, answer, citations=()):
    """failed_generation that holds our final JSON inside the invented tool call."""
    return json.dumps({"name": "answer", "arguments": json.dumps(
        {"route": route, "answer": answer, "citations": list(citations)})})


def post(c, sid, msg, cid="C1009"):
    return c.post("/chat", headers={"X-Customer-Id": cid}, json={"session_id": sid, "message": msg}).json()


def recovery_paths(caplog):
    return [r.getMessage().split("=", 1)[1] for r in caplog.records
            if r.getMessage().startswith("invalid_tool_recovery=")]


# --------------------------------------------------------------------------- audit cases A-F
def test_A_grounded_reply_after_tools_is_kept(real_llm, caplog):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10512"})]),
                 invented(wrapped("answer", "SS-10512 is in transit, expected 3 July 2026."))]
    r = post(c, "ga", "Where is order SS-10512?")
    assert r["answer"] == "SS-10512 is in transit, expected 3 July 2026."
    assert [t["name"] for t in r["tool_calls"]] == ["get_orders"]
    assert recovery_paths(caplog) == ["failed_generation"]


def test_B_first_call_invented_tool_gives_no_order_claim(real_llm, caplog):
    c, llm, script, db = real_llm
    script[:] = [invented(wrapped("answer", "Your order SS-10512 was delivered yesterday."))]
    r = post(c, "gb", "Where is order SS-10512?")
    assert r["answer"] == UNGROUNDED_TEXT and r["route"] == "answer"
    assert "delivered" not in r["answer"] and r["tool_calls"] == [] and r["citations"] == []
    assert recovery_paths(caplog) == ["failed_generation"]


def test_C_false_success_claim_without_write_is_replaced(real_llm):
    c, llm, script, db = real_llm
    before = snapshot(db, "return_requests")
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10458"})]),
                 invented(wrapped("answer", "Done! I have created your return request."))]
    r = post(c, "gc", "Return the speaker from SS-10458, I changed my mind.")
    assert r["answer"] == NO_WRITE_TEXT and r["pending_confirmation"] is False
    assert "created your" not in r["answer"]
    assert new_rows(db, "return_requests", before) == []


def test_D_false_claim_with_proposal_becomes_python_proposal_text(real_llm):
    c, llm, script, db = real_llm
    before = snapshot(db, "return_requests")
    script[:] = [reply([call(1, "check_return_eligibility", SPEAKER)]),
                 invented(wrapped("answer", "Done! I have created your return request."))]
    r = post(c, "gd", "Return the speaker from SS-10458, I changed my mind.")
    assert r["pending_confirmation"] is True
    assert r["answer"].startswith("You can return Nimbra Smart Speaker (SS-10458-1) from order SS-10458")
    assert r["answer"].count("Shall I go ahead?") == 1 and "Done" not in r["answer"]
    assert new_rows(db, "return_requests", before) == []
    # the legitimate confirmed-yes flow is unchanged: its success text comes from a REAL write
    r2 = post(c, "gd", "yes")
    added = new_rows(db, "return_requests", before)
    assert len(added) == 1 and r2["tool_calls"][0]["status"] == "success"
    assert r2["answer"].startswith("Done! I've created your return request") and added[0][0] in r2["answer"]


def test_E_retry_without_tools_still_gives_no_order_claim(real_llm, caplog):
    c, llm, script, db = real_llm
    script[:] = [invented("<|channel|>commentary to=json", name="json"),
                 final("answer", "Your order SS-10512 was delivered yesterday.")]
    r = post(c, "ge", "Where is order SS-10512?")
    assert r["answer"] == UNGROUNDED_TEXT and r["tool_calls"] == []
    assert recovery_paths(caplog) == ["retry_without_tools"]
    assert summary_for(caplog, r["request_id"])["llm_calls"] == "2"


def test_F_other_customers_order_without_tools_reveals_nothing(real_llm):
    """C1009 asks about SS-10521, which belongs to C1027. The model invents a status on its
    first call (no tool ran)."""
    c, llm, script, db = real_llm
    script[:] = [invented(wrapped("answer", "Order SS-10521 is out for delivery today."))]
    r = post(c, "gf", "Where is order SS-10521?")
    assert r["answer"] == UNGROUNDED_TEXT
    for leak in ("out for delivery", "delivered", "SS-10521", "C1027"):
        assert leak not in r["answer"]


# --------------------------------------------------------------------------- cross-customer isolation
@pytest.mark.parametrize("model_text", ["Order SS-10521 is out for delivery today.",
                                        "Done! I have created your return request for SS-10521."])
def test_other_customers_order_with_tool_gives_exact_not_found(real_llm, model_text):
    c, llm, script, db = real_llm
    before = snapshot(db, "return_requests")
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10521"})]),
                 invented(wrapped("answer", model_text))]
    r = post(c, "gi", "Where is order SS-10521?")
    assert r["route"] == "no_answer" and r["answer"] == "I couldn't find that order on your account."
    assert r["tool_calls"][0]["error_code"] == "ORDER_NOT_FOUND"
    assert new_rows(db, "return_requests", before) == []


def test_other_customer_cannot_see_order_via_any_tool(real_llm):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "check_return_eligibility", {"order_id": "SS-10521", "item_ids": ["SS-10521-1"],
                                                             "reason": "changed_mind"})]),
                 final("answer", "Order SS-10521 can be returned until 20 July.")]
    r = post(c, "gj", "Can I return SS-10521?")
    assert r["answer"] == "I couldn't find that order on your account." and r["citations"] == []


# --------------------------------------------------------------------------- preserved flows
def test_clarify_without_tools_is_allowed(real_llm):
    c, llm, script, db = real_llm
    script[:] = [final("clarify", "Which order is the charger from?")]
    r = post(c, "gk", "I want to return my charger")
    assert (r["route"], r["answer"]) == ("clarify", "Which order is the charger from?")


def test_greeting_and_out_of_scope_without_tools_are_allowed(real_llm):
    c, llm, script, db = real_llm
    script[:] = [final("answer", "Hello! How can I help with your ShopSphere orders?")]
    assert post(c, "gl", "hi")["answer"].startswith("Hello!")
    script[:] = [final("out_of_scope", "I can only help with ShopSphere orders and policies.")]
    assert post(c, "gm", "What's the weather in Chennai?")["route"] == "out_of_scope"


def test_policy_answer_with_search_is_kept(real_llm):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "search_policy", {"query": "return window days"})]),
                 final("answer", "You have 30 days from delivery.", [{"doc_id": "returns_policy", "section": "§2.1"}])]
    r = post(c, "gn", "How many days do I have to return something?")
    assert r["answer"] == "You have 30 days from delivery." and r["citations"]


def test_real_cancelled_status_is_not_mistaken_for_a_claim(real_llm):
    c, llm, script, db = real_llm
    script[:] = [reply([call(1, "get_orders", {"order_id": "SS-10117"})]),
                 final("answer", "Your order SS-10117 has been cancelled.")]
    r = post(c, "go", "What happened to order SS-10117?", cid="C1010")
    assert r["answer"] == "Your order SS-10117 has been cancelled."


def test_normal_proposal_text_is_kept(real_llm):
    c, llm, script, db = real_llm
    before = snapshot(db, "return_requests")
    script[:] = [reply([call(1, "create_return_request", SPEAKER)]),
                 final("answer", "You can return the Nimbra Smart Speaker within the return window.")]
    r = post(c, "gp", "Return the speaker from SS-10458, I changed my mind.")
    assert r["answer"] == "You can return the Nimbra Smart Speaker within the return window. Shall I go ahead?"
    assert r["pending_confirmation"] is True and new_rows(db, "return_requests", before) == []


# --------------------------------------------------------------------------- G3 logging
def test_recovery_log_paths_and_no_sensitive_data(real_llm, caplog, monkeypatch):
    from app import config
    c, llm, script, db = real_llm
    script[:] = [invented(wrapped("answer", "Order SS-10521 is out for delivery today. Secret 5a7c."))]
    post(c, "private-sess-91", "Where is order SS-10521? my phone 9876543210")
    monkeypatch.setattr(config, "REPLY_DEADLINE_SECONDS", 2.5)       # leaves < 2 s after the first call
    import time

    def slow_invented(kwargs):
        time.sleep(0.8)
        raise invented(None)

    script[:] = [slow_invented]
    post(c, "private-sess-92", "Where is order SS-10512?")
    assert recovery_paths(caplog) == ["failed_generation", "gave_up_no_time"]
    logged = "\n".join(r.getMessage() for r in caplog.records)
    for secret in ("SS-10521", "SS-10512", "9876543210", "private-sess-91", "C1009", "Secret 5a7c",
                   "out for delivery"):
        assert secret not in logged, f"log leaked: {secret}"
