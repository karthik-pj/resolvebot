"""
Extra end-to-end checks (fake LLM, copy of the real DB):
  * changed numbers in policy_parameters change the decision (reviewer check 4)
  * "just the power bank"-style change -> the old proposal is dropped, a new one is made
  * the reply deadline stops the loop politely
  * a DB without the optional columns still works
"""
import json

from app import config
from tests.test_api_flow import assistant, client, final, new_rows, post, run_sql, snapshot, tool_call  # noqa: F401


def test_return_window_comes_from_db(client):
    c, fake, db = client
    # SS-10458 was delivered 21 June 2026 -> 10 days before APP_TODAY (1 July 2026).
    run_sql(db, "UPDATE policy_parameters SET value='7' WHERE key='return_window_days'")
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    fake.script = [assistant([tool_call(1, "check_return_eligibility", args)]),
                   final("answer", "Sorry, too late.")]
    r = post(c, "C1009", "w1", "can I return the speaker from SS-10458? changed my mind").json()
    assert r["tool_calls"][0]["error_code"] == "RETURN_WINDOW_EXPIRED"


def test_changed_details_make_new_proposal(client):
    c, fake, db = client
    first = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "create_return_request", first)]), final("answer", "Proposal 1.")]
    assert post(c, "C1009", "p1", "return the speaker from SS-10458, changed my mind").json()["pending_confirmation"]

    seen = {}

    def spy(messages, tools=None, timeout=None):
        seen["notes"] = [m["content"] for m in messages if m["role"] == "system"]
        return fake.script.pop(0)

    fake.chat = spy
    fake.script = [assistant([tool_call(2, "create_return_request", dict(first, reason="defective"))]),
                   final("answer", "Proposal 2.")]
    r = post(c, "C1009", "p1", "actually it is broken, not changed mind").json()
    assert any("was NOT confirmed" in n and "SS-10458-1" in n for n in seen["notes"])
    assert r["pending_confirmation"] is True and new_rows(db, "return_requests", before) == []

    r = post(c, "C1009", "p1", "yes").json()
    added = new_rows(db, "return_requests", before)
    assert r["tool_calls"][0]["args"]["reason"] == "defective" and len(added) == 1 and added[0][4] == "defective"


def test_deadline_gives_polite_reply(client, monkeypatch):
    c, fake, db = client
    monkeypatch.setattr(config, "REPLY_DEADLINE_SECONDS", 0)
    r = post(c, "C1009", "d1", "where is SS-10512?").json()
    assert r["route"] == "answer" and "longer than expected" in r["answer"]


def test_db_without_optional_columns(client):
    c, fake, db = client
    run_sql(db, """
            CREATE TABLE s2 AS SELECT order_id, carrier, status, delivered_at, eta FROM shipments;
            DROP TABLE shipments; ALTER TABLE s2 RENAME TO shipments;
            CREATE TABLE i2 AS SELECT item_id, order_id, product_id, qty, unit_price, opened FROM order_items;
            DROP TABLE order_items; ALTER TABLE i2 RENAME TO order_items;
        """, script=True)                          # keep only the "main columns" listed in TASK.pdf
    fake.script = [assistant([tool_call(1, "get_orders", {"order_id": "SS-10512"})]),
                   final("answer", "It is on the way.")]
    r = post(c, "C1009", "o1", "where is SS-10512?").json()
    assert r["tool_calls"][0]["status"] == "success"


class FakeBadToolCall(Exception):
    """Mimics Groq's 400 when a model invents a tool called 'answer'."""
    def __init__(self, failed_generation=None):
        super().__init__("Error code: 400 - Tool call validation failed: attempted to call tool "
                         "'answer' which was not in request.tools")
        self.body = {"error": {"code": "tool_use_failed", "failed_generation": failed_generation}}


def test_invented_answer_tool_is_recovered(client):
    c, fake, db = client
    wrapped = json.dumps({"name": "answer", "arguments": json.dumps(
        {"route": "answer", "answer": "SS-10512 is in transit, expected 3 July 2026.", "citations": []})})
    script = [assistant([tool_call(1, "get_orders", {"order_id": "SS-10512"})]), FakeBadToolCall(wrapped)]

    def chat(messages, tools=None, timeout=None):
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    fake.chat = chat
    r = post(c, "C1009", "g1", "Where is order SS-10512?").json()
    assert "3 July 2026" in r["answer"] and r["tool_calls"][0]["name"] == "get_orders"


def test_invented_tool_without_payload_retries_without_tools(client):
    c, fake, db = client
    calls = []
    script = [assistant([tool_call(1, "get_orders", {"order_id": "SS-10512"})]), FakeBadToolCall(None),
              final("answer", "It is on the way.")]

    def chat(messages, tools=None, timeout=None):
        calls.append(tools)
        step = script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    fake.chat = chat
    r = post(c, "C1009", "g2", "Where is order SS-10512?").json()
    assert r["answer"] == "It is on the way." and calls[-1] is None      # retried with NO tools


def test_rate_limit_wait_is_parsed():
    from types import SimpleNamespace

    from app.llm import _retry_after
    exc = SimpleNamespace(response=SimpleNamespace(headers={}))
    exc.__str__ = None
    class E(Exception):
        response = SimpleNamespace(headers={})
    assert abs(_retry_after(E("Rate limit ... Please try again in 4.38s. Need more")) - 4.88) < 0.01
    assert abs(_retry_after(E("Please try again in 750ms.")) - 1.25) < 0.01
    assert _retry_after(E("no hint")) is None


def test_offer_becomes_proposal_when_customer_asked_for_return(client):
    """Model only OFFERED, but the customer asked us to do it -> Python makes the proposal."""
    c, fake, db = client
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "check_return_eligibility", args)]),
                   final("answer", "You can return it. Would you like me to create a return request?")]
    r = post(c, "C1009", "a1", "Return the speaker from SS-10458, I changed my mind.").json()
    assert r["pending_confirmation"] is True
    assert {"name": "create_return_request", "args": args, "status": "pending_confirmation"} in r["tool_calls"]
    assert r["citations"] == [{"doc_id": "returns_policy", "section": "§2.1"}]      # P1-1: cited by Python
    assert new_rows(db, "return_requests", before) == []
    assert post(c, "C1009", "a1", "Yes, go ahead.").json()["tool_calls"][0]["status"] == "success"
    assert len(new_rows(db, "return_requests", before)) == 1


def test_question_only_gets_an_offer(client):
    c, fake, db = client
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    fake.script = [assistant([tool_call(1, "check_return_eligibility", args)]),
                   final("answer", "Yes, you can. Want me to start it?")]
    r = post(c, "C1009", "a2", "Can I return the speaker from SS-10458? I changed my mind").json()
    assert r["pending_confirmation"] is False


def test_timeout_with_proposal_uses_python_text(client, monkeypatch):
    c, fake, db = client
    args = {"order_id": "SS-10530", "ticket_type": "cancellation", "summary": "cancel"}
    fake.script = [assistant([tool_call(1, "create_support_ticket", args)])]
    import time as _t
    real = _t.monotonic
    calls = {"n": 0}

    def fake_monotonic():                      # 2nd loop iteration looks "too late"
        calls["n"] += 1
        return real() + (100 if calls["n"] > 2 else 0)

    monkeypatch.setattr("app.agent.time.monotonic", fake_monotonic)
    r = post(c, "C1039", "t1", "Please cancel order SS-10530.").json()
    assert r["pending_confirmation"] is True
    assert r["answer"] == "I can open a cancellation ticket for order SS-10530. Shall I go ahead?"


def test_get_orders_accepts_null_order_id(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "get_orders", {"order_id": None, "status": None})]),
                   final("clarify", "Which charger?")]
    r = post(c, "C1024", "n1", "I want to return my charger").json()
    assert r["tool_calls"][0]["status"] == "success"


def test_guessed_reason_never_becomes_a_proposal(client):
    """'Return the speaker from SS-10458' gives NO reason; the model guessing one must not be proposed."""
    c, fake, db = client
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "check_return_eligibility", args)]),
                   final("answer", "It is eligible. Would you like me to create a return request?")]
    r = post(c, "C1009", "r1", "Return the speaker from SS-10458").json()
    assert r["pending_confirmation"] is False
    fake.script = [final("clarify", "Why are you returning it?")]
    post(c, "C1009", "r1", "just do it")
    assert new_rows(db, "return_requests", before) == []


def test_invented_email_is_removed_real_one_kept(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "search_policy", {"query": "contact support email"})]),
                   final("no_answer", "Not covered. Email support@shopsphere.com or support@shopsphere.example.com.")]
    r = post(c, "C1009", "e1", "Do you sell refurbished drones?").json()
    assert "support@shopsphere.com" not in r["answer"]
    assert "support@shopsphere.example.com" in r["answer"]


def test_only_one_closing_question():
    from app.agent import ASK
    import re
    a = "It is eligible. Would you like me to create a return request?"
    out = re.sub(r"[^.!?]*\?\s*$", "", a).rstrip() + " " + ASK
    assert out == "It is eligible. " + ASK


def test_response_says_utf8(client):
    c, fake, db = client
    fake.script = [final("answer", "Hi")]
    r = post(c, "C1009", "u1", "hi")
    assert r.headers["content-type"] == "application/json; charset=utf-8"


def test_root_opens_docs_and_chat_is_documented(client):
    c, fake, db = client
    r = c.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/docs"
    spec = c.get("/openapi.json").json()["paths"]["/chat"]["post"]
    assert any(p["name"] == "X-Customer-Id" for p in spec["parameters"])
    assert "requestBody" in spec
