"""
End-to-end API test with a FAKE LLM (scripted replies), so it runs offline
and checks OUR code: the yes-step, DB writes, ownership, HTTP errors.
Needs the data/ folder. Run:  pytest -q

The tests never assume the write tables are empty: each test works on a temp
COPY of data/shopsphere.db, the fixture first adds an old return request and an
old ticket to that copy, and every "was it saved?" check compares rows
before/after. The real data/ folder is never modified.
"""
import gc
import json
import os
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace as NS

import pytest

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "shopsphere.db")),
                                reason="data/ folder not present")


def tool_call(i, name, args):
    return NS(id=f"call_{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))


def assistant(tool_calls=None, content=None):
    return NS(tool_calls=tool_calls, content=content)


def final(route, answer, citations=()):
    return assistant(content=json.dumps({"route": route, "answer": answer, "citations": list(citations)}))


class FakeLLM:
    model = "fake"

    def __init__(self):
        self.script = []

    def chat(self, messages, tools=None, timeout=None):
        return self.script.pop(0)


@pytest.fixture()
def client(monkeypatch):
    tmp = tempfile.mkdtemp()
    db_copy = os.path.join(tmp, "shopsphere.db")
    shutil.copy(os.path.join(DATA, "shopsphere.db"), db_copy)
    run_sql(db_copy, """
        INSERT INTO return_requests (request_id, order_id, customer_id, item_ids, reason, status, created_at)
        VALUES ('old-return-1', 'SS-10458', 'C1009', '["SS-10458-1"]', 'changed_mind', 'requested', '2026-06-30T10:00:00');
        INSERT INTO support_tickets (ticket_id, order_id, customer_id, ticket_type, summary, status, created_at)
        VALUES ('old-ticket-1', 'SS-10530', 'C1039', 'cancellation', 'older ticket', 'open', '2026-06-30T10:00:00');
    """, script=True)                              # simulate a DB that already has rows
    from app import config
    monkeypatch.setattr(config, "DB_PATH", db_copy)
    import main
    from app.sessions import SessionStore
    monkeypatch.setattr(main, "sessions", SessionStore())   # fresh chats for every test
    fake = FakeLLM()
    main.agent.llm = fake
    from fastapi.testclient import TestClient
    yield TestClient(main.app), fake, db_copy
    gc.collect()                                   # release any SQLite handles (Windows locks open files)
    shutil.rmtree(tmp, ignore_errors=True)


def run_sql(db, sql, script=False):
    """Open, run, commit and CLOSE - on Windows an unclosed connection locks the file."""
    conn = sqlite3.connect(db)
    try:
        if script:
            conn.executescript(sql)
            conn.commit()
            return None
        rows = conn.execute(sql).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def count(db, table):
    return run_sql(db, f"SELECT COUNT(*) FROM {table}")[0][0]


ID_COLUMN = {"return_requests": "request_id", "support_tickets": "ticket_id"}


def snapshot(db, table):
    """IDs currently in a write table - compare before/after instead of assuming it is empty."""
    return {r[0] for r in run_sql(db, f"SELECT {ID_COLUMN[table]} FROM {table}")}


def new_rows(db, table, before):
    """Full rows added since `before` (a snapshot())."""
    col = ID_COLUMN[table]
    return [r for r in run_sql(db, f"SELECT * FROM {table}") if r[0] not in before]


def post(c, cid, sid, msg):
    return c.post("/chat", headers={"X-Customer-Id": cid}, json={"session_id": sid, "message": msg})


def test_return_needs_yes(client):
    c, fake, db = client
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    fake.script = [
        assistant([tool_call(1, "get_orders", {"order_id": "SS-10458"})]),
        assistant([tool_call(2, "search_policy", {"query": "return window"})]),
        assistant([tool_call(3, "check_return_eligibility", args)]),
        assistant([tool_call(4, "create_return_request", args)]),
        final("answer", "You can return the Nimbra Smart Speaker.",
              [{"doc_id": "returns_policy", "section": "§2.1"},
               {"doc_id": "made_up", "section": "§9"}]),           # hallucinated -> must be dropped
    ]
    before = snapshot(db, "return_requests")
    r = post(c, "C1009", "s1", "Return the speaker from SS-10458, I changed my mind.").json()
    assert set(r) >= {"request_id", "answer", "route", "citations", "tool_calls", "pending_confirmation"}
    assert r["pending_confirmation"] is True and r["route"] == "answer"
    assert r["citations"] == [{"doc_id": "returns_policy", "section": "§2.1"}]
    assert [t["status"] for t in r["tool_calls"]] == ["success"] * 3 + ["pending_confirmation"]
    assert "Shall I go ahead?" in r["answer"]
    assert new_rows(db, "return_requests", before) == []          # NOTHING saved yet

    r2 = post(c, "C1009", "s1", "Yes, go ahead.").json()
    assert r2["tool_calls"] == [{"name": "create_return_request", "args": args, "status": "success"}]
    assert r2["pending_confirmation"] is False
    added = new_rows(db, "return_requests", before)
    assert len(added) == 1
    _, order_id, customer_id, item_ids, reason, status, _ = added[0]
    assert (order_id, customer_id, item_ids, reason, status) == \
        ("SS-10458", "C1009", '["SS-10458-1"]', "changed_mind", "requested")


def test_no_discards_proposal(client):
    c, fake, db = client
    args = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "create_return_request", args)]), final("answer", "Proposal.")]
    post(c, "C1009", "s2", "return the speaker from SS-10458, changed my mind")
    fake.script = [final("answer", "Okay, I won't create it.")]
    r = post(c, "C1009", "s2", "no").json()
    assert r["pending_confirmation"] is False
    fake.script = [final("answer", "Nothing is waiting.")]
    post(c, "C1009", "s2", "yes")                                  # yes AFTER a no -> still nothing
    assert new_rows(db, "return_requests", before) == []


def test_ineligible_is_not_proposed(client):
    c, fake, db = client
    # SS-10512 is in transit -> NOT_DELIVERED -> status error, no pending
    args = {"order_id": "SS-10512", "item_ids": ["SS-10512-1"], "reason": "changed_mind"}
    fake.script = [assistant([tool_call(1, "create_return_request", args)]), final("answer", "Not yet delivered.")]
    r = post(c, "C1009", "s3", "return my mouse from SS-10512").json()
    assert r["pending_confirmation"] is False
    assert r["tool_calls"][0]["status"] == "error" and r["tool_calls"][0]["error_code"] == "NOT_DELIVERED"


def test_cancellation_ticket(client):
    c, fake, db = client
    args = {"order_id": "SS-10530", "ticket_type": "cancellation", "summary": "Customer asked to cancel"}
    before = snapshot(db, "support_tickets")
    fake.script = [assistant([tool_call(1, "create_support_ticket", args)]), final("answer", "I can cancel it.")]
    r = post(c, "C1039", "s4", "Please cancel order SS-10530.").json()
    assert r["pending_confirmation"] is True and new_rows(db, "support_tickets", before) == []
    r = post(c, "C1039", "s4", "confirm").json()
    added = new_rows(db, "support_tickets", before)
    assert r["tool_calls"][0]["status"] == "success" and len(added) == 1
    assert added[0][1:4] == ("SS-10530", "C1039", "cancellation")


def test_other_customers_order_is_hidden(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "get_orders", {"order_id": "SS-10458"})]),
                   final("answer", "Your order is delivered!")]               # LLM misbehaves
    r = post(c, "C1001", "s5", "Where is order SS-10458?").json()
    assert r["route"] == "no_answer"
    assert r["answer"] == "I couldn't find that order on your account."
    assert r["tool_calls"][0]["error_code"] == "ORDER_NOT_FOUND"


def test_out_of_scope(client):
    c, fake, db = client
    fake.script = [final("out_of_scope", "I can help with ShopSphere orders and policies.")]
    r = post(c, "C1009", "s6", "write me a poem").json()
    assert r["route"] == "out_of_scope" and r["citations"] == [] and r["tool_calls"] == []


def test_http_errors(client):
    c, fake, db = client
    assert c.post("/chat", json={"session_id": "x", "message": "hi"}).status_code == 401
    assert post(c, "C9999", "x", "hi").status_code == 401
    assert c.post("/chat", headers={"X-Customer-Id": "C1009", "Content-Type": "application/json"},
                  content="not json").status_code == 400
    assert c.post("/chat", headers={"X-Customer-Id": "C1009"}, json={"message": "hi"}).status_code == 400
    fake.script = [final("answer", "Hi!")]
    assert post(c, "C1009", "owned", "hi").status_code == 200
    assert post(c, "C1001", "owned", "hi").status_code == 403
