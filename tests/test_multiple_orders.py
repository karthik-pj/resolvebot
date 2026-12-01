"""
Step 1 - multiple-order clarification guidance (prompt-based, NOT a Python guarantee).

Live finding: "Has my charger been delivered yet?" (C1024, three charger orders) was answered for
one order (SS-10503) without asking which one. Step 1 adds a note to get_orders LIST results that
contain more than one order, and broadens the prompt's ask-which-one rule to every request type.

All tests here use mocks only: load_orders / load_order / _order_for_llm are replaced, so no
database is opened.
"""
import hashlib
import inspect
import json
import re
from datetime import date
from types import SimpleNamespace

import pytest

from app import tools
from app.prompts import FINAL_ANSWER_NUDGE, build_system_prompt

CTX = SimpleNamespace(customer_id="C1024")          # get_orders only passes ctx through to the mocks
CHARGERS = [{"order_id": "SS-10503", "product": "Voltix 30W Car Charger"},
            {"order_id": "SS-10489", "product": "Nimbra 20W Fast Charger"},
            {"order_id": "SS-10471", "product": "Voltix 65W USB-C Charger"}]
SCHEMAS_SHA256_BEFORE_STEP_1 = "5d9bb45f3187bbd5667d98b0d89ab8f0f0bb0ecc30c44fc86deb5faab76ae081"
PROMPT = build_system_prompt(date(2026, 7, 1), "Test Customer")


@pytest.fixture()
def mocked_orders(monkeypatch):
    """Replace data access + formatting; returns a function to set the customer's orders."""
    store = {"orders": []}
    calls = []

    def fake_load_orders(ctx, status=None):
        calls.append(("load_orders", ctx.customer_id, status))
        return [o for o in store["orders"] if status is None or o.get("status") == status]

    def fake_load_order(ctx, order_id):
        calls.append(("load_order", ctx.customer_id, order_id))
        return next((o for o in store["orders"] if o["order_id"] == order_id), None)

    monkeypatch.setattr(tools, "load_orders", fake_load_orders)
    monkeypatch.setattr(tools, "load_order", fake_load_order)
    monkeypatch.setattr(tools, "_order_for_llm", lambda ctx, o: dict(o))   # identity view

    def set_orders(orders):
        store["orders"] = [dict(o, status=o.get("status", "delivered")) for o in orders]
        return store["orders"]

    set_orders.calls = calls
    return set_orders


# --------------------------------------------------------------------------- tool result guidance
def test_multiple_orders_include_clarification_note(mocked_orders):
    orders = mocked_orders(CHARGERS)
    result = tools.get_orders(CTX)                       # order_id=None, status=None (the live call)
    assert result["note"] == tools.MULTIPLE_ORDERS_NOTE
    assert result["orders"] == orders and result["count"] == 3        # order data itself unchanged
    assert set(result) == {"orders", "count", "note"}


def test_note_content_asks_to_clarify_for_every_request_type():
    note = tools.MULTIPLE_ORDERS_NOTE
    for phrase in ("several orders", "do not pick one", "not even the newest", "order ID",
                   "product name", "order date", "ask which one", 'route "clarify"',
                   "order tracking", "delivery status", "warranty", "return eligibility", "return requests"):
        assert phrase in note, phrase
    assert "json" not in note.lower() and "answer tool" not in note.lower()


def test_single_order_has_no_note(mocked_orders):
    mocked_orders(CHARGERS[:1])
    result = tools.get_orders(CTX)
    assert "note" not in result and result["count"] == 1


def test_empty_order_list_has_no_note(mocked_orders):
    mocked_orders([])
    result = tools.get_orders(CTX)
    assert result == {"orders": [], "count": 0}


def test_lookup_by_order_id_never_has_note(mocked_orders):
    mocked_orders(CHARGERS)
    result = tools.get_orders(CTX, order_id="SS-10489")
    assert result == {"orders": [dict(CHARGERS[1], status="delivered")]}
    missing = tools.get_orders(CTX, order_id="SS-99999")
    assert missing["error_code"] == "ORDER_NOT_FOUND" and "note" not in missing


def test_status_filter_note_follows_filtered_count(mocked_orders):
    mocked_orders([dict(CHARGERS[0], status="shipped"), dict(CHARGERS[1], status="delivered"),
                   dict(CHARGERS[2], status="delivered")])
    assert "note" in tools.get_orders(CTX, status="delivered")        # 2 delivered orders
    assert "note" not in tools.get_orders(CTX, status="shipped")      # 1 shipped order
    bad = tools.get_orders(CTX, status="lost")
    assert bad["error_code"] == "INVALID_STATUS" and "note" not in bad


def test_result_matches_previous_shape_apart_from_the_note(mocked_orders):
    orders = mocked_orders(CHARGERS)
    result = tools.get_orders(CTX)
    without_note = {k: v for k, v in result.items() if k != "note"}
    assert without_note == {"orders": orders, "count": len(orders)}  # what get_orders returned before Step 1
    assert mocked_orders.calls[-1] == ("load_orders", "C1024", None)  # ownership comes from ctx only


def test_sql_query_and_ordering_unchanged():
    src = inspect.getsource(tools.load_orders)
    assert 'sql = "SELECT * FROM orders WHERE customer_id = ?"' in src
    assert 'sql += " AND status = ?"' in src
    assert 'sql += " ORDER BY order_date DESC"' in src
    assert "LIMIT" not in src


# --------------------------------------------------------------------------- prompt
def _ask_rule(prompt: str) -> str:
    m = re.search(r'ASK WHEN UNSURE \(route "clarify"\)\n(.*?)\n\n', prompt, re.S)
    assert m, "the ask-when-unsure rule must still exist"
    return " ".join(m.group(1).split())


def test_prompt_rule_covers_tracking_and_delivery_status():
    rule = _ask_rule(PROMPT)
    assert "EVERY kind of request" in rule
    assert "order tracking" in rule and "delivery status" in rule


def test_prompt_rule_covers_warranty_and_return_eligibility():
    rule = _ask_rule(PROMPT)
    assert "warranty" in rule and "return eligibility" in rule and "return requests" in rule


def test_prompt_rule_says_do_not_pick_and_ask_which_one():
    rule = _ask_rule(PROMPT)
    for phrase in ("do NOT pick one", "not even the newest", "list the matching orders (order ID, product, date)",
                   "ask which one they mean", "Never guess", "my charger"):
        assert phrase in rule, phrase


def test_prompt_structure_routes_and_tool_list_unchanged():
    assert '{"route": "answer" | "clarify" | "no_answer" | "out_of_scope",' in PROMPT
    assert '"answer": "<your reply to the customer>",' in PROMPT
    assert "only these five tools exist: get_orders, search_policy, check_return_eligibility,\n" \
           "create_return_request, create_support_ticket." in PROMPT
    assert "json" not in PROMPT.lower() and "json" not in FINAL_ANSWER_NUDGE.lower()


# --------------------------------------------------------------------------- tool definitions
def test_five_tool_definitions_unchanged():
    names = [t["function"]["name"] for t in tools.TOOL_SCHEMAS]
    assert names == ["get_orders", "search_policy", "check_return_eligibility",
                     "create_return_request", "create_support_ticket"]
    digest = hashlib.sha256(json.dumps(tools.TOOL_SCHEMAS, sort_keys=True).encode()).hexdigest()
    assert digest == SCHEMAS_SHA256_BEFORE_STEP_1, "a tool name, description or schema changed"
