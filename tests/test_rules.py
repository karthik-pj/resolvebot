"""Rule tests built from the examples table in TASK.pdf §2.3. No LLM, no DB needed."""
from datetime import date, timedelta

from app import rules

PARAMS = {"return_window_days": "30", "standard_warranty_months": "12", "extended_warranty_months": "24"}
TODAY = date(2026, 7, 1)


def order(product_returnable, opened, days_ago, status="delivered"):
    return {
        "order_id": "SS-1", "status": status,
        "delivered_date": TODAY - timedelta(days=days_ago) if status == "delivered" else None,
        "items": {"SS-1-1": {"item_id": "SS-1-1", "product_name": "X", "returnable": product_returnable,
                              "warranty_class": "standard", "opened": opened}},
    }


def code(o, reason, params=PARAMS):
    r = rules.check_return(o, ["SS-1-1"], reason, params, TODAY)
    return r.get("error_code", r.get("result"))


def test_pdf_examples():
    assert code(order("yes", False, 10), "changed_mind") == "eligible"
    assert code(order("yes", True, 30), "changed_mind") == "eligible"          # day 30 = last day
    assert code(order("yes", False, 31), "changed_mind") == rules.RETURN_WINDOW_EXPIRED
    assert code(order("unopened_only", True, 5), "changed_mind") == rules.OPENED_NOT_RETURNABLE
    assert code(order("unopened_only", True, 5), "defective") == "eligible"
    assert code(order("no", False, 2), "changed_mind") == rules.NON_RETURNABLE


def test_numbers_come_from_params():
    p = dict(PARAMS, return_window_days="7")
    assert code(order("yes", False, 7), "changed_mind", p) == "eligible"
    assert code(order("yes", False, 8), "changed_mind", p) == rules.RETURN_WINDOW_EXPIRED


def test_input_errors():
    assert code(None, "changed_mind") == rules.ORDER_NOT_FOUND
    assert code(order("yes", False, 3), "bored") == rules.INVALID_REASON
    assert code(order("yes", False, 3, status="shipped"), "changed_mind") == rules.NOT_DELIVERED
    r = rules.check_return(order("yes", False, 3), ["SS-1-9"], "changed_mind", PARAMS, TODAY)
    assert r["error_code"] == rules.INVALID_ITEM


def test_warranty_dates():
    assert rules.warranty_end(date(2026, 3, 15), 12) == date(2027, 3, 15)
    assert rules.warranty_end(date(2026, 1, 31), 1) == date(2026, 2, 28)       # end-of-month clamp
    item = {"warranty_class": "standard"}
    on_end = rules.warranty_info(item, date(2025, 7, 1), PARAMS, TODAY)          # ends exactly today
    assert on_end["warranty_active"] is True
    assert rules.warranty_info({"warranty_class": "none"}, date(2026, 6, 1), PARAMS, TODAY)["warranty_months"] is None


def test_cancellation():
    o = order("yes", False, 0, status="processing")
    assert rules.check_ticket(o, "cancellation", PARAMS, TODAY)["result"] == "allowed"
    o["status"] = "shipped"
    assert rules.check_ticket(o, "cancellation", PARAMS, TODAY)["error_code"] == rules.ORDER_ALREADY_SHIPPED
    assert rules.check_ticket(o, "refund", PARAMS, TODAY)["error_code"] == rules.INVALID_TICKET_TYPE
