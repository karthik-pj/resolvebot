"""
rules.py - ALL business decisions, in plain Python.

The LLM never decides whether something is returnable / under warranty /
cancellable. It only explains the result these functions return.

Every function here is PURE: it receives plain dicts + the params dict +
`today` and returns a result. No database, no LLM. That makes the rules easy
to test and easy to explain in the interview.

Shapes used below
-----------------
order = {
    "order_id": "SS-10458", "status": "delivered",
    "delivered_date": date(2026, 6, 21) or None,
    "items": { "SS-10458-1": item, ... }
}
item = {
    "item_id": "SS-10458-1", "product_name": "Nimbra Smart Speaker",
    "returnable": "yes" | "unopened_only" | "no",
    "warranty_class": "standard" | "extended" | "none",
    "opened": True/False,
}
"""
from datetime import date

from dateutil.relativedelta import relativedelta

# ---- Error codes (exact strings from TASK.pdf §2.2) -------------------------
ORDER_NOT_FOUND = "ORDER_NOT_FOUND"
INVALID_ITEM = "INVALID_ITEM"
INVALID_REASON = "INVALID_REASON"
INVALID_TICKET_TYPE = "INVALID_TICKET_TYPE"
NOT_DELIVERED = "NOT_DELIVERED"
NON_RETURNABLE = "NON_RETURNABLE"
OPENED_NOT_RETURNABLE = "OPENED_NOT_RETURNABLE"
RETURN_WINDOW_EXPIRED = "RETURN_WINDOW_EXPIRED"
WARRANTY_EXPIRED = "WARRANTY_EXPIRED"
NO_WARRANTY = "NO_WARRANTY"
ORDER_ALREADY_SHIPPED = "ORDER_ALREADY_SHIPPED"
# Only the 11 codes above are used for business decisions (TASK.pdf: "use these exact strings").

VALID_REASONS = ("changed_mind", "defective")
VALID_TICKET_TYPES = ("warranty", "cancellation")

# The exact sentence the PDF requires for missing / foreign orders.
ORDER_NOT_FOUND_TEXT = "I couldn't find that order on your account."


def error(code: str, message: str) -> dict:
    """Standard error shape returned by every tool."""
    return {"error_code": code, "message": message}


def fmt_date(d: date | None) -> str | None:
    """date(2026, 7, 3) -> '3 July 2026' (the format the PDF asks for)."""
    if d is None:
        return None
    return f"{d.day} {d.strftime('%B')} {d.year}"


def to_date(value: str | None) -> date | None:
    """'2026-06-21T10:42:00' or '2026-06-21' -> date(2026, 6, 21)."""
    if not value:
        return None
    return date.fromisoformat(value[:10])


# ---- Days & warranty maths ---------------------------------------------------
def days_since(delivered: date | None, today: date) -> int | None:
    """Day 0 = delivery date. Delivered 1 June, today 1 July -> 30."""
    if delivered is None:
        return None
    return (today - delivered).days


def warranty_months(warranty_class: str, params: dict) -> int | None:
    """standard -> standard_warranty_months, extended -> extended_warranty_months,
    none -> None (no warranty). Numbers come from policy_parameters."""
    if warranty_class == "standard":
        return int(params["standard_warranty_months"])
    if warranty_class == "extended":
        return int(params["extended_warranty_months"])
    return None


def warranty_end(delivered: date | None, months: int | None) -> date | None:
    """Same calendar day N months later. relativedelta clamps 31 Jan + 1 month
    to 28/29 Feb - exactly the end-of-month rule in the PDF."""
    if delivered is None or months is None:
        return None
    return delivered + relativedelta(months=months)


def warranty_info(item: dict, delivered: date | None, params: dict, today: date) -> dict:
    """End date + whether still active. The end date itself is still covered."""
    months = warranty_months(item["warranty_class"], params)
    end = warranty_end(delivered, months)
    return {
        "warranty_months": months,
        "warranty_end_date": end.isoformat() if end else None,
        "warranty_end_text": fmt_date(end),
        "warranty_active": bool(end and today <= end),
    }


def is_delivered(order: dict) -> bool:
    return order["status"] == "delivered" and order["delivered_date"] is not None


# ---- Return eligibility (PDF §2.3 table, checked IN ORDER) --------------------
def check_return(order: dict | None, item_ids, reason, params: dict, today: date) -> dict:
    """
    Returns {"result": "eligible", ...} or an error dict.
    Order of checks = the PDF table; we stop at the first failure.
    """
    # Check 1a - order exists AND belongs to the customer.
    # (The caller passes None for both "missing" and "someone else's order",
    #  so the two cases are indistinguishable - that is the security rule.)
    if order is None:
        return error(ORDER_NOT_FOUND, ORDER_NOT_FOUND_TEXT)

    # Check 1b - items are in this order.
    if isinstance(item_ids, str):
        item_ids = [item_ids]
    if not item_ids or not isinstance(item_ids, list):
        return error(INVALID_ITEM, "Please say which item(s) from the order to return.")
    item_ids = list(dict.fromkeys(str(i).strip().upper() for i in item_ids))  # dedupe, keep order
    for iid in item_ids:
        if iid not in order["items"]:
            return error(INVALID_ITEM, f"Item {iid} is not in order {order['order_id']}.")

    # Reason must be one of the two allowed values.
    if reason not in VALID_REASONS:
        return error(INVALID_REASON, "Reason must be 'changed_mind' or 'defective'.")

    # Check 1c - delivered.
    if not is_delivered(order):
        return error(NOT_DELIVERED, f"Order {order['order_id']} has not been delivered yet "
                                    f"(status: {order['status']}).")

    items = [order["items"][i] for i in item_ids]

    # Check 2 - product is returnable at all (gift cards, software).
    for it in items:
        if it["returnable"] == "no":
            return error(NON_RETURNABLE, f"{it['product_name']} ({it['item_id']}) cannot be returned.")

    # Check 3 - inside the return window ("within 30 days" means <= 30).
    window = int(params["return_window_days"])
    days = days_since(order["delivered_date"], today)
    last_day = order["delivered_date"] + relativedelta(days=window)
    if days > window:
        return error(RETURN_WINDOW_EXPIRED,
                     f"The return window of {window} days ended on {fmt_date(last_day)} "
                     f"(delivered {fmt_date(order['delivered_date'])}, {days} days ago).")

    # Check 4 - opened + changed_mind + unopened_only (e.g. earbuds).
    if reason == "changed_mind":
        for it in items:
            if it["opened"] and it["returnable"] == "unopened_only":
                return error(OPENED_NOT_RETURNABLE,
                             f"{it['product_name']} ({it['item_id']}) has been opened, so it can only "
                             f"be returned if it is defective, not for a change of mind.")

    return {
        "result": "eligible",
        "order_id": order["order_id"],
        "item_ids": item_ids,
        "items": [{"item_id": it["item_id"], "product_name": it["product_name"]} for it in items],
        "reason": reason,
        "delivered_date": fmt_date(order["delivered_date"]),
        "days_since_delivery": days,
        "return_window_days": window,
        "last_return_date": fmt_date(last_day),
    }


# ---- Support tickets (PDF §2.3 "When can the assistant save something?") -------
def check_ticket(order: dict | None, ticket_type, params: dict, today: date,
                 item_ids=None) -> dict:
    """
    warranty     -> order delivered AND at least one (chosen) item still under warranty
    cancellation -> order status is 'processing'
    """
    if order is None:
        return error(ORDER_NOT_FOUND, ORDER_NOT_FOUND_TEXT)
    if ticket_type not in VALID_TICKET_TYPES:
        return error(INVALID_TICKET_TYPE, "ticket_type must be 'warranty' or 'cancellation'.")

    if ticket_type == "cancellation":
        if order["status"] == "processing":
            return {"result": "allowed", "order_id": order["order_id"], "ticket_type": ticket_type}
        if order["status"] == "cancelled":
            # The PDF list has no code for this; ORDER_ALREADY_SHIPPED is its only
            # "can't be cancelled" code, so we use it and say the real reason in the message.
            return error(ORDER_ALREADY_SHIPPED,
                         f"Order {order['order_id']} is already cancelled, so it can't be cancelled again.")
        return error(ORDER_ALREADY_SHIPPED,
                     f"Order {order['order_id']} has already shipped (status: {order['status']}), "
                     f"so it can no longer be cancelled.")

    # ---- warranty ----
    if not is_delivered(order):
        return error(NOT_DELIVERED, f"Order {order['order_id']} has not been delivered yet.")

    # Optional narrowing to specific items (e.g. "the phone" in a 3-item order).
    if item_ids:
        if isinstance(item_ids, str):
            item_ids = [item_ids]
        item_ids = [str(i).strip().upper() for i in item_ids]
        for iid in item_ids:
            if iid not in order["items"]:
                return error(INVALID_ITEM, f"Item {iid} is not in order {order['order_id']}.")
        items = [order["items"][i] for i in item_ids]
    else:
        items = list(order["items"].values())

    infos = [(it, warranty_info(it, order["delivered_date"], params, today)) for it in items]
    with_warranty = [(it, w) for it, w in infos if w["warranty_months"] is not None]
    if not with_warranty:
        return error(NO_WARRANTY, "These products do not come with a warranty.")
    active = [(it, w) for it, w in with_warranty if w["warranty_active"]]
    if not active:
        ends = ", ".join(f"{it['product_name']} ended {w['warranty_end_text']}" for it, w in with_warranty)
        return error(WARRANTY_EXPIRED, f"The warranty has expired ({ends}).")

    return {
        "result": "allowed",
        "order_id": order["order_id"],
        "ticket_type": ticket_type,
        "items_under_warranty": [
            {"item_id": it["item_id"], "product_name": it["product_name"],
             "warranty_end": w["warranty_end_text"]} for it, w in active
        ],
    }
