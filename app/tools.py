"""
tools.py - the five tools the agent can call (names fixed by TASK.pdf §2.2).

SAFETY RULES implemented here
-----------------------------
* customer_id NEVER comes from the LLM. It lives in ToolContext, which is
  built from the X-Customer-Id header. The tool schemas don't even have a
  customer_id parameter, so the LLM cannot pass one.
* Every order lookup goes through load_order(), which filters by
  customer_id IN SQL. Missing order and someone else's order both return
  None -> ORDER_NOT_FOUND. Nobody can learn that another order exists.
* Write tools re-run the rule check right before INSERT.
* Bad input returns an error dict - tools never raise to the caller.
"""
import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import date, datetime

from app import rules
from app.policy_search import PolicyIndex


@dataclass
class ToolContext:
    customer_id: str             # from the HTTP header only
    conn: sqlite3.Connection
    params: dict                 # policy_parameters
    today: date                  # APP_TODAY
    policy_index: PolicyIndex
    top_k: int = 4


# =============================================================================
# Data loading
# =============================================================================
def _norm_order_id(order_id) -> str:
    return str(order_id or "").strip().upper()


def _shipment(ctx: ToolContext, order_id: str) -> dict:
    """The order's shipment row, or {} if it has none yet (e.g. processing)."""
    row = ctx.conn.execute("SELECT * FROM shipments WHERE order_id = ?", (order_id,)).fetchone()
    return dict(row) if row else {}


def load_order(ctx: ToolContext, order_id: str) -> dict | None:
    """One order WITH its items, only if it belongs to ctx.customer_id.
    The customer filter is in SQL, so someone else's order looks exactly like a missing one."""
    row = ctx.conn.execute(
        "SELECT * FROM orders WHERE order_id = ? AND customer_id = ?",
        (_norm_order_id(order_id), ctx.customer_id),
    ).fetchone()
    if row is None:
        return None
    return _build_order(ctx, dict(row))


def load_orders(ctx: ToolContext, status: str | None = None) -> list[dict]:
    sql = "SELECT * FROM orders WHERE customer_id = ?"
    args = [ctx.customer_id]
    if status:
        sql += " AND status = ?"
        args.append(status)
    sql += " ORDER BY order_date DESC"
    return [_build_order(ctx, dict(r)) for r in ctx.conn.execute(sql, args).fetchall()]


def _build_order(ctx: ToolContext, row: dict) -> dict:
    # SELECT * + .get() so the code still works if the reviewers' DB lacks an optional
    # column (tracking_no, original_eta, defect_reported ...). Only the main columns are required.
    items_rows = ctx.conn.execute(
        """SELECT i.*, p.name AS product_name, p.category, p.returnable, p.warranty_class
           FROM order_items i JOIN products p ON p.product_id = i.product_id
           WHERE i.order_id = ? ORDER BY i.item_id""",
        (row["order_id"],),
    ).fetchall()
    items = {}
    for r in map(dict, items_rows):
        items[r["item_id"]] = {
            "item_id": r["item_id"],
            "product_name": r["product_name"],
            "category": r.get("category"),
            "qty": r.get("qty"),
            "unit_price": r.get("unit_price"),
            "opened": bool(r.get("opened")),
            "defect_reported": bool(r.get("defect_reported")),
            "returnable": r["returnable"],
            "warranty_class": r["warranty_class"],
        }
    ship = _shipment(ctx, row["order_id"])
    return {
        "order_id": row["order_id"],
        "order_date": rules.to_date(row.get("order_date")),
        "status": row["status"],
        "total": row.get("total"),
        "carrier": ship.get("carrier"),
        "tracking_no": ship.get("tracking_no"),
        "shipment_status": ship.get("status"),
        "delivered_date": rules.to_date(ship.get("delivered_at")),
        "eta": rules.to_date(ship.get("eta")),
        "original_eta": rules.to_date(ship.get("original_eta")),
        "items": items,
    }


def _order_for_llm(ctx: ToolContext, o: dict) -> dict:
    """JSON-friendly view + the computed values the PDF asks for."""
    delivered = o["delivered_date"]
    return {
        "order_id": o["order_id"],
        "order_date": rules.fmt_date(o["order_date"]),
        "status": o["status"],
        "total_inr": o["total"],
        "shipment": {
            "carrier": o["carrier"],
            "tracking_no": o["tracking_no"],
            "shipment_status": o["shipment_status"],
            "expected_delivery": rules.fmt_date(o["eta"]),
            "original_expected_delivery": rules.fmt_date(o["original_eta"]),
            "delivered_date": rules.fmt_date(delivered),
            "days_since_delivery": rules.days_since(delivered, ctx.today),
        },
        "items": [
            {
                "item_id": it["item_id"],
                "product_name": it["product_name"],
                "category": it["category"],
                "qty": it["qty"],
                "opened": it["opened"],
                **rules.warranty_info(it, delivered, ctx.params, ctx.today),
            }
            for it in o["items"].values()
        ],
    }


# =============================================================================
# The five tools
# =============================================================================
VALID_ORDER_STATUSES = ("processing", "shipped", "delivered", "cancelled")

# Added to a get_orders LIST result only when it holds more than one order, so the model sees the
# rule at the moment it decides (live test: "Has my charger been delivered yet?" was answered for
# one of three charger orders). Guidance for the model - not a Python guarantee.
MULTIPLE_ORDERS_NOTE = (
    "This customer has several orders. If what the customer wrote (for example \"my charger\") could "
    "mean more than one of these orders or items and they have not given an order ID, do not pick one, "
    "not even the newest. List each matching order with its order ID, product name and order date, and "
    "ask which one they mean, using route \"clarify\". This applies to order tracking, delivery status, "
    "warranty, return eligibility and return requests."
)


def get_orders(ctx: ToolContext, order_id: str | None = None, status: str | None = None) -> dict:
    if order_id:
        o = load_order(ctx, order_id)
        if o is None:
            return rules.error(rules.ORDER_NOT_FOUND, rules.ORDER_NOT_FOUND_TEXT)
        return {"orders": [_order_for_llm(ctx, o)]}
    if status:
        status = str(status).strip().lower()
        if status not in VALID_ORDER_STATUSES:
            return rules.error("INVALID_STATUS", f"status must be one of {', '.join(VALID_ORDER_STATUSES)}.")
    orders = load_orders(ctx, status)
    result = {"orders": [_order_for_llm(ctx, o) for o in orders], "count": len(orders)}
    if len(orders) > 1:
        result["note"] = MULTIPLE_ORDERS_NOTE      # guidance only; the order data above is unchanged
    return result


def search_policy(ctx: ToolContext, query: str = "") -> dict:
    hits = ctx.policy_index.search(query, top_k=ctx.top_k)
    if not hits:
        return {"results": [], "note": "No policy text matched. If nothing answers the question, "
                                       "use route no_answer."}
    return {"results": hits}


def check_return_eligibility(ctx: ToolContext, order_id: str = "", item_ids=None, reason: str = "") -> dict:
    order = load_order(ctx, order_id) if order_id else None
    return rules.check_return(order, item_ids, str(reason or "").strip().lower(), ctx.params, ctx.today)


def precheck_support_ticket(ctx: ToolContext, order_id: str = "", ticket_type: str = "",
                            summary: str = "", item_ids=None) -> dict:
    order = load_order(ctx, order_id) if order_id else None
    return rules.check_ticket(order, str(ticket_type or "").strip().lower(), ctx.params, ctx.today,
                              item_ids=item_ids)


def _created_at(ctx: ToolContext) -> str:
    # Date part = APP_TODAY (never the machine's date); time part = wall clock.
    return datetime.combine(ctx.today, datetime.now().time()).isoformat(timespec="seconds")


def create_return_request(ctx: ToolContext, order_id: str = "", item_ids=None, reason: str = "") -> dict:
    """WRITES. Only ever called by agent.py after the customer's 'yes'."""
    check = check_return_eligibility(ctx, order_id, item_ids, reason)   # re-check just before saving
    if "error_code" in check:
        return check
    request_id = str(uuid.uuid4())
    with ctx.conn:   # commits on success, rolls back on exception
        ctx.conn.execute(
            """INSERT INTO return_requests (request_id, order_id, customer_id, item_ids, reason, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'requested', ?)""",
            (request_id, check["order_id"], ctx.customer_id, json.dumps(check["item_ids"]),
             check["reason"], _created_at(ctx)),
        )
    return {"result": "created", "request_id": request_id, "order_id": check["order_id"],
            "items": check["items"], "reason": check["reason"], "status": "requested"}


def create_support_ticket(ctx: ToolContext, order_id: str = "", ticket_type: str = "",
                          summary: str = "", item_ids=None) -> dict:
    """WRITES. Only ever called by agent.py after the customer's 'yes'."""
    check = precheck_support_ticket(ctx, order_id, ticket_type, summary, item_ids)
    if "error_code" in check:
        return check
    ticket_type = check["ticket_type"]
    summary = (summary or "").strip() or f"{ticket_type.title()} request for order {check['order_id']}"
    ticket_id = str(uuid.uuid4())
    with ctx.conn:
        ctx.conn.execute(
            """INSERT INTO support_tickets (ticket_id, order_id, customer_id, ticket_type, summary, status, created_at)
               VALUES (?, ?, ?, ?, ?, 'open', ?)""",
            (ticket_id, check["order_id"], ctx.customer_id, ticket_type, summary[:500], _created_at(ctx)),
        )
    return {"result": "created", "ticket_id": ticket_id, "order_id": check["order_id"],
            "ticket_type": ticket_type, "status": "open"}


# Tools the agent may run immediately vs. tools that need a "yes" first.
READ_TOOLS = {
    "get_orders": get_orders,
    "search_policy": search_policy,
    "check_return_eligibility": check_return_eligibility,
}
WRITE_TOOLS = {
    "create_return_request": create_return_request,
    "create_support_ticket": create_support_ticket,
}
# Used at PROPOSAL time: run the same check the write would run, save nothing.
WRITE_PRECHECKS = {
    "create_return_request": check_return_eligibility,
    "create_support_ticket": precheck_support_ticket,
}


# =============================================================================
# Schemas shown to the LLM (OpenAI / Groq "tools" format)
# =============================================================================
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_orders",
            "description": (
                "Look up the logged-in customer's orders. Returns each order's status, shipment "
                "(carrier, expected delivery date, delivered date, days since delivery) and items "
                "(item_id, product name, opened, warranty end date, warranty_active). "
                "Call with order_id for one order, or with no arguments to list all orders "
                "(use this to find which order contains an item the customer mentions)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": ["string", "null"],
                                 "description": "Order ID like SS-10458. Optional: leave out (or null) to list ALL orders."},
                    "status": {"type": ["string", "null"], "enum": [*VALID_ORDER_STATUSES, None],
                               "description": "Optional filter by order status."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_policy",
            "description": (
                "Search ShopSphere's policy documents (returns, refunds, warranty, shipping, damaged "
                "items, exchanges, cancellation, FAQ). Returns the best matching paragraphs with "
                "doc_id and section to cite. Use for ANY question about store rules."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Short search query, e.g. 'return window days'."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_return_eligibility",
            "description": (
                "Decide whether items from an order can be returned. Returns result 'eligible' or an "
                "error_code (NOT_DELIVERED, NON_RETURNABLE, RETURN_WINDOW_EXPIRED, OPENED_NOT_RETURNABLE, "
                "INVALID_ITEM, ORDER_NOT_FOUND, INVALID_REASON). Read-only, saves nothing. "
                "ALWAYS use this before talking about whether something can be returned."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "string"},
                                 "description": "Item IDs like SS-10458-1 (from get_orders)."},
                    "reason": {"type": "string", "enum": list(rules.VALID_REASONS),
                               "description": "changed_mind = customer doesn't want it; "
                                              "defective = broken, damaged, faulty or wrong item."},
                },
                "required": ["order_id", "item_ids", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_return_request",
            "description": (
                "Create a return request. Call ONLY when the customer asks you to do the return "
                "(not when they only ask whether they can). Calling it does NOT save anything yet: it "
                "creates a proposal the customer must confirm. After calling it, describe the return "
                "and ask 'Shall I go ahead?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "item_ids": {"type": "array", "items": {"type": "string"}},
                    "reason": {"type": "string", "enum": list(rules.VALID_REASONS)},
                },
                "required": ["order_id", "item_ids", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_support_ticket",
            "description": (
                "Open a support ticket: 'warranty' (a fault in a delivered item under warranty) or "
                "'cancellation' (cancel an order that has not shipped). Call ONLY when the customer asks "
                "for it. Calling it does NOT save anything yet: it creates a proposal the customer must "
                "confirm. After calling it, describe the ticket and ask 'Shall I go ahead?'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "ticket_type": {"type": "string", "enum": list(rules.VALID_TICKET_TYPES)},
                    "summary": {"type": "string", "description": "One-line description of the problem/request."},
                    "item_ids": {"type": ["array", "null"], "items": {"type": "string"},
                                 "description": "Optional: the faulty item(s) for a warranty ticket."},
                },
                "required": ["order_id", "ticket_type", "summary"],
            },
        },
    },
]


def run_tool(fn, ctx: ToolContext, args: dict) -> dict:
    """Call a tool with only the arguments it knows; never let it crash the chat."""
    allowed = fn.__code__.co_varnames[1:fn.__code__.co_argcount]   # skip ctx
    clean = {k: v for k, v in (args or {}).items() if k in allowed}
    try:
        return fn(ctx, **clean)
    except Exception as exc:   # noqa: BLE001 - tools must never crash the API
        return rules.error("TOOL_ERROR", f"Tool failed: {type(exc).__name__}")
