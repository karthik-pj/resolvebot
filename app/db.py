"""
db.py - tiny helpers around the SQLite database.

We open a fresh connection per request (SQLite connections should not be
shared between threads, and FastAPI runs sync work in a thread pool).
"""
import sqlite3

from app import config


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(config.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row          # rows behave like dicts: row["order_id"]
    return conn


def load_params(conn: sqlite3.Connection) -> dict[str, str]:
    """
    Read ALL business numbers from policy_parameters.
    Values stay strings here ("30", "5–7"); rules.py converts what it needs.
    We never type 30 / 12 / 24 into the code - the test DB uses other numbers.
    """
    rows = conn.execute("SELECT key, value FROM policy_parameters").fetchall()
    return {r["key"]: r["value"] for r in rows}


def get_customer(conn: sqlite3.Connection, customer_id: str) -> dict | None:
    row = conn.execute(
        "SELECT customer_id, full_name FROM customers WHERE customer_id = ?",
        (customer_id,),
    ).fetchone()
    return dict(row) if row else None
