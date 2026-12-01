"""
main.py - the HTTP API (PDF §2.6).  Start with:  uvicorn main:app --port 8000

POST /chat
  headers: X-Customer-Id, Content-Type: application/json
  body:    {"session_id": "...", "message": "..."}

HTTP errors (only these):
  400 invalid JSON / missing session_id or message
  401 X-Customer-Id missing or unknown
  403 session_id belongs to another customer
Everything else - even "order not found" - is a normal 200 reply.
"""
import json
import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse

from app import config, db
from app.agent import Agent
from app.llm import LLM
from app.policy_search import PolicyIndex
from app.sessions import SessionForbidden, SessionStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("resolvebot")

class UTF8JSONResponse(JSONResponse):
    """Say 'charset=utf-8' explicitly - Windows PowerShell 5.1 otherwise shows ₹ / § / dates garbled."""
    media_type = "application/json; charset=utf-8"


app = FastAPI(title="ResolveBot", default_response_class=UTF8JSONResponse)

# Built once at startup: the policy index (RAG) and the LLM client.
policy_index = PolicyIndex(config.POLICIES_PATH, config.MANIFEST_PATH, config.APP_TODAY)
agent = Agent(LLM(), policy_index)
sessions = SessionStore()
log.info("ResolveBot ready: %d policy sections indexed, today=%s, provider=%s, model=%s",
         len(policy_index.chunks), config.APP_TODAY, config.LLM_PROVIDER, agent.llm.model)


def http_error(status: int, detail: str) -> JSONResponse:
    return UTF8JSONResponse(status_code=status, content={"error": detail})


@app.get("/", include_in_schema=False)
def root():
    """No UI is needed (TASK.pdf); the root just opens the interactive API page."""
    return RedirectResponse(url="/docs")


@app.get("/health")
def health():
    return {"status": "ok", "today": config.APP_TODAY.isoformat()}


# Documentation only: lets you try /chat from http://127.0.0.1:8000/docs ("Try it out").
# The handler still reads the raw body itself, so the 400/401/403 rules stay exactly as written below.
CHAT_DOCS = {
    "parameters": [{
        "name": "X-Customer-Id", "in": "header", "required": True,
        "schema": {"type": "string", "example": "C1009"},
        "description": "The logged-in customer, e.g. C1009",
    }],
    "requestBody": {
        "required": True,
        "content": {"application/json": {
            "schema": {
                "type": "object",
                "required": ["session_id", "message"],
                "properties": {
                    "session_id": {"type": "string", "description": "Any ID; reuse it to continue a chat"},
                    "message": {"type": "string"},
                },
            },
            "example": {"session_id": "s1", "message": "Where is order SS-10512?"},
        }},
    },
}


@app.post("/chat", openapi_extra=CHAT_DOCS, summary="Send a customer message to ResolveBot")
async def chat(request: Request):
    # ---- 401: who is this? (customer id ONLY from the header) ----
    customer_id = (request.headers.get("X-Customer-Id") or "").strip()
    if not customer_id:
        return http_error(401, "X-Customer-Id header is missing")
    conn = db.get_conn()
    try:
        customer = db.get_customer(conn, customer_id)
    finally:
        conn.close()
    if customer is None:
        return http_error(401, "Unknown customer")

    # ---- 400: body must be JSON with string session_id and message ----
    try:
        body = json.loads(await request.body())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return http_error(400, "Body is not valid JSON")
    if not isinstance(body, dict):
        return http_error(400, "Body must be a JSON object")
    session_id, message = body.get("session_id"), body.get("message")
    if not isinstance(session_id, str) or not session_id.strip():
        return http_error(400, "session_id is required")
    if not isinstance(message, str) or not message.strip():
        return http_error(400, "message is required")

    # ---- 403: a chat belongs to the customer who started it ----
    try:
        session = sessions.get_or_create(session_id, customer_id)
    except SessionForbidden:
        return http_error(403, "This session belongs to another customer")

    def work():
        with session.lock:                       # one message at a time per chat
            return agent.handle(session, customer, message.strip())

    try:
        return await run_in_threadpool(work)
    except Exception:  # noqa: BLE001 - never leak a 500 with a stack trace
        log.exception("Unhandled error")
        return {"request_id": str(uuid.uuid4()),
                "answer": "Sorry, something went wrong on my side. Please try again.",
                "route": "answer", "citations": [], "tool_calls": [], "pending_confirmation": False}
