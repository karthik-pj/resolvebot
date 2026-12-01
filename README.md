# ResolveBot – ShopSphere customer support assistant

A small HTTP chat service (`POST /chat`, port 8000). An LLM agent uses five tools to look up
orders, search the store policies, check return eligibility and – only after the customer says
**yes** – create return requests and support tickets. Every business decision is made in plain
Python; the LLM only picks tools and phrases the reply.

## Contents
1. Overview and architecture
2. Install and run
3. Settings (environment variables)
4. Project layout
5. How it works (tools, policy search, order lookup and returns, the yes-step, Fix A/B,
   G1/G2/G3, multiple orders, request log, reasoning passthrough)
6. Tests and verification
7. Assumptions
8. Known limitations
9. Example chats
10. Use of AI coding assistants

## 1. Overview and architecture

```
 client ──► POST /chat (main.py, FastAPI)
              │  X-Customer-Id header ─► 401 if missing/unknown
              │  JSON body            ─► 400 if invalid
              │  session owner        ─► 403 if the session belongs to another customer
              ▼
        agent.handle()  (app/agent.py)
              │
              ├─ app/confirmation.py   plain-Python "is this a clear yes?" check
              ├─ app/llm.py            one OpenAI-compatible client (Groq by default)
              ├─ app/tools.py          the 5 tools; customer ID comes from the header only
              │     ├─ app/rules.py         all business rules (returns, warranty, cancellation)
              │     ├─ app/policy_search.py BM25 search over policies.md + manifest.json
              │     └─ app/db.py            SQLite (data/shopsphere.db)
              └─ app/sessions.py       in-memory chat history per session_id
```

Design rules:
* **The LLM never decides business outcomes.** Eligibility, warranty and cancellation checks are
  pure Python functions in `app/rules.py`, with numbers read from the database.
* **The LLM never writes.** A write tool call only creates a *proposal*; the write runs on the
  customer's next message, and only if that message is a clear yes (section 5.5).
* **Python checks the final reply** before it is returned (citations, error wording, false
  success claims, ungrounded order answers).

## 2. Install and run

Python 3.10+. Put the provided `data/` folder next to `main.py` (it is **not** committed).

**Linux / macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # then set LLM_PROVIDER and the matching API key
uvicorn main:app --port 8000
```

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env               # then set LLM_PROVIDER and the matching API key
uvicorn main:app --port 8000
```

Environment variables override `.env`, so the service can also be started with e.g.
`LLM_PROVIDER=openai OPENAI_API_KEY=sk-... uvicorn main:app --port 8000`.

Try it:

```bash
curl -s localhost:8000/chat -H "X-Customer-Id: C1009" -H "Content-Type: application/json" \
     -d '{"session_id":"s1","message":"Where is order SS-10512?"}'
```

* `GET /` redirects to `/docs`, the interactive API page, which has a ready-made `/chat` form.
* `GET /health` returns `{"status": "ok", "today": "<APP_TODAY>"}`.
* Example chats against the real LLM: start the server, then `python scripts/try_chats.py`
  (this calls the LLM provider and **writes real rows** to the database when a chat confirms an action).

## 3. Settings (environment variables / `.env`)

| Variable | Default |
|---|---|
| `POLICIES_PATH` | `./data/policies.md` |
| `MANIFEST_PATH` | `./data/manifest.json` |
| `DB_PATH` | `./data/shopsphere.db` |
| `APP_TODAY` | `2026-07-01` |
| `LLM_PROVIDER` | `groq`. Also `openai`, `gemini` (alias `google`), `anthropic`, `ollama`, or any OpenAI-compatible server via `LLM_BASE_URL` |
| `LLM_MODEL` | provider default: groq `openai/gpt-oss-120b` (the model used for the example chats), openai `gpt-4o-mini`, gemini `gemini-2.5-flash`, anthropic `claude-sonnet-4-5`, ollama `qwen2.5:7b` |
| `LLM_BASE_URL` | empty (use the provider's own URL) |
| API key | `GROQ_API_KEY` / `OPENAI_API_KEY` / `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) / `ANTHROPIC_API_KEY` (generic fallback: `LLM_API_KEY`) |
| `LLM_REASONING_EFFORT` | `low` (only for reasoning models like `openai/gpt-oss-120b`: fewer tokens, faster) |
| `LLM_REASONING_PASSTHROUGH` | `false`. Optional, see section 5.9 |
| `LLM_TIMEOUT_SECONDS` | `20` (one LLM call) |
| `REPLY_DEADLINE_SECONDS` | `25` (whole reply; keeps every reply under the 30-second limit) |
| `MAX_TOOL_CALLS` | `6` (per customer message) |
| `MAX_HISTORY_MESSAGES` / `POLICY_TOP_K` | `20` / `4` |
| `PAUSE` | `30` seconds between chats, used by `scripts/try_chats.py` only |

Temperature is always 0.

**Safe `.env` example** (the same as `.env.example`; put only the key for the provider you use):
```ini
DB_PATH=./data/shopsphere.db
APP_TODAY=2026-07-01
LLM_PROVIDER=groq
LLM_MODEL=
LLM_REASONING_PASSTHROUGH=false
REPLY_DEADLINE_SECONDS=25
GROQ_API_KEY=<your key here>
```
`.env`, `data/` and `*.db` are listed in `.gitignore`, so keys and the database are never committed.

## 4. Project layout

```
main.py                  HTTP API: header/body validation, 400/401/403, sessions, / -> /docs, /health
app/config.py            all settings from env
app/db.py                SQLite connection + policy_parameters loader
app/rules.py             ALL business rules (returns, warranty, cancellation) - pure functions
app/tools.py             the 5 tools + their JSON schemas for the LLM
app/policy_search.py     RAG: split policies.md, filter with manifest, BM25 search
app/agent.py             tool loop, propose-then-do, Fix A/B, G1/G2/G3, request log, post-processing
app/confirmation.py      deterministic "is this a clear yes?" check
app/prompts.py           system prompt (no policy facts in it)
app/sessions.py          in-memory chat memory per session_id
app/llm.py               one OpenAI-compatible client for Groq / OpenAI / Gemini / Anthropic / Ollama
scripts/try_chats.py     sends the PDF's example chats to a running server (live LLM)
tests/
  test_rules.py                  business rules, PDF examples, dates
  test_confirmation.py           strict yes-check, "do it" is never a yes
  test_api_flow.py               HTTP errors, propose -> yes, no -> nothing saved, isolation
  test_robustness.py             numbers from the DB, recovery paths, deadline, 429 parsing, invented emails
  test_requirements.py           maps to TASK.pdf rules; Fix A/B, warranty tickets, RAG filtering, citations
  test_logging.py                request log line, llm_calls counter, concurrency, reset
  test_grounding.py              G1/G2/G3
  test_prompts.py                prompt wording and structure
  test_reasoning_passthrough.py  passthrough flag, conditions, no leakage
  test_multiple_orders.py        multiple-order note and prompt rule, tool schemas unchanged
```

## 5. How it works

### 5.1 Request flow

```
POST /chat ─► main.py: 401 (header) ─► 400 (body) ─► 403 (session owner)
                │
                ▼
          agent.handle()
     waiting proposal? ── yes ─► clear "yes"? ── yes ─► run the write tool (re-checks rules) ─► reply
                │                     │ "do it"  ─► fixed clarification, no LLM call (Fix A)
                │                     │ other    ─► discard proposal, continue ▼
                ▼
     TOOL LOOP (≤ MAX_TOOL_CALLS, ≤ REPLY_DEADLINE_SECONDS)
       LLM ─► read tool?  run it, send result back
           ─► write tool? run the SAME rule check only; if OK store it as the pending proposal
                          (status pending_confirmation), nothing saved
                          (an identical re-proposal after a rejection is blocked: Fix B)
           ─► final JSON {route, answer, citations}
                │
                ▼
     post-processing (Python): G1 (no ungrounded order answers), G2 (no false success claims),
     drop citations that search_policy did not return, ORDER_NOT_FOUND → exact sentence + no_answer,
     proposal → "Shall I go ahead?", no_answer / out_of_scope → no citations
                │
                ▼
     one request log line (section 5.8)
```

### 5.2 The five tools
| Tool | Kind | Purpose and notes |
|---|---|---|
| `get_orders(order_id?, status?)` | read | Look up the customer's orders. Adds computed values: delivered date, days since delivery, per-item warranty end date and `warranty_active`. A list with more than one order also gets a `note` (section 5.7). Unknown `status` → `INVALID_STATUS`. |
| `search_policy(query)` | read | Search the store policies. Returns the top-k paragraphs with `doc_id`, `section`, `in_effect`. |
| `check_return_eligibility(order_id, item_ids, reason)` | read | Answer "can this be returned?". Runs `rules.check_return`: checks in the PDF order, first failure wins. |
| `create_return_request(order_id, item_ids, reason)` | write | Create a return. Only a proposal in the chat turn; it runs after a clear yes and re-runs the eligibility check right before the INSERT. `reason`: `changed_mind` or `defective`. |
| `create_support_ticket(order_id, ticket_type, summary, item_ids?)` | write | Open a ticket. Only a proposal in the chat turn; runs after a clear yes. `ticket_type`: `warranty` (delivered + ≥1 item under warranty) or `cancellation` (status `processing`). |

**Security.** The customer ID comes only from the `X-Customer-Id` header and lives in
`ToolContext`; no tool schema has a customer_id parameter. Every order query has
`WHERE order_id = ? AND customer_id = ?`, so a missing order and another customer's order are
the same `ORDER_NOT_FOUND`, and the reply is always exactly "I couldn't find that order on your account."

**Numbers.** Return window and warranty months are read from `policy_parameters` on every
request. Nothing like 30/12/24 is in the code or the prompt.

### 5.3 Policy search (RAG)
* `policies.md` is split at each `# ` title. The doc_id is read from its `**Document ID:**` line and matched to `manifest.json`.
* `superseded` documents are dropped. Documents with `effective_date > APP_TODAY` are kept but marked `in_effect: false` + a note, so the bot can mention them as future changes but not apply them.
* Each `### §x.y` section is one chunk (title and headings included in the indexed text).
* Ranking is BM25, implemented in about 40 lines with no model download, so it is CPU-only and deterministic. Only the top `POLICY_TOP_K` paragraphs go to the LLM.
* Citations returned to the caller are filtered: only `(doc_id, section)` pairs that `search_policy` actually returned in this turn survive, so hallucinated citations are impossible.
* **Citations for return decisions.** A return proposal, an "eligible" answer or a "no, because …"
  answer cites the policy section behind the decision. If the model did not cite one, Python runs a
  targeted `search_policy` itself and lists that search in `tool_calls` (details in section 7).

### 5.4 Order lookup and return eligibility
1. The model calls `get_orders` (all orders, or one `order_id`). Only the header's customer's orders
   are ever returned; computed dates and warranty status come from Python, not the model.
2. For a return, the model needs the order, the item(s) and the reason. If one is missing or
   unclear, it should ask for all missing details in one message (route `clarify`).
3. `check_return_eligibility` runs the checks in the PDF order (order → items → reason → delivered →
   non-returnable → return window → opened). The first failure gives the error code and message.
4. A *question* ("Can I return it?") gets an answer and an offer. A *request* ("Return it, I changed
   my mind") gets a proposal (section 5.5). If the model only offered although the customer asked for it
   and stated the reason, Python builds the proposal itself (section 7, "Request vs question").

### 5.5 Confirmation safety: proposal → explicit yes → write
* A write tool called by the LLM is **never executed** in that turn. It is only pre-checked. If the check passes, it is stored as `session.pending` (one at a time; a newer proposal replaces an older one) and the reply has `pending_confirmation: true`.
* On the next message, `confirmation.is_clear_yes()` (plain Python) decides what happens to the waiting proposal. It is always cleared first: one message, one chance.

  | Customer's next message | What happens | Saved? |
  |---|---|---|
  | A clear yes: "yes", "confirm", "go ahead", "please do", "ok", "sure", "proceed" (+ harmless filler such as "please", "thanks") | The stored call runs; the business rules are checked again just before the INSERT | Yes (if the re-check passes) |
  | "do it", "just do it", even "yes do it" | **Fix A – rejected confirmation.** Fixed reply, **no LLM call**: route `clarify`, empty `tool_calls`, "I haven't submitted the return request for order SS-10458. The pending confirmation was discarded and nothing was saved. If you still want to proceed, please ask again and reply "yes", "confirm" or "go ahead"…" (it never says a request was cancelled: nothing had been submitted) | No |
  | "no", or anything else | Normal LLM turn. The model is told which proposal was dropped. **Fix B – the same action cannot be proposed again in this turn**, whether the model re-calls the tool or the Python safety net would rebuild it; the reply is then the same neutral clarification | No |
  | New details: other items ("just the power bank"), another reason ("actually it's broken"), another order or ticket type | A **new** proposal with the new details (TASK.pdf §2.5); it needs its own yes | Not yet |

* **Same action** (Fix B) means: same tool, same order, same items, and the same reason (returns) or ticket type (tickets). For a cancellation ticket the `summary` is only wording, so a reworded summary is the same action. For a warranty ticket the `summary` describes the fault, so it counts as a change only when it carries **new details from the customer's current message** (e.g. "it's the left earcup, it crackles"); the model just rewording it is the same action.
* After a rejection, a following bare "Yes" has nothing to confirm, so the discarded proposal can never run. If the customer asks again, the bot makes a fresh proposal that needs its own yes.
* TASK.pdf: nothing is saved "even if the customer says 'just do it'". As a first message, "just do it" can only lead to a proposal; after a proposal it is the rejection above.
* After a confirmed action the reply text is a fixed template, not LLM-written.

### 5.6 Grounding and honest replies (G1 / G2 / G3)
* **G1 – no order answer without order data.** If no tool ran in a turn and the message is about orders, delivery, returns, refunds, warranty or cancellation (or names an order like `SS-10512`), a model reply with route `answer`/`no_answer` is replaced by "Sorry, I couldn't look that up just now, so I can't answer it reliably. Please try again in a moment." This catches invented statuses, including for another customer's order. Questions back to the customer (`clarify`) and `out_of_scope` replies are not changed.
* **G2 – no false success claims.** A normal chat turn never writes; only a confirmed "yes" does. So if a reply in a normal turn claims that something was created/submitted/opened/raised ("Done! I have created your return request", "your request ID is…"), it is replaced: by the Python-built proposal text when a proposal is waiting, otherwise by "I haven't created or changed anything yet, and nothing was saved…". The reply after a real confirmed write is not affected. A real order status such as "SS-10117 has been cancelled" is not treated as a claim.
* **G3 – safe recovery from invented tool names.** `openai/gpt-oss-120b` on Groq sometimes sends its final reply as a call to a tool that does not exist (`answer`, `json`, `JSON`); Groq rejects it with HTTP 400. The agent recovers by using the reply inside the rejected call, or by asking once more without tools, and then applies G1 and G2. Each recovery writes one log line without any message, order or answer content (section 5.8).
* Email addresses in a reply that no tool returned are replaced with "our support team".

### 5.7 Multiple-order clarification
Problem seen in a live test: "Has my charger been delivered yet?" from a customer with three charger
orders was answered for one of them, without asking which.

What was added:
* **A note in the tool result.** When `get_orders` returns a list with **more than one** order, the
  result gets an extra `note` field (`MULTIPLE_ORDERS_NOTE` in `app/tools.py`): if the customer's words
  could mean more than one order or item and no order ID was given, do not pick one (not even the
  newest); list each matching order with its order ID, product name and order date, and ask which one
  they mean, with route `clarify`. The order data itself is unchanged, and a single-order lookup
  (`order_id` given) gets no note.
* **A prompt rule.** The "ASK WHEN UNSURE" rule in `app/prompts.py` now applies to every kind of
  request: order tracking, delivery status, warranty, return eligibility and return requests.
* The five tool names and schemas did not change (a test compares a fingerprint of all schemas).

**This is guidance for the model, not deterministic Python enforcement.** Python does not check
whether the model picked one order out of several. The model can still choose one order, so a
clarifying question is likely but **not guaranteed**. What Python still guarantees: no return or ticket
is saved without the customer's clear yes to a proposal that names the order.

### 5.8 Request log
Every chat request writes exactly one summary line (logger `resolvebot`, level INFO), also when the request fails:

```
INFO resolvebot: chat request_id=3f2a… path=rejected_do_it llm_calls=0 tool_calls=0 route=clarify pending_confirmation=false elapsed_ms=4
```

* `path`: `executed_pending` (a confirmed action ran), `rejected_do_it` (fixed reply, no LLM), `tool_loop` (normal LLM turn) or `error`.
* `llm_calls` is **measured** where requests are sent to the LLM provider (`app/llm.py`), including 429 retries and the "retry without tools" recovery. It is a request-scoped `contextvars` counter, so concurrent chats never share it, and it is reset at the end of every request, also after an exception.
* `request_id` is the same ID returned in the response, so a reply can be matched to its log line.
* Invalid-tool recovery (G3) adds one line, `invalid_tool_recovery=failed_generation | retry_without_tools | gave_up_no_time | retry_failed`, with no message, order or answer content.
* The line never contains the customer's message, customer ID, session ID, order numbers, tool arguments, answer text or API keys.

### 5.9 Groq reasoning passthrough (optional)
* Setting: `LLM_REASONING_PASSTHROUGH` (default `false`). Accepted "on" values: `1`, `true`, `yes`, `on`.
* It is used only when **all** of these hold: the flag is on, `LLM_PROVIDER=groq`, and the model is
  exactly `openai/gpt-oss-120b`. With any other provider or model the flag does nothing.
* What it does: after a tool call, the model's own `reasoning` text is sent back unchanged on that
  assistant tool-call message in the next request of the **same** customer message, as OpenAI's
  gpt-oss guidance recommends. Only a non-empty text is sent.
* It is never stored in chat history, never logged and never returned to the customer.
* Groq does not document this field on input messages, so it is off by default. It also sends more
  tokens, which makes free-tier rate limits (HTTP 429) more likely.
* Purpose: to try to reduce invented `answer` tool calls (G3). Its effect has **not** been shown
  (see section 8).

## 6. Tests and verification

### 6.1 Automated tests (offline)
```bash
pytest -q
```
* A scripted fake LLM is used: no API key and no network are needed, and no LLM provider is called.
* `data/shopsphere.db` must be present; the tests work on a temporary copy of it and never change the
  real file. Tests that write compare rows before and after on that copy, so they also pass on a
  database that already has rows.

**Latest verified result: 132 passed, 0 failed, 0 skipped** (final regression run after the
multiple-order change; network access blocked during the run; a clean copy of the provided database).

| Test file | Tests |
|---|---|
| `test_rules.py` | 5 |
| `test_confirmation.py` | 3 |
| `test_api_flow.py` | 7 |
| `test_robustness.py` | 16 |
| `test_requirements.py` | 36 |
| `test_logging.py` | 8 |
| `test_grounding.py` | 15 |
| `test_prompts.py` | 7 |
| `test_reasoning_passthrough.py` | 22 |
| `test_multiple_orders.py` | 13 |
| **Total** | **132** |

One `ERROR … Unhandled error` line may appear in the captured log output. It comes from a test that
crashes a request on purpose to check the safe "Sorry, something went wrong" reply; it is not a failure.

### 6.2 Live verification (manual, real LLM)
These are **manual checks against the real Groq model** (`openai/gpt-oss-120b`), run after the
multiple-order change. They are separate from the automated tests above, use a small sample, and an LLM
can answer differently on another run.

| Check | Expected | Result |
|---|---|---|
| Delivery question about "my charger" (customer with several charger orders, no order ID) | route `clarify`, lists the matching orders | PASS |
| Return request for "my charger" (same customer, no order ID) | route `clarify`, no proposal, nothing saved | PASS |
| Tracking a single order by its order ID | route `answer` with that order's status | PASS |

## 7. Assumptions
* A **cancelled** order can't be cancelled again. The PDF's error list has no code for this case, so it returns `ORDER_ALREADY_SHIPPED` (the list's only "can't be cancelled" code) with the message "Order … is already cancelled, so it can't be cancelled again." Only the 11 codes from the PDF are used for business decisions.
* `get_orders` with an unknown `status` filter returns `INVALID_STATUS` (also an added code).
* "Delivered" means `orders.status = 'delivered'` and a `shipments.delivered_at` value exists. The delivery date is the date part of `delivered_at`.
* For multi-item returns, each check (non-returnable, window, opened) is run over all items before the next check. The first failing item is reported.
* Input check order: order → items → reason → delivered. An unknown order always wins, so nothing leaks.
* `created_at` = APP_TODAY's date + the current wall-clock time, so the machine's date is never used.
* Warranty ticket: optional `item_ids` narrows the check to the faulty item. Without it, the order is allowed if any item is under warranty, as the PDF says.
* Chat memory is in-process (lost on restart). Only user/assistant texts are kept, not tool results; the bot re-reads orders when needed.
* After a confirmed action the reply text is a fixed template, not LLM-written. It's deterministic and doesn't need an extra LLM call.
* **Request vs question.** If the customer's message is a request (does not end with "?" and does not start with can / could / is / how / ...), `check_return_eligibility` said eligible, the customer's own words state the reason, but the model only *offered*, Python turns it into the proposal (re-checked, `pending_confirmation`, nothing saved). A question ("Can I return it?") only gets an answer and an offer.
* If the LLM fails or runs out of time while a proposal is waiting, the proposal text is built in Python ("I can open a cancellation ticket for order SS-10530. Shall I go ahead?").
* **Citations for return decisions.** A return proposal, an "eligible" answer or a "no, because …" answer cites the policy section behind the decision. If the model did not cite one, Python runs a targeted `search_policy` (e.g. "items that cannot be returned" for `NON_RETURNABLE`), cites the top current policy section, and lists that search in `tool_calls`. No section IDs or numbers are hard-coded. No citation is added for `ORDER_NOT_FOUND`, `INVALID_ITEM` or `INVALID_REASON`.
* A store question the policies don't cover (e.g. "Do you sell refurbished drones?") is `no_answer`, not `out_of_scope`.
* Only the "main columns" from TASK.pdf are required. Extra columns (`tracking_no`, `original_eta`, `defect_reported`, ...) are read when present, so a DB without them still works.
* When a proposal is discarded, the LLM is told which call and arguments were dropped, so a change like "just the power bank" becomes a new proposal with the new details. An identical re-proposal in that same turn is blocked (Fix B, section 5.5).
* If a reply would take longer than `REPLY_DEADLINE_SECONDS`, the loop stops and returns a polite "please ask again" answer with route `answer`.
* "Delivered" for tracking uses `shipments.eta` as the expected delivery date. For a `delayed` shipment the revised `eta` is shown, and `original_eta` is also passed to the LLM.

## 8. Known limitations
* **Invalid `answer` tool calls still happen.** Some models (seen with `openai/gpt-oss-120b` on Groq) try to send the final reply as a call to a non-existent `answer` tool. The agent recovers safely (G3): it uses the JSON inside the rejected call, or asks once more without tools. The prompt wording and the reasoning passthrough were added to reduce this, but their effect is **not statistically proven** (small, mixed live samples).
* **Reasoning passthrough** is undocumented by Groq, off by default, and uses more tokens.
* **Groq free-tier rate limits.** On free LLM tiers (e.g. Groq on-demand: ~8,000 tokens/minute for `openai/gpt-oss-120b`) one chat with several tool steps uses a big part of the minute. On HTTP 429 the client waits the time the provider asks for, but only while the reply still fits under `REPLY_DEADLINE_SECONDS`; otherwise it answers "Sorry, I couldn't complete that just now". `scripts/try_chats.py` pauses `PAUSE` seconds (default 30) between chats for this reason.
* **Multiple-order clarification is not guaranteed** (section 5.7). It is model guidance (tool-result note + prompt rule), not Python enforcement, and it has only been checked live on a small sample.
* **G1 / G2 are keyword-based.** G1 recognises order topics by keywords and order IDs. A follow-up such as "where is it now?" (no keyword) is not covered; G2 recognises common English success phrasings, so unusual wordings may slip through (nothing is ever saved by them either way).
* **In-memory sessions.** Sessions are not persisted (lost on restart) and never expire.
* **Keyword-based BM25 policy search.** A question phrased with very different words from the policy text may miss the right paragraph (no semantic embeddings).
* Whether a message is a *request* ("return it") or only a *question* ("can I return it?") is decided by the LLM. Python guarantees nothing is saved without a yes, but a weaker model may sometimes make a proposal when it should only have offered.
* Route (`clarify` / `no_answer` / `out_of_scope`) and citations come from the LLM's final JSON. Python overrides the safety-critical cases: ORDER_NOT_FOUND, proposals, empty citations for no_answer/out_of_scope, and dropping citations that search did not return. If the LLM does not follow the JSON format, the text is still returned with route `answer`.
* A reply that contains "do it" **and** new details after a proposal ("do it for just the power bank") gets the fixed clarification, not a new proposal in that turn; the customer has to send the change again. This keeps "do it" from ever reaching the model while a proposal is open.
* Whether a warranty `summary` change is "new details" is a word-overlap rule (new words that the customer actually wrote). Rare phrasings may be judged either way; the safe outcome is a clarification, never a save.
* The yes-check is a small fixed vocabulary. Unusual confirmations ("absolutely, make it so") are treated as "not yes", so the proposal is discarded (the safe side).
* If a request crashes unexpectedly, the safe "Sorry, something went wrong" reply carries a new `request_id`, not the one in the `path=error` log line.
* `llm_calls` counts requests the app *sent*; a request that failed on the network (e.g. "Connection error.") still counts as one.
* No duplicate check: the same return can be requested twice in two different chats.

## 9. Example chats
Real outputs from `python scripts/try_chats.py` (Groq, `openai/gpt-oss-120b`, APP_TODAY 2026-07-01,
sample data), recorded on 28 Nov 2026. Request IDs shortened.

> These were recorded **before** several later fixes, so some details differ from the current
> behaviour: for example, the proposal in example 2 had no citation (Python now adds the policy
> citation for return proposals). The fixes are listed after the examples. LLM wording also varies
> between runs.

**1. Track an order** (C1009)
```
> Where is order SS-10512?
route: answer | tools: get_orders(success)
"Your order SS-10512 was shipped via SwiftPost Logistics and is currently in transit. The tracking
 number is SWP311402977, and it's expected to arrive on 3 July 2026."
```

**2. Return in two steps: propose, then do** (C1009)
```
> Return the speaker from SS-10458, I changed my mind.
route: answer | pending_confirmation: true
tools: get_orders(success), check_return_eligibility(success), create_return_request(pending_confirmation)
"I can set up a return for the Nimbra Smart Speaker (order SS-10458) since it's still within the
 30-day return window. I'll create a return request for you. Shall I go ahead?"

> Yes, go ahead.
route: answer | pending_confirmation: false | tools: create_return_request(success)
"Done! I've created your return request for Nimbra Smart Speaker from order SS-10458.
 Your request ID is 22cea10c-...."
```

**3. Question only: answer + offer, no proposal** (C1009)
```
> Can I return the speaker from SS-10458?
route: answer | pending_confirmation: false
citations: returns_policy §2.1, returns_policy §2.2
"Yes, the Nimbra Smart Speaker from order SS-10458 is eligible for a return. You have until 21 July 2026
 (30 calendar days from delivery) to start the return. Would you like me to create a return request for you?"
```

**4. Cancellation, then "no"** (C1039)
```
> Please cancel order SS-10530.
route: answer | pending_confirmation: true | tools: ..., create_support_ticket(pending_confirmation)
"I can open a cancellation ticket for order SS-10530. Shall I go ahead?"
> no
route: answer | pending_confirmation: false | tools: []      (nothing saved)
"Alright, I won't proceed with the cancellation. If you change your mind, just let me know!"
```

**5. Cancel an order that has shipped** (C1002)
```
> Please cancel order SS-10265.
route: answer | tools: get_orders(success), create_support_ticket(error: ORDER_ALREADY_SHIPPED)
"I'm sorry, but order SS-10265 has already shipped, so it can no longer be cancelled."
```

**6. Ambiguous item: clarify** (C1024)
```
> I want to return my charger
route: clarify | tools: get_orders(success)
"Could you tell me which charger you'd like to return? For example, the Voltix 30W Car Charger
 (order SS-10503), the Nimbra 20W Fast Charger (order SS-10489), or the Voltix 65W USB-C Charger
 (order SS-10471). ..."
```

**7. Someone else's order** (C1001 asks about C1009's order)
```
> Where is order SS-10458?
route: no_answer | citations: [] | tools: get_orders(error: ORDER_NOT_FOUND)
"I couldn't find that order on your account."
```

**8. Policy question and a future policy change** (C1009)
```
> How many days do I have to return something?
route: answer | citations: returns_policy §2.1, returns_policy §2.2
"You have 30 calendar days from the delivery date to start a return. Day 0 is the delivery date and
 Day 30 is the last day you can initiate the return, and this includes weekends and public holidays."

> Are shipping fees changing?
route: answer | citations: shipping_policy §2.1, shipping_policy_update §1.1
"Our current standard shipping fee is ₹99 per order, and orders over ₹2,999 ship free. A new fee of
 ₹149 will start on 1 August 2026, but the existing rates remain in effect today."
```

**9. Out of scope** (C1009)
```
> What's the weather in Chennai?
route: out_of_scope | citations: [] | tools: []
"I'm sorry, but I can only help with ShopSphere orders, returns, warranties, cancellations, and store policies."
```

Issues found in these runs and in later audits, all fixed and covered by tests:
* "just do it" / "do it" were accepted as a yes after a proposal. Now they never authorise a write.
* Return proposals and eligibility answers often had no citation because the model skipped
  `search_policy`. Python now cites the policy section behind the decision, found with a logged
  `search_policy` call.
* A cancelled order returned a code that is not in the PDF list; it now returns `ORDER_ALREADY_SHIPPED`.
* After a proposal, "just do it" was correctly not treated as a yes, but the same message let the model
  (or the Python safety net) propose the identical action again, so a following "Yes" saved it. Now a
  "do it" reply gets a fixed clarification without an LLM call (Fix A), and an identical re-proposal in a
  rejecting turn is blocked (Fix B).
* The tests assumed `return_requests` / `support_tickets` were empty; they now compare rows before/after
  and run against a DB copy that already contains rows.
* "Return the speaker from SS-10458" with **no reason**: the model guessed `changed_mind`, and the
  request-vs-question safety net turned it into a proposal. Now a proposal is only built by Python when
  the customer's own words state the reason; otherwise the bot asks.
* For "Do you sell refurbished drones?" (`no_answer`, correct) the model invented an email address.
  Email addresses that no tool returned are now replaced with "our support team".
* An audit found that nothing stopped a model reply from answering an order question without any tool
  call, or from claiming a return was "created" before the yes. G1 and G2 now replace such replies
  (section 5.6).
* "Has my charger been delivered yet?" (three charger orders) was answered for one order without asking.
  The multiple-order note and prompt rule were added (section 5.7); live re-checks passed (section 6.2).

## 10. Use of AI coding assistants

I used Claude (Anthropic's AI assistant) as a coding assistant on this project. The task allows this.

**What the assistant did**
* Reviewed the code against TASK.pdf and listed the gaps.
* Wrote most of the changes that followed: support for several LLM providers, the 25-second reply
  deadline, the HTTP 429 wait-and-retry, recovery when the model calls a tool that does not exist,
  `null` tool arguments, the strict yes check, policy citations for return decisions, only the
  PDF's error codes, the request-vs-question safety net with the "reason must be stated" check,
  removing invented email addresses, and the UTF-8 response header and `/docs` test page.
* Later changes: Fix A/B for rejected confirmations, the request log with the `llm_calls` counter,
  G1/G2/G3, the system-prompt wording changes, the optional reasoning passthrough, and the
  multiple-order note and prompt rule.
* Wrote most of the automated tests in `tests/`.
* Did full audits of the project (including a final regression run) and proposed prioritised fix lists.

**What I did**
* Ran the service and the tests on my own machine (Windows, Python 3.12, `uv`).
* Tested it with real chats against Groq: first `llama-3.3-70b-versatile` (my account had no
  access), then `openai/gpt-oss-120b`. I fed the real server logs and replies back to the
  assistant, and that is how most of the bugs in sections 8 and 9 were found.
* Ran the live checks in section 6.2.
* Chose the model, reviewed the audits, and decided which fixes to apply.
* Read and understood every file and can explain each part, especially `rules.py` (business
  decisions), `agent.py` `handle()` (the yes step) and `tools.load_order()` (customer isolation).

No API key, real customer data or confidential material was shared outside my machine and the
assistant session.
