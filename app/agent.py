"""
agent.py - the conversation brain (PDF §2.5).

Flow for every customer message
-------------------------------
            ┌──────────── is there a waiting proposal? ────────────┐
            │ yes                                                   │ no
   is the message a CLEAR yes? (confirmation.py)                    │
     │ yes                     │ no                                 │
     ▼                         ▼                                    │
  run the stored write     discard proposal ──────────────┐        │
  (re-checks rules) and                                    ▼        ▼
  report the result                              TOOL LOOP with the LLM
                                                 (max MAX_TOOL_CALLS calls)
                                                   - read tools run immediately
                                                   - write tools are only PRE-CHECKED
                                                     and stored as the proposal
                                                 then parse the final JSON and apply
                                                 safety overrides (route/citations).

The key safety property: the ONLY place that writes to the DB is
_execute_pending(), and it is only reached when (a) a proposal from the
PREVIOUS message exists and (b) this message is a clear yes.
"""
import json
import logging
import re
import time
import uuid

from app import config, db, rules, tools
from app.confirmation import is_clear_yes, is_do_it, looks_like_question, reason_stated
from app.llm import LLM, llm_call_count, start_llm_call_count, stop_llm_call_count
from app.policy_search import PolicyIndex
from app.prompts import DISCARDED_PROPOSAL_NOTE, FINAL_ANSWER_NUDGE, build_system_prompt
from app.sessions import Session

log = logging.getLogger("resolvebot")

ROUTES = ("answer", "clarify", "no_answer", "out_of_scope")
# Targeted policy searches used to cite the section behind a return decision (see _return_citation).
RETURN_CITATION_QUERIES = {
    "eligible_changed_mind": "return window days from delivery change of mind",
    "eligible_defective": "return defective or wrong item within return window",
    "RETURN_WINDOW_EXPIRED": "return window days from delivery change of mind",
    "NON_RETURNABLE": "items that cannot be returned",
    "OPENED_NOT_RETURNABLE": "opened earphones earbuds cannot be returned",
    "NOT_DELIVERED": "return start only after the order is delivered",
}
FALLBACK_PREFIXES = ("Sorry, I couldn't complete", "Sorry, this is taking longer")
REASONING_PASSTHROUGH_MODEL = "openai/gpt-oss-120b"   # the only model the passthrough applies to

# G1: messages that ask about the customer's own orders need retrieved data to be answered.
ORDER_DATA_PATTERN = re.compile(
    r"\bss-?\d{3,}\b|\b(?:order|orders|parcel|package|delivery|delivered|deliver|shipped|shipment|"
    r"tracking|track|return|returns|returned|refund|warranty|cancel|cancellation|cancelled)\b",
    re.IGNORECASE)
# G2: first-person / passive claims that a write happened. Deliberately NOT "cancelled" in the
# passive form, so a real order status ("SS-10117 has been cancelled") is not flagged.
_WRITE_VERBS = r"(?:created|submitted|opened|raised|filed|logged|registered|initiated)"
SUCCESS_CLAIM = re.compile(
    r"\b(?:i|we)(?:'ve|\s+have)?\s+(?:now\s+|just\s+|successfully\s+|already\s+)?"
    rf"(?:{_WRITE_VERBS}|cancelled|canceled)\b"
    rf"|\b(?:has|have)\s+(?:now\s+)?been\s+(?:successfully\s+)?{_WRITE_VERBS}\b"
    r"|\byour\s+(?:return\s+)?(?:request|ticket)\s+id\b"
    r"|^\s*done\b",
    re.IGNORECASE)
NO_WRITE_TEXT = ("I haven't created or changed anything yet, and nothing was saved. "
                 "If you'd like me to go ahead, tell me what you need and I'll check it first.")

UNGROUNDED_TEXT = ("Sorry, I couldn't look that up just now, so I can't answer it reliably. "
                   "Please try again in a moment.")
ASK = "Shall I go ahead?"


class Agent:
    def __init__(self, llm: LLM, policy_index: PolicyIndex):
        self.llm = llm
        self.policy_index = policy_index

    # ------------------------------------------------------------------ public
    def handle(self, session: Session, customer: dict, message: str) -> dict:
        """One chat message. Wraps _handle() with a request-scoped LLM call counter and ONE
        summary log line. The line holds only request_id, path, counts, route, pending flag and
        elapsed time - never the message, customer/session IDs, order numbers, tool arguments,
        answer text or keys."""
        request_id = str(uuid.uuid4())
        token = start_llm_call_count()
        started = time.monotonic()
        result, path = None, "error"
        try:
            result, path = self._handle(request_id, session, customer, message)
            return result
        finally:
            log.info("chat request_id=%s path=%s llm_calls=%d tool_calls=%d route=%s "
                     "pending_confirmation=%s elapsed_ms=%d",
                     request_id, path, llm_call_count(),
                     len(result["tool_calls"]) if result else 0,
                     result["route"] if result else "-",
                     "true" if result and result["pending_confirmation"] else "false",
                     round((time.monotonic() - started) * 1000))
            stop_llm_call_count(token)                  # reset, also after an exception

    def _handle(self, request_id: str, session: Session, customer: dict, message: str) -> tuple[dict, str]:
        """The chat logic (unchanged). Returns (response, path) where path is
        executed_pending | rejected_do_it | tool_loop."""
        conn = db.get_conn()
        try:
            ctx = tools.ToolContext(
                customer_id=customer["customer_id"], conn=conn, params=db.load_params(conn),
                today=config.APP_TODAY, policy_index=self.policy_index, top_k=config.POLICY_TOP_K,
            )

            # ---- Step 2 of "propose, then do" ----
            discarded = None
            if session.pending is not None:
                pending, session.pending = session.pending, None     # one shot: always cleared
                if is_clear_yes(message):
                    reply = self._execute_pending(ctx, pending)
                    self._remember(session, message, reply["answer"])
                    return {"request_id": request_id, **reply}, "executed_pending"
                discarded = pending                                    # "no" / anything else
                if is_do_it(message):
                    # Fix A: "just do it" / "do it" is a rejected confirmation. Fixed reply,
                    # NO LLM call, so nothing can re-propose the action in this turn.
                    reply = {"answer": describe_rejection(pending), "route": "clarify",
                             "citations": [], "tool_calls": [], "pending_confirmation": False}
                    self._remember(session, message, reply["answer"])
                    return {"request_id": request_id, **reply}, "rejected_do_it"

            reply = self._tool_loop(ctx, session, customer, message, discarded)
            self._remember(session, message, reply["answer"])
            return {"request_id": request_id, **reply}, "tool_loop"
        finally:
            conn.close()

    # ------------------------------------------------------- confirmed actions
    def _execute_pending(self, ctx: tools.ToolContext, pending: dict) -> dict:
        name, args = pending["name"], pending["args"]
        result = tools.run_tool(tools.WRITE_TOOLS[name], ctx, args)     # re-checks rules, then INSERT
        ok = "error_code" not in result
        call = {"name": name, "args": args, "status": "success" if ok else "error"}
        if not ok:
            call["error_code"] = result["error_code"]
            answer = f"I couldn't complete that: {result['message']} Nothing was saved."
        elif name == "create_return_request":
            names = ", ".join(i["product_name"] for i in result["items"])
            answer = (f"Done! I've created your return request for {names} from order "
                      f"{result['order_id']}. Your request ID is {result['request_id']}.")
        else:
            answer = (f"Done! I've opened a {result['ticket_type']} ticket for order "
                      f"{result['order_id']}. Your ticket ID is {result['ticket_id']}.")
        return {"answer": answer, "route": "answer", "citations": [],
                "tool_calls": [call], "pending_confirmation": False}

    def _reasoning_passthrough(self) -> bool:
        """Reasoning passthrough is on only when the flag is set AND the provider is Groq AND
        the model is exactly openai/gpt-oss-120b."""
        return (config.LLM_REASONING_PASSTHROUGH and config.LLM_PROVIDER == "groq"
                and getattr(self.llm, "model", None) == REASONING_PASSTHROUGH_MODEL)

    # --------------------------------------------------------------- tool loop
    def _tool_loop(self, ctx, session: Session, customer: dict, message: str,
                   discarded: dict | None) -> dict:
        messages = [{"role": "system", "content": build_system_prompt(ctx.today, customer["full_name"])}]
        messages += session.history[-config.MAX_HISTORY_MESSAGES:]
        if discarded:
            # Tell the LLM WHAT was dropped, so "just the power bank" can become a new proposal.
            note = DISCARDED_PROPOSAL_NOTE.format(name=discarded["name"],
                                                  args=json.dumps(discarded["args"]))
            messages.append({"role": "system", "content": note})
        messages.append({"role": "user", "content": message})

        log_calls: list[dict] = []          # what we report in "tool_calls"
        retrieved: set[tuple] = set()       # (doc_id, section) actually returned by search_policy
        seen_text: list[str] = []           # raw tool output, to check contact details against
        new_pending: dict | None = None
        last_eligible: dict | None = None  # args of the last successful check_return_eligibility
        return_outcome: dict | None = None # last return decision (eligible / error code) -> citation
        not_found_orders: set[str] = set()
        found_orders: set[str] = set()
        final_text = None
        timed_out = False
        started = time.monotonic()

        while True:
            budget_left = config.MAX_TOOL_CALLS - len(log_calls)
            remaining = config.REPLY_DEADLINE_SECONDS - (time.monotonic() - started)
            if remaining < 2:
                # 30-second rule: stop and answer politely instead of running over.
                timed_out = True
                break
            try:
                msg = self.llm.chat(messages, tools.TOOL_SCHEMAS if budget_left > 0 else None,
                                    timeout=remaining)
            except Exception as exc:  # noqa: BLE001
                log.warning("LLM call failed: %s", exc)
                final_text = self._recover_from_bad_tool_call(exc, messages, started)
                break

            if not msg.tool_calls:
                final_text = msg.content
                break

            # Record the assistant's tool request in the transcript (protocol requirement).
            echo = {
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                               for tc in msg.tool_calls],
            }
            reasoning = getattr(msg, "reasoning", None)
            if self._reasoning_passthrough() and isinstance(reasoning, str) and reasoning.strip():
                # Unchanged, only on this tool-call echo, only inside this turn's request
                # messages - never in history, responses or logs.
                echo["reasoning"] = reasoning
            messages.append(echo)

            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}") or {}
                except json.JSONDecodeError:
                    args = {}
                if len(log_calls) >= config.MAX_TOOL_CALLS:
                    result = {"error_code": "TOOL_LIMIT", "message": "Tool limit reached. Answer now."}
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result)})
                    continue

                result, status = self._run_one(ctx, name, args)
                entry = {"name": name, "args": args, "status": status}
                if "error_code" in result:
                    entry["error_code"] = result["error_code"]
                log_calls.append(entry)

                # bookkeeping for the post-processing below
                if name == "search_policy":
                    for hit in result.get("results", []):
                        retrieved.add((hit["doc_id"], hit["section"]))
                oid = str(args.get("order_id") or "").strip().upper()
                if oid:
                    if result.get("error_code") == rules.ORDER_NOT_FOUND:
                        not_found_orders.add(oid)
                    elif "error_code" not in result or result["error_code"] != rules.ORDER_NOT_FOUND:
                        found_orders.add(oid)
                if name in ("check_return_eligibility", "create_return_request"):
                    decision = result.get("check", result)     # a proposal wraps the check result
                    return_outcome = {"code": decision.get("error_code") or decision.get("result"),
                                      "reason": decision.get("reason") or args.get("reason")}
                if name == "check_return_eligibility" and result.get("result") == "eligible":
                    last_eligible = {"order_id": result["order_id"], "item_ids": result["item_ids"],
                                     "reason": result["reason"]}
                if status == "pending_confirmation":
                    # Only ONE proposal can wait: a later one replaces an earlier one.
                    for e in log_calls[:-1]:
                        if e["status"] == "pending_confirmation":
                            e["status"] = "replaced"
                    new_pending = {"name": name, "args": args,
                                   "text": describe_proposal(name, result.get("check", {}))}

                seen_text.append(json.dumps(result, default=str, ensure_ascii=False))
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(result, default=str)})

        if final_text is None and timed_out:
            final_text = json.dumps({"route": "answer", "citations": [], "answer":
                                     "Sorry, this is taking longer than expected. Could you please "
                                     "ask again, maybe one question at a time?"})

        # G1 grounding guard: an answer about the customer's orders / returns / warranty /
        # cancellation needs data retrieved IN THIS TURN. If no tool ran (e.g. the model's first
        # call was an invented tool and recovery returned its text, or it simply answered from
        # nothing), it must not state anything - including about another customer's order.
        # Questions back to the customer (clarify) and out_of_scope replies are left alone.
        draft = parse_final(final_text)
        if (not log_calls and needs_order_data(message) and draft["route"] in ("answer", "no_answer")
                and not draft["answer"].startswith(FALLBACK_PREFIXES)):   # our own fallbacks claim nothing
            final_text = json.dumps({"route": "answer", "citations": [], "answer": UNGROUNDED_TEXT})

        # Safety net: the customer ASKED for a return ("Return the speaker, I changed my mind"),
        # Python already said "eligible", but the model only offered instead of proposing.
        # Turn it into the proposal (still saves NOTHING - the customer must say yes next).
        # Only if the CUSTOMER stated the reason - a reason the model guessed must never become a proposal.
        user_texts = [message] + [m["content"] for m in session.history[-6:] if m["role"] == "user"]
        net_proposed = False
        if (new_pending is None and last_eligible and not looks_like_question(message)
                and reason_stated(user_texts, last_eligible["reason"])):
            check = tools.run_tool(tools.check_return_eligibility, ctx, last_eligible)
            if check.get("result") == "eligible":
                log_calls.append({"name": "create_return_request", "args": last_eligible,
                                  "status": "pending_confirmation"})
                new_pending = {"name": "create_return_request", "args": last_eligible,
                               "text": describe_proposal("create_return_request", check)}
                net_proposed = True

        # Fix B: in the turn that REJECTED a proposal, the same action must not be proposed
        # again - whether the model re-called the tool or the safety net above rebuilt it.
        # Changed details (other items / reason / order / ticket type / new fault details)
        # are still allowed, as TASK.pdf §2.5 requires.
        if discarded and new_pending and same_action(discarded, new_pending, message):
            if net_proposed:
                log_calls.pop()                                # Python-built entry: no tool was called
            for entry in log_calls:
                if entry["status"] == "pending_confirmation":
                    entry["status"] = "error"                  # the model's call was not accepted
            new_pending, return_outcome = None, None           # no proposal, no auto-citation
            final_text = json.dumps({"route": "clarify", "citations": [],
                                     "answer": describe_rejection(discarded)})

        auto_citation = self._return_citation(ctx, return_outcome, retrieved, log_calls)
        return self._finalise(final_text, log_calls, retrieved, new_pending,
                              not_found_orders, found_orders, session, " ".join(seen_text),
                              auto_citation)

    @staticmethod
    def _return_citation(ctx, outcome: dict | None, retrieved: set, log_calls: list) -> dict | None:
        """
        Return answers and proposals must cite the policy behind the decision, but the model
        often skips search_policy. Python finds the right section with a targeted policy
        search (no section IDs or numbers are hard-coded) and cites it. If that section was
        not already retrieved this turn, the search is logged in tool_calls, so every
        citation still comes from a search_policy call.
        """
        if not outcome:
            return None
        code = outcome.get("code")
        if code == "eligible":
            code = "eligible_defective" if outcome.get("reason") == "defective" else "eligible_changed_mind"
        query = RETURN_CITATION_QUERIES.get(code)
        if not query:
            return None                                    # e.g. ORDER_NOT_FOUND / INVALID_ITEM: nothing to cite
        hits = tools.search_policy(ctx, query).get("results", [])
        best = next((h for h in hits if h.get("doc_type") == "policy" and h.get("in_effect")), None)
        if best is None:
            return None
        key = (best["doc_id"], best["section"])
        if key not in retrieved:
            if len(log_calls) >= config.MAX_TOOL_CALLS:
                return None                                # respect the tool-call limit
            log_calls.append({"name": "search_policy", "args": {"query": query}, "status": "success"})
            retrieved.update((h["doc_id"], h["section"]) for h in hits)
        return {"doc_id": best["doc_id"], "section": best["section"]}

    def _recover_from_bad_tool_call(self, exc: Exception, messages: list[dict], started: float) -> str | None:
        """
        Some models (e.g. gpt-oss on Groq) try to send their FINAL reply by calling a
        made-up tool such as 'answer'. Groq rejects that with HTTP 400
        ("tool call validation failed" / code tool_use_failed).
          1. If the rejected output ("failed_generation") already holds our final JSON, use it.
          2. Otherwise ask once more WITHOUT tools, so the model must answer in text.
        Returns the final text, or None if recovery is not possible.
        """
        text = str(exc).lower()
        if not any(k in text for k in ("tool_use_failed", "tool call validation", "not in request.tools")):
            return None                                   # a real error (auth, network...) - give up
        body = getattr(exc, "body", None)
        err = body.get("error", body) if isinstance(body, dict) else {}
        failed = err.get("failed_generation") if isinstance(err, dict) else None
        found = _find_final_json(failed) if failed else None
        if found:
            log.info("invalid_tool_recovery=failed_generation")   # G3: path only, no content
            return json.dumps(found)                       # valid final JSON, just wrapped in a tool call
        remaining = config.REPLY_DEADLINE_SECONDS - (time.monotonic() - started)
        if remaining < 2:
            log.info("invalid_tool_recovery=gave_up_no_time")
            return None
        log.info("invalid_tool_recovery=retry_without_tools")
        retry = messages + [{"role": "system", "content": FINAL_ANSWER_NUDGE}]
        try:
            return self.llm.chat(retry, None, timeout=remaining).content
        except Exception as exc2:  # noqa: BLE001
            log.warning("LLM retry without tools failed: %s", exc2)
            log.info("invalid_tool_recovery=retry_failed")
            return None

    def _run_one(self, ctx, name: str, args: dict) -> tuple[dict, str]:
        """Read tools run. Write tools are only pre-checked -> proposal."""
        if name in tools.READ_TOOLS:
            result = tools.run_tool(tools.READ_TOOLS[name], ctx, args)
            return result, ("error" if "error_code" in result else "success")
        if name in tools.WRITE_TOOLS:
            check = tools.run_tool(tools.WRITE_PRECHECKS[name], ctx, args)
            if "error_code" in check:
                return check, "error"                     # rules say no -> nothing proposed
            return ({"status": "pending_confirmation", "check": check,
                     "message": "NOTHING SAVED YET. Describe this to the customer and ask "
                                "'Shall I go ahead?'. It is saved only if they reply yes."},
                    "pending_confirmation")
        return rules.error("UNKNOWN_TOOL", f"No tool named {name}."), "error"

    # ---------------------------------------------------------- post-process
    def _finalise(self, final_text, log_calls, retrieved, new_pending,
                  not_found_orders, found_orders, session, seen_text: str = "",
                  auto_citation: dict | None = None) -> dict:
        parsed = parse_final(final_text)
        route = parsed["route"]
        answer = parsed["answer"] or "Sorry, I couldn't complete that just now. Could you try again?"
        citations = [c for c in parsed["citations"] if (c["doc_id"], c["section"]) in retrieved]
        answer = strip_invented_contacts(answer, seen_text)

        # G2: this turn never writes (only _execute_pending does, after a clear yes), so any
        # claim that something was created/submitted here is false. Replace it with the
        # Python-built proposal text when a proposal is waiting, otherwise a neutral line.
        if claims_success(answer):
            answer = new_pending["text"] if new_pending is not None else NO_WRITE_TEXT

        # Override 1: order not found / someone else's order -> exact sentence.
        if not_found_orders and not (found_orders - not_found_orders) and new_pending is None:
            route, answer, citations = "no_answer", rules.ORDER_NOT_FOUND_TEXT, []

        # Override 2: a valid proposal is waiting -> it's an answer that asks for a yes.
        if new_pending is not None:
            route = "answer"
            if parsed["answer"] == "" or answer.startswith(FALLBACK_PREFIXES):
                answer = new_pending["text"]           # LLM failed/timed out: use the Python-built text
            elif ASK.lower() not in answer.lower():
                # Replace the model's own closing question ("Would you like me to...?") so we ask once.
                answer = re.sub(r"[^.!?]*\?\s*$", "", answer.rstrip()).rstrip() or answer
                answer = answer.rstrip() + " " + ASK

        # A return decision (proposal, "eligible" or "no, because ...") cites its policy section.
        if auto_citation and route == "answer" and not citations:
            citations = [auto_citation]

        # Route-specific rules from PDF §2.6.
        if route == "no_answer":
            citations = []
        if route == "out_of_scope":
            citations, log_calls, new_pending = [], [], None

        session.pending = new_pending
        return {"answer": answer, "route": route, "citations": citations,
                "tool_calls": log_calls, "pending_confirmation": new_pending is not None}

    @staticmethod
    def _remember(session: Session, user_msg: str, answer: str) -> None:
        session.history.append({"role": "user", "content": user_msg})
        session.history.append({"role": "assistant", "content": answer})
        session.history[:] = session.history[-config.MAX_HISTORY_MESSAGES:]


EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")


def strip_invented_contacts(answer: str, seen_text: str) -> str:
    """An email address the tools never returned is made up -> replace it with 'our support team'."""
    def fix(m):
        return m.group(0) if m.group(0).lower() in seen_text.lower() else "our support team"
    return EMAIL_RE.sub(fix, answer)


_STOPWORDS = {"this", "that", "with", "from", "have", "want", "please", "just", "order", "ticket",
              "warranty", "claim", "item", "items", "customer", "they", "them", "their", "would", "like",
              "your", "about", "what", "when", "then", "than", "also", "still", "really", "actually",
              "okay", "sure", "yeah", "maybe", "think", "open", "create", "cancel", "cancellation"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", (text or "").lower()) if w not in _STOPWORDS}


def _norm_items(items) -> tuple:
    if isinstance(items, str):
        items = [items]
    return tuple(sorted(str(i).strip().upper() for i in (items or [])))


def same_action(old: dict, new: dict, message: str) -> bool:
    """
    Is `new` the SAME action as the discarded proposal `old`? (Fix B)
      return : same order, same items, same reason.
      ticket : same order, same ticket type, same items, and
               - cancellation: the summary is only wording -> same action;
               - warranty: the summary describes the fault, so it is a real change when it
                 carries NEW details from the customer's current message (a content word that
                 is in the message and was not in the old summary). Mere rewording by the
                 model is the same action.
    """
    if old.get("name") != new.get("name"):
        return False
    a, b = old.get("args", {}), new.get("args", {})
    if str(a.get("order_id", "")).strip().upper() != str(b.get("order_id", "")).strip().upper():
        return False
    if _norm_items(a.get("item_ids")) != _norm_items(b.get("item_ids")):
        return False
    if old["name"] == "create_return_request":
        return str(a.get("reason", "")).strip().lower() == str(b.get("reason", "")).strip().lower()
    ticket_type = str(a.get("ticket_type", "")).strip().lower()
    if ticket_type != str(b.get("ticket_type", "")).strip().lower():
        return False
    if ticket_type == "cancellation":
        return True
    new_details = (_content_words(b.get("summary")) - _content_words(a.get("summary"))) & _content_words(message)
    return not new_details


def claims_success(answer: str) -> bool:
    """G2: does the reply claim that a return request / ticket was created or a change was made?"""
    return bool(SUCCESS_CLAIM.search(answer or ""))


def needs_order_data(message: str) -> bool:
    """G1: does this message ask about orders / returns / warranty / cancellation?"""
    return bool(ORDER_DATA_PATTERN.search(message or ""))


def describe_rejection(pending: dict) -> str:
    """Neutral reply when a proposal was not confirmed and must not be re-proposed in this turn.
    It must not sound as if an existing request/ticket was cancelled: nothing was ever submitted,
    only the pending confirmation was discarded."""
    args = pending.get("args", {})
    if pending.get("name") == "create_return_request":
        what = f"I haven't submitted the return request for order {args.get('order_id')}."
    else:
        what = f"I haven't opened the {args.get('ticket_type')} ticket for order {args.get('order_id')}."
    return (f"{what} The pending confirmation was discarded and nothing was saved. If you still want to "
            f"proceed, please ask again and reply \"yes\", \"confirm\" or \"go ahead\" when I ask you "
            f"to confirm. You can also tell me what you'd like to change.")


def describe_proposal(name: str, check: dict) -> str:
    """Plain-Python wording of a waiting proposal (used if the LLM's own text is missing)."""
    if name == "create_return_request" and check.get("items"):
        names = ", ".join(f"{i['product_name']} ({i['item_id']})" for i in check["items"])
        reason = "changed mind" if check.get("reason") == "changed_mind" else "defective"
        return (f"You can return {names} from order {check.get('order_id')} (reason: {reason}). "
                f"I can create the return request for you. {ASK}")
    if name == "create_support_ticket" and check.get("ticket_type"):
        return f"I can open a {check['ticket_type']} ticket for order {check.get('order_id')}. {ASK}"
    return f"I can do that for you. {ASK}"


def _find_final_json(value, depth: int = 0) -> dict | None:
    """Look inside a rejected tool call (dict, list or JSON string, maybe nested in
    'arguments') for an object that has a string 'answer' - i.e. our final reply."""
    if depth > 4 or value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        start, end = v.find("{"), v.rfind("}")
        if start == -1 or end <= start:
            return None
        try:
            value = json.loads(v[start:end + 1])
        except json.JSONDecodeError:
            return None
    if isinstance(value, dict):
        if isinstance(value.get("answer"), str) and value["answer"].strip():
            return value
        for v in value.values():
            hit = _find_final_json(v, depth + 1)
            if hit:
                return hit
    if isinstance(value, list):
        for v in value:
            hit = _find_final_json(v, depth + 1)
            if hit:
                return hit
    return None


def parse_final(text: str | None) -> dict:
    """Pull {"route","answer","citations"} out of the model's final text.
    Falls back gracefully if the model forgot the JSON format."""
    out = {"route": "answer", "answer": "", "citations": []}
    if not text:
        return out
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    data = None
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        out["answer"] = text.strip()
        return out
    route = str(data.get("route", "answer")).strip().lower()
    out["route"] = route if route in ROUTES else "answer"
    out["answer"] = str(data.get("answer", "")).strip()
    seen = set()
    for c in data.get("citations") or []:
        if isinstance(c, dict) and c.get("doc_id") and c.get("section"):
            section = str(c["section"]).strip()
            if not section.startswith("§"):
                section = "§" + section.lstrip("S ").strip()      # "2.1" -> "§2.1"
            key = (str(c["doc_id"]).strip(), section)
            if key not in seen:
                seen.add(key)
                out["citations"].append({"doc_id": key[0], "section": key[1]})
    return out
