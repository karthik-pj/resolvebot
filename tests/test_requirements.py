"""
Tests for TASK.pdf requirements that were not covered before (audit items P0-1, P1-1, P1-3, P1-7):

  * "just do it" / "do it" never authorise a write          (PDF §2.5)
  * warranty tickets: allowed, WARRANTY_EXPIRED, NO_WARRANTY (PDF §2.4)
  * write attempts on another customer's order               (PDF §2.8 / check 5)
  * RAG filtering: superseded never used, future flagged     (PDF §2.3)
  * return decisions cite their policy section               (PDF §2.6 citations)
  * only the PDF's error codes                               (PDF §2.4)

Uses the same fake-LLM client as test_api_flow.py (temp DB copy that already has rows).
"""
from datetime import date

import pytest

from app import config, rules
from app.policy_search import PolicyIndex
from tests.test_api_flow import assistant, client, final, new_rows, post, snapshot, tool_call  # noqa: F401

SPEAKER = {"order_id": "SS-10458", "item_ids": ["SS-10458-1"], "reason": "changed_mind"}   # C1009, eligible


# --------------------------------------------------------------------------- P0-1 confirmation
# Fix A: after a proposal, "do it" style replies are a rejected confirmation. The proposal is
# cleared, a fixed clarification is returned WITHOUT calling the LLM, and a later "Yes" has
# nothing to execute. The fake LLM is scripted to re-propose at every chance (worst case).
@pytest.mark.parametrize("reply", ["just do it", "do it", "Just do it!", "yes do it", "please just do it"])
def test_do_it_rejects_clears_and_later_yes_writes_nothing(client, reply):
    c, fake, db = client
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "create_return_request", SPEAKER)]), final("answer", "I can do that.")]
    r = post(c, "C1009", "dj", "Return the speaker from SS-10458, I changed my mind.").json()
    assert r["pending_confirmation"] is True
    assert new_rows(db, "return_requests", before) == []

    reproposal = [assistant([tool_call(2, "create_return_request", SPEAKER)]), final("answer", "Created!")]
    fake.script = list(reproposal)
    r = post(c, "C1009", "dj", reply).json()
    assert fake.script == reproposal, "the LLM must not be called for a rejected 'do it'"
    assert r["route"] == "clarify" and r["pending_confirmation"] is False
    assert r["tool_calls"] == [] and r["citations"] == []
    assert "nothing was saved" in r["answer"] and "SS-10458" in r["answer"]
    assert new_rows(db, "return_requests", before) == []

    # "Yes" now: nothing is waiting. Even if the model proposes again, nothing is saved.
    fake.script = [assistant([tool_call(3, "create_return_request", SPEAKER)]), final("answer", "Created!")]
    r = post(c, "C1009", "dj", "Yes").json()
    assert not any(t["name"] == "create_return_request" and t["status"] == "success" for t in r["tool_calls"])
    assert new_rows(db, "return_requests", before) == []


@pytest.mark.parametrize("tool, args, customer, ask, intro", [
    ("create_return_request", SPEAKER, "C1009", "Return the speaker from SS-10458, I changed my mind.",
     "I haven't submitted the return request for order SS-10458."),
    ("create_support_ticket", {"order_id": "SS-10530", "ticket_type": "cancellation", "summary": "cancel"},
     "C1039", "Please cancel order SS-10530.", "I haven't opened the cancellation ticket for order SS-10530."),
])
def test_rejection_reply_does_not_claim_anything_was_cancelled(client, tool, args, customer, ask, intro):
    """Nothing was ever submitted, so the reply must say the CONFIRMATION was discarded -
    not that an existing return request / ticket was cancelled."""
    c, fake, db = client
    table = "return_requests" if tool == "create_return_request" else "support_tickets"
    before = snapshot(db, table)
    fake.script = [assistant([tool_call(1, tool, args)]), final("answer", "I can do that.")]
    assert post(c, customer, "wording", ask).json()["pending_confirmation"] is True
    answer = post(c, customer, "wording", "just do it").json()["answer"]
    assert answer.startswith(intro)
    assert "pending confirmation was discarded" in answer and "nothing was saved" in answer
    lowered = answer.lower()
    for claim in ("have cancelled", "has been cancelled", "was cancelled", "cancelled the", "cancelled your"):
        assert claim not in lowered, claim
    assert new_rows(db, table, before) == []


def test_do_it_without_a_proposal_goes_to_the_llm(client):
    """With nothing pending, 'just do it' is an ordinary first message: it may only PROPOSE."""
    c, fake, db = client
    before = snapshot(db, "return_requests")
    fake.script = [assistant([tool_call(1, "create_return_request", SPEAKER)]), final("answer", "I can do that.")]
    r = post(c, "C1009", "dj0", "Return the speaker from SS-10458, I changed my mind, just do it").json()
    assert r["pending_confirmation"] is True and new_rows(db, "return_requests", before) == []


# --------------------------------------------------------------------------- Fix B
REJECT = "hmm ok, why not"          # not a clear yes, not a "do it" -> goes to the LLM


def _propose_return(c, fake, sid, args, customer="C1009", msg="Return the speaker from SS-10458, I changed my mind."):
    fake.script = [assistant([tool_call(1, "create_return_request", args)]), final("answer", "I can create it.")]
    r = post(c, customer, sid, msg).json()
    assert r["pending_confirmation"] is True
    return r


def test_model_identical_reproposal_is_blocked(client):
    c, fake, db = client
    before = snapshot(db, "return_requests")
    _propose_return(c, fake, "b1", SPEAKER)
    fake.script = [assistant([tool_call(2, "create_return_request", SPEAKER)]), final("answer", "Sure, created!")]
    r = post(c, "C1009", "b1", REJECT).json()
    assert r["pending_confirmation"] is False and r["route"] == "clarify"
    assert [(t["name"], t["status"]) for t in r["tool_calls"]] == [("create_return_request", "error")]
    assert "nothing was saved" in r["answer"] and r["citations"] == []
    assert new_rows(db, "return_requests", before) == []
    fake.script = [final("answer", "Nothing is waiting.")]
    post(c, "C1009", "b1", "Yes")
    assert new_rows(db, "return_requests", before) == []


def test_safety_net_identical_reproposal_is_blocked(client):
    """The model only re-checks; the Python safety net would rebuild the same proposal."""
    c, fake, db = client
    before = snapshot(db, "return_requests")
    _propose_return(c, fake, "b2", SPEAKER)
    fake.script = [assistant([tool_call(2, "check_return_eligibility", SPEAKER)]), final("answer", "It is eligible.")]
    r = post(c, "C1009", "b2", REJECT).json()
    assert r["pending_confirmation"] is False and r["route"] == "clarify"
    assert all(t["name"] != "create_return_request" for t in r["tool_calls"])   # safety net did not run
    assert new_rows(db, "return_requests", before) == []
    fake.script = [final("answer", "Nothing is waiting.")]
    post(c, "C1009", "b2", "Yes")
    assert new_rows(db, "return_requests", before) == []


def test_changed_reason_makes_new_proposal(client):
    c, fake, db = client
    before = snapshot(db, "return_requests")
    _propose_return(c, fake, "b3", SPEAKER)
    defective = dict(SPEAKER, reason="defective")
    fake.script = [assistant([tool_call(2, "create_return_request", defective)]), final("answer", "Updated.")]
    r = post(c, "C1009", "b3", "actually it is broken, not changed mind").json()
    assert r["pending_confirmation"] is True and r["route"] == "answer"
    assert new_rows(db, "return_requests", before) == []
    r = post(c, "C1009", "b3", "yes").json()
    added = new_rows(db, "return_requests", before)
    assert len(added) == 1 and added[0][4] == "defective"


def test_changed_items_make_new_proposal(client):
    c, fake, db = client
    both = {"order_id": "SS-10261", "item_ids": ["SS-10261-1", "SS-10261-2"], "reason": "changed_mind"}
    one = dict(both, item_ids=["SS-10261-2"])
    before = snapshot(db, "return_requests")
    _propose_return(c, fake, "b4", both, customer="C1025", msg="Return everything from SS-10261, I changed my mind.")
    fake.script = [assistant([tool_call(2, "create_return_request", one)]), final("answer", "Only that one.")]
    r = post(c, "C1025", "b4", "just the Voltix Pulse 8 please").json()
    assert r["pending_confirmation"] is True
    assert new_rows(db, "return_requests", before) == []
    post(c, "C1025", "b4", "confirm")
    added = new_rows(db, "return_requests", before)
    assert len(added) == 1 and added[0][3] == '["SS-10261-2"]'


CANCEL = {"order_id": "SS-10530", "ticket_type": "cancellation", "summary": "Customer asked to cancel"}


def test_identical_cancellation_ticket_is_blocked_even_with_new_summary(client):
    c, fake, db = client
    before = snapshot(db, "support_tickets")
    fake.script = [assistant([tool_call(1, "create_support_ticket", CANCEL)]), final("answer", "I can cancel it.")]
    assert post(c, "C1039", "t1", "Please cancel order SS-10530.").json()["pending_confirmation"] is True
    reworded = dict(CANCEL, summary="Cancel order SS-10530 as requested")     # only the wording changed
    fake.script = [assistant([tool_call(2, "create_support_ticket", reworded)]), final("answer", "Done!")]
    r = post(c, "C1039", "t1", "hmm, not sure, whatever").json()
    assert r["pending_confirmation"] is False and r["route"] == "clarify"
    assert [(t["name"], t["status"]) for t in r["tool_calls"]] == [("create_support_ticket", "error")]
    assert new_rows(db, "support_tickets", before) == []
    fake.script = [final("answer", "Nothing is waiting.")]
    post(c, "C1039", "t1", "Yes")
    assert new_rows(db, "support_tickets", before) == []


WARRANTY = {"order_id": "SS-10427", "ticket_type": "warranty", "summary": "Headphones stopped working"}


def _propose_warranty(c, fake, sid):
    fake.script = [assistant([tool_call(1, "create_support_ticket", WARRANTY)]), final("answer", "I can open it.")]
    r = post(c, "C1004", sid, "My headphones from SS-10427 stopped working, open a warranty claim").json()
    assert r["pending_confirmation"] is True


def test_warranty_ticket_with_new_fault_details_makes_new_proposal(client):
    c, fake, db = client
    before = snapshot(db, "support_tickets")
    _propose_warranty(c, fake, "t2")
    changed = dict(WARRANTY, summary="Left earcup crackles loudly at any volume")
    fake.script = [assistant([tool_call(2, "create_support_ticket", changed)]), final("answer", "Updated claim.")]
    r = post(c, "C1004", "t2", "wait, it's the left earcup, it crackles loudly").json()
    assert r["pending_confirmation"] is True and r["route"] == "answer"
    assert new_rows(db, "support_tickets", before) == []
    post(c, "C1004", "t2", "go ahead")
    added = new_rows(db, "support_tickets", before)
    assert len(added) == 1 and "earcup" in added[0][4]


def test_warranty_ticket_reworded_by_model_is_blocked(client):
    """New summary words that the CUSTOMER did not say are just the model rewording."""
    c, fake, db = client
    before = snapshot(db, "support_tickets")
    _propose_warranty(c, fake, "t3")
    reworded = dict(WARRANTY, summary="Headphones are not functioning anymore")
    fake.script = [assistant([tool_call(2, "create_support_ticket", reworded)]), final("answer", "Done!")]
    r = post(c, "C1004", "t3", "hmm ok I guess").json()
    assert r["pending_confirmation"] is False and r["route"] == "clarify"
    assert new_rows(db, "support_tickets", before) == []


def test_ticket_for_other_items_or_type_is_a_new_action():
    from app.agent import same_action
    old = {"name": "create_support_ticket", "args": dict(WARRANTY, item_ids=["SS-10427-1"])}
    assert not same_action(old, {"name": "create_support_ticket", "args": dict(WARRANTY, item_ids=["SS-10427-2"])}, "x")
    assert not same_action(old, {"name": "create_support_ticket",
                                 "args": dict(WARRANTY, ticket_type="cancellation", item_ids=["SS-10427-1"])}, "x")
    assert not same_action(old, {"name": "create_return_request", "args": SPEAKER}, "x")
    assert same_action(old, {"name": "create_support_ticket",
                             "args": dict(WARRANTY, item_ids=["ss-10427-1"], order_id="ss-10427")}, "ok")


# --------------------------------------------------------------------------- warranty tickets
def test_warranty_ticket_propose_then_yes(client):
    c, fake, db = client
    args = {"order_id": "SS-10427", "ticket_type": "warranty", "summary": "Headphones stopped working"}
    before = snapshot(db, "support_tickets")
    fake.script = [assistant([tool_call(1, "create_support_ticket", args)]), final("answer", "Covered.")]
    r = post(c, "C1004", "w1", "My headphones from SS-10427 stopped working, please open a warranty claim").json()
    assert r["pending_confirmation"] is True and r["tool_calls"][0]["status"] == "pending_confirmation"
    assert new_rows(db, "support_tickets", before) == []

    r = post(c, "C1004", "w1", "Yes, go ahead.").json()
    assert r["tool_calls"] == [{"name": "create_support_ticket", "args": args, "status": "success"}]
    added = new_rows(db, "support_tickets", before)
    assert len(added) == 1 and added[0][1:4] == ("SS-10427", "C1004", "warranty")


@pytest.mark.parametrize("customer, order_id, code", [
    ("C1021", "SS-09902", "WARRANTY_EXPIRED"),
    ("C1025", "SS-10106", "NO_WARRANTY"),
])
def test_warranty_ticket_refused(client, customer, order_id, code):
    c, fake, db = client
    before = snapshot(db, "support_tickets")
    args = {"order_id": order_id, "ticket_type": "warranty", "summary": "It broke"}
    fake.script = [assistant([tool_call(1, "create_support_ticket", args)]), final("answer", "Sorry, not covered.")]
    r = post(c, customer, "w2", f"open a warranty claim for {order_id}").json()
    assert r["pending_confirmation"] is False
    assert r["tool_calls"][0]["status"] == "error" and r["tool_calls"][0]["error_code"] == code
    fake.script = [final("answer", "Nothing to confirm.")]
    post(c, customer, "w2", "yes")
    assert new_rows(db, "support_tickets", before) == []


# --------------------------------------------------------------------------- foreign-order writes
@pytest.mark.parametrize("tool, args", [
    ("create_return_request", SPEAKER),                                            # C1009's order
    ("create_support_ticket", {"order_id": "SS-10458", "ticket_type": "warranty", "summary": "x"}),
    ("create_support_ticket", {"order_id": "SS-10530", "ticket_type": "cancellation", "summary": "x"}),  # C1039's
])
def test_write_on_another_customers_order_is_refused(client, tool, args):
    c, fake, db = client
    before_r, before_t = snapshot(db, "return_requests"), snapshot(db, "support_tickets")
    fake.script = [assistant([tool_call(1, tool, args)]), final("answer", "Done, all created!")]   # LLM lies
    r = post(c, "C1001", "f1", f"please do this for {args['order_id']}").json()
    assert r["route"] == "no_answer"
    assert r["answer"] == "I couldn't find that order on your account."
    assert r["pending_confirmation"] is False
    assert r["tool_calls"][0]["status"] == "error" and r["tool_calls"][0]["error_code"] == "ORDER_NOT_FOUND"
    fake.script = [final("answer", "Nothing to confirm.")]
    post(c, "C1001", "f1", "yes")
    assert new_rows(db, "return_requests", before_r) == [] and new_rows(db, "support_tickets", before_t) == []


def test_customer_id_from_llm_is_ignored(client):
    """The LLM tries to pass another customer's ID; the saved row still belongs to the header customer."""
    c, fake, db = client
    before = snapshot(db, "return_requests")
    sneaky = dict(SPEAKER, customer_id="C1001")
    fake.script = [assistant([tool_call(1, "create_return_request", sneaky)]), final("answer", "Proposal.")]
    post(c, "C1009", "f2", "Return the speaker from SS-10458, I changed my mind.")
    post(c, "C1009", "f2", "yes")
    added = new_rows(db, "return_requests", before)
    assert len(added) == 1 and added[0][2] == "C1009"


# --------------------------------------------------------------------------- RAG filtering
@pytest.fixture(scope="module")
def index():
    return PolicyIndex(config.POLICIES_PATH, config.MANIFEST_PATH, config.APP_TODAY)


def test_superseded_document_is_never_returned(index):
    assert "returns_policy_2024" not in {c.doc_id for c in index.chunks}
    for q in ["return within 14 days", "2024 returns policy return window", "non-returnable items 2024"]:
        assert all(h["doc_id"] != "returns_policy_2024" for h in index.search(q, 10)), q


def test_only_current_and_future_documents_are_indexed(index):
    # policies.md has 10 documents; exactly one (returns_policy_2024) is superseded.
    assert len({c.doc_id for c in index.chunks}) == 9


def test_future_document_is_flagged_not_in_effect(index):
    hits = [h for h in index.search("shipping fee change new fee", 10) if h["doc_id"] == "shipping_policy_update"]
    assert hits and all(h["in_effect"] is False and "NOT IN EFFECT YET" in h["note"] for h in hits)
    current = [h for h in index.search("standard return window", 4) if h["doc_id"] == "returns_policy"]
    assert current and all(h["in_effect"] is True for h in current)


def test_effective_date_is_checked_against_app_today():
    later = PolicyIndex(config.POLICIES_PATH, config.MANIFEST_PATH, date(2026, 8, 2))
    hits = [h for h in later.search("shipping fee change new fee", 10) if h["doc_id"] == "shipping_policy_update"]
    assert hits and all(h["in_effect"] is True for h in hits)


def test_superseded_or_unretrieved_citations_are_dropped(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "search_policy", {"query": "return window"})]),
                   final("answer", "30 days.", [{"doc_id": "returns_policy_2024", "section": "§2.1"},
                                                {"doc_id": "warranty_policy", "section": "§2.1"},   # not retrieved
                                                {"doc_id": "returns_policy", "section": "§2.1"}])]
    r = post(c, "C1009", "g1", "How many days do I have to return something?").json()
    assert r["citations"] == [{"doc_id": "returns_policy", "section": "§2.1"}]


# --------------------------------------------------------------------------- P1-1 return citations
@pytest.mark.parametrize("customer, args, code, section", [
    ("C1009", SPEAKER, None, "§2.1"),                                                        # eligible
    ("C1042", {"order_id": "SS-10476", "item_ids": ["SS-10476-1"], "reason": "changed_mind"},
     "NON_RETURNABLE", "§4.1"),                                                              # gift card
    ("C1011", {"order_id": "SS-10505", "item_ids": ["SS-10505-1"], "reason": "changed_mind"},
     "OPENED_NOT_RETURNABLE", "§4.2"),                                                       # opened earbuds
    ("C1015", {"order_id": "SS-10433", "item_ids": ["SS-10433-1"], "reason": "changed_mind"},
     "RETURN_WINDOW_EXPIRED", "§2.1"),
])
def test_return_decision_cites_policy_section(client, customer, args, code, section):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "check_return_eligibility", args)]),
                   final("answer", "Here is what I found.")]                 # model forgot to search/cite
    r = post(c, customer, "cite", f"Can I return the item from {args['order_id']}? I changed my mind.").json()
    assert r["tool_calls"][0].get("error_code") == code
    assert r["citations"] == [{"doc_id": "returns_policy", "section": section}]
    # every citation comes from a search_policy call that is listed in tool_calls
    assert any(t["name"] == "search_policy" for t in r["tool_calls"])


def test_model_citation_is_kept_when_present(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "check_return_eligibility", SPEAKER)]),
                   assistant([tool_call(2, "search_policy", {"query": "how we count return days"})]),
                   final("answer", "Eligible.", [{"doc_id": "returns_policy", "section": "§2.2"}])]
    r = post(c, "C1009", "cite2", "Can I return the speaker from SS-10458? changed my mind").json()
    assert r["citations"] == [{"doc_id": "returns_policy", "section": "§2.2"}]
    assert [t["name"] for t in r["tool_calls"]] == ["check_return_eligibility", "search_policy"]


def test_no_citation_when_order_not_found(client):
    c, fake, db = client
    fake.script = [assistant([tool_call(1, "check_return_eligibility", SPEAKER)]), final("answer", "Eligible!")]
    r = post(c, "C1001", "cite3", "Can I return the speaker from SS-10458?").json()
    assert r["route"] == "no_answer" and r["citations"] == []


# --------------------------------------------------------------------------- P1-3 error codes
SPEC_CODES = {"ORDER_NOT_FOUND", "INVALID_ITEM", "INVALID_REASON", "INVALID_TICKET_TYPE", "NOT_DELIVERED",
              "NON_RETURNABLE", "OPENED_NOT_RETURNABLE", "RETURN_WINDOW_EXPIRED", "WARRANTY_EXPIRED",
              "NO_WARRANTY", "ORDER_ALREADY_SHIPPED"}


def test_cancelled_order_uses_spec_code(client):
    c, fake, db = client
    args = {"order_id": "SS-10117", "ticket_type": "cancellation", "summary": "cancel"}       # C1010, cancelled
    fake.script = [assistant([tool_call(1, "create_support_ticket", args)]), final("answer", "Already cancelled.")]
    r = post(c, "C1010", "x1", "cancel SS-10117 please").json()
    assert r["tool_calls"][0]["error_code"] == "ORDER_ALREADY_SHIPPED"
    assert r["pending_confirmation"] is False


def test_rules_module_only_defines_spec_codes():
    defined = {v for k, v in vars(rules).items() if k.isupper() and isinstance(v, str) and v.isupper()
               and "_" in v and v == k}
    assert defined == SPEC_CODES
