"""Tests for app.tools: every tool, the safety rules and the human-review step.

Each test gets its own copy of a freshly seeded SQLite file (never data/bank.db), so
tests that block cards or create refunds do not affect each other.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
from sqlalchemy import select

from app.db import Card, PendingAction, Ticket, Transaction, Transfer, session_scope
from app.settings import get_intent_routing, get_settings
from app.tools import TOOLS, ToolContext, ToolError, decide_pending_action, execute_tool, list_pending_actions


@pytest.fixture
def call(bank) -> Callable:
    factory, _ = bank

    def _call(customer_id: str, tool: str, args: dict | None = None, **kw):
        return execute_tool(tool, args, ToolContext(customer_id=customer_id, session_factory=factory), **kw)
    return _call


def _active_card(factory, exclude_customers=()) -> tuple[str, str]:
    """(customer_id, card_id) of some active card."""
    with session_scope(factory) as s:
        for card in s.scalars(select(Card).where(Card.status == "active").order_by(Card.id)):
            if card.account.customer_id not in exclude_customers:
                return card.account.customer_id, card.id
    raise AssertionError("no active card")


# --------------------------------------------------------------------------- #
# Registry vs. routing config
# --------------------------------------------------------------------------- #
def test_every_routed_tool_exists_and_sensitivity_matches() -> None:
    routing = get_intent_routing()
    for flow in routing.flows.values():
        for name in flow.tools:
            assert name in TOOLS, name
            assert TOOLS[name].sensitive == (name in flow.sensitive_tools), name
    assert {n for n, t in TOOLS.items() if t.sensitive} == {"block_card", "request_refund"}


def test_declarations_are_json_schemas_without_customer_id() -> None:
    for spec in TOOLS.values():
        decl = spec.declaration()
        assert decl["description"] and decl["parameters"]["type"] == "object"
        assert "customer_id" not in decl["parameters"].get("properties", {})


# --------------------------------------------------------------------------- #
# Read-only tools
# --------------------------------------------------------------------------- #
def test_get_customer(call, bank) -> None:
    cust = bank[1].demo_customers["no_planted_issue"]
    r = call(cust, "get_customer")
    assert r.ok and r.output["customer_id"] == cust
    acc = r.output["accounts"][0]
    assert acc["iban_masked"].startswith("****")
    assert acc["pending_debits_eur"] == pytest.approx(acc["balance_eur"] - acc["available_eur"], abs=0.01)
    assert "email" not in r.output and "date_of_birth" not in r.output  # data minimisation


def test_get_customer_unknown_customer(call) -> None:
    r = call("CUST-9999", "get_customer")
    assert not r.ok and "does not exist" in r.error


def test_get_transactions_filters_and_limit(call, bank) -> None:
    cust = bank[1].demo_customers["no_planted_issue"]
    r = call(cust, "get_transactions", {"days": 90, "type": "card_payment", "limit": 5})
    assert r.ok and r.output["returned"] == 5 <= r.output["total_matched"]
    txs = r.output["transactions"]
    assert all(t["type"] == "card_payment" for t in txs)
    assert [t["created_at"] for t in txs] == sorted((t["created_at"] for t in txs), reverse=True)

    merchant = txs[0]["description"]
    r2 = call(cust, "get_transactions", {"days": 90, "merchant": merchant.upper()})
    assert r2.ok and all(merchant.lower() in t["description"].lower() for t in r2.output["transactions"])


def test_get_transactions_rejects_invalid_arguments(call) -> None:
    r = call("CUST-0001", "get_transactions", {"days": 365})
    assert not r.ok and r.error.startswith("Invalid arguments") and "days" in r.error


def test_find_duplicate_charges_finds_the_planted_ones(call, bank) -> None:
    _, summary = bank
    for dup in summary.planted.duplicate_charges:
        r = call(dup.customer_id, "find_duplicate_charges", {"days": 90})
        assert r.ok
        pairs = {(p["original"]["transaction_id"], p["duplicate"]["transaction_id"]): p for p in r.output["pairs"]}
        pair = pairs[(dup.original_tx_id, dup.duplicate_tx_id)]
        assert pair["likely_true_duplicate"] and pair["amount_eur"] == pytest.approx(dup.amount_eur)


def test_find_duplicate_charges_none_for_a_clean_customer(call, bank) -> None:
    r = call(bank[1].demo_customers["no_planted_issue"], "find_duplicate_charges", {"days": 90})
    assert r.ok and r.output["pairs"] == [] and r.output["card_payments_checked"] > 0


def test_get_card_status_blocked_and_expired(call, bank) -> None:
    _, summary = bank
    r = call(summary.demo_customers["blocked_card"], "get_card_status")
    blocked = [c for c in r.output["cards"] if c["status"] == "blocked"]
    assert blocked and all(not c["can_be_blocked"] and c["declined_attempts_since_block"] >= 1 for c in blocked)

    r = call(summary.demo_customers["expired_card"], "get_card_status")
    assert any(c["status"] == "expired" and c["expires_in_days"] < 0 for c in r.output["cards"])


def test_get_transfer_status_overdue_and_failed(call, bank) -> None:
    _, summary = bank
    r = call(summary.demo_customers["overdue_transfer"], "get_transfer_status",
             {"transfer_id": summary.planted.pending_transfers_overdue[0]})
    assert r.ok and r.output["transfers"][0]["is_overdue"]

    # Planted failed transfers carry a reason.
    for trf in summary.planted.failed_transfers:
        with session_scope(bank[0]) as s:
            owner = s.get(Transfer, trf).account.customer_id
        out = call(owner, "get_transfer_status", {"transfer_id": trf}).output["transfers"][0]
        assert out["status"] == "failed" and out["failure_reason"] and not out["is_overdue"]


def test_on_time_pending_transfer_is_not_overdue(call, bank) -> None:
    trf = bank[1].planted.pending_transfers_on_time[0]
    with session_scope(bank[0]) as s:
        owner = s.get(Transfer, trf).account.customer_id
    out = call(owner, "get_transfer_status", {"transfer_id": trf}).output["transfers"][0]
    assert out["status"] == "pending" and not out["is_overdue"]


# --------------------------------------------------------------------------- #
# Safety rules
# --------------------------------------------------------------------------- #
def test_llm_cannot_pass_customer_id(call) -> None:
    r = call("CUST-0003", "get_customer", {"customer_id": "CUST-0002"})
    assert not r.ok and "customer_id" in r.error


def test_other_customers_data_is_not_found(call, bank) -> None:
    dup = bank[1].planted.duplicate_charges[0]
    other = "CUST-0003" if dup.customer_id != "CUST-0003" else "CUST-0004"
    r = call(other, "request_refund", {"transaction_id": dup.duplicate_tx_id, "reason": "duplicate_charge"})
    assert not r.ok and "not found" in r.error
    r = call(other, "get_card_status", {"card_id": dup.card_id})
    assert not r.ok and "not found" in r.error


def test_tool_outside_the_flow_is_refused(call) -> None:
    allowed = get_intent_routing().flows["balance_account_info"].tools
    r = call("CUST-0003", "block_card", {"card_id": "CARD-00001", "reason": "lost"}, allowed=allowed)
    assert not r.ok and "not allowed" in r.error


def test_unknown_tool(call) -> None:
    r = call("CUST-0003", "transfer_money", {})
    assert not r.ok and "Unknown tool" in r.error


# --------------------------------------------------------------------------- #
# Sensitive tools: queue only, human decides
# --------------------------------------------------------------------------- #
def test_block_card_only_queues_until_approved(call, bank) -> None:
    factory, _ = bank
    cust, card_id = _active_card(factory)
    r = call(cust, "block_card", {"card_id": card_id, "reason": "stolen"})
    assert r.ok and r.sensitive and r.pending_action_id and r.output["status"] == "pending_approval"
    with session_scope(factory) as s:
        assert s.get(Card, card_id).status == "active"  # nothing executed yet
    status = call(cust, "get_card_status", {"card_id": card_id}).output["cards"][0]
    assert status["pending_block_request_id"] == r.pending_action_id and not status["can_be_blocked"]

    again = call(cust, "block_card", {"card_id": card_id, "reason": "lost"})
    assert not again.ok and "already waiting" in again.error

    rec = decide_pending_action(factory, r.pending_action_id, "approve", reviewer="agent-007")
    assert rec.status == "executed" and rec.result["card_status"] == "blocked"
    with session_scope(factory) as s:
        card = s.get(Card, card_id)
        assert card.status == "blocked" and card.blocked_reason == "stolen"


def test_block_card_refuses_blocked_card(call, bank) -> None:
    _, summary = bank
    cust = summary.demo_customers["blocked_card"]
    r = call(cust, "block_card", {"card_id": summary.planted.blocked_cards[0], "reason": "lost"})
    assert not r.ok and "cannot be blocked" in r.error


def test_rejected_block_changes_nothing(call, bank) -> None:
    factory, _ = bank
    cust, card_id = _active_card(factory)
    r = call(cust, "block_card", {"card_id": card_id, "reason": "lost"})
    rec = decide_pending_action(factory, r.pending_action_id, "reject", reviewer="agent-007", note="customer found it")
    assert rec.status == "rejected" and rec.result is None and rec.reviewer_note == "customer found it"
    with session_scope(factory) as s:
        assert s.get(Card, card_id).status == "active"
    with pytest.raises(ToolError, match="already rejected"):
        decide_pending_action(factory, r.pending_action_id, "approve", reviewer="agent-007")


def test_refund_of_duplicate_queue_then_approve(call, bank) -> None:
    factory, summary = bank
    dup = summary.planted.duplicate_charges[0]
    r = call(dup.customer_id, "request_refund", {"transaction_id": dup.duplicate_tx_id, "reason": "duplicate_charge"})
    assert r.ok and r.pending_action_id
    with session_scope(factory) as s:
        assert not s.scalars(select(Transaction).where(Transaction.type == "refund",
                                                       Transaction.description == f"Refund {dup.merchant}",
                                                       Transaction.created_at == get_settings().reference_now)).all()
    # The duplicate pair now shows the open request, and a second request is refused.
    pairs = call(dup.customer_id, "find_duplicate_charges", {"days": 90}).output["pairs"]
    assert any(p["refund_request_id"] == r.pending_action_id for p in pairs)
    again = call(dup.customer_id, "request_refund", {"transaction_id": dup.duplicate_tx_id, "reason": "other"})
    assert not again.ok and "already exists" in again.error

    rec = decide_pending_action(factory, r.pending_action_id, "approve", reviewer="agent-007")
    assert rec.status == "executed" and rec.result["amount_eur"] == pytest.approx(dup.amount_eur)
    with session_scope(factory) as s:
        refund = s.get(Transaction, rec.result["refund_transaction_id"])
        assert refund.type == "refund" and refund.status == "pending"
        assert refund.amount_cents == round(dup.amount_eur * 100)


def test_refund_edit_changes_the_amount(call, bank) -> None:
    factory, summary = bank
    dup = summary.planted.duplicate_charges[1]
    r = call(dup.customer_id, "request_refund", {"transaction_id": dup.duplicate_tx_id, "reason": "duplicate_charge"})
    rec = decide_pending_action(factory, r.pending_action_id, "edit", reviewer="agent-007",
                                edited_args={"amount_eur": 1.00})
    assert rec.status == "executed" and rec.edited and rec.result["amount_eur"] == 1.00

    # Editing to more than the charge is refused and leaves the action pending.
    dup2 = summary.planted.duplicate_charges[2]
    r2 = call(dup2.customer_id, "request_refund", {"transaction_id": dup2.duplicate_tx_id, "reason": "duplicate_charge"})
    with pytest.raises(ToolError, match="more than the charge"):
        decide_pending_action(factory, r2.pending_action_id, "edit", reviewer="agent-007",
                              edited_args={"amount_eur": dup2.amount_eur + 100})
    assert [a.id for a in list_pending_actions(factory)] == [r2.pending_action_id]


@pytest.mark.parametrize("status, message", [("declined", "no money was taken"), ("pending", "still pending")])
def test_refund_refuses_non_completed_charges(call, bank, status, message) -> None:
    factory, _ = bank
    with session_scope(factory) as s:
        tx = s.scalars(select(Transaction).where(Transaction.type == "card_payment", Transaction.status == status)
                       .order_by(Transaction.id)).first()
        cust = tx.account.customer_id
        tx_id = tx.id
    r = call(cust, "request_refund", {"transaction_id": tx_id, "reason": "other"})
    assert not r.ok and message in r.error


def test_refund_refuses_credits(call, bank) -> None:
    factory, _ = bank
    with session_scope(factory) as s:
        tx = s.scalars(select(Transaction).where(Transaction.type == "transfer_in").order_by(Transaction.id)).first()
        cust, tx_id = tx.account.customer_id, tx.id
    r = call(cust, "request_refund", {"transaction_id": tx_id, "reason": "other"})
    assert not r.ok and "not a charge" in r.error


def test_pending_actions_record_thread_and_list(bank) -> None:
    factory, _ = bank
    cust, card_id = _active_card(factory)
    ctx = ToolContext(customer_id=cust, session_factory=factory, thread_id="thread-123")
    r = execute_tool("block_card", {"card_id": card_id, "reason": "lost"}, ctx)
    [rec] = list_pending_actions(factory, customer_id=cust)
    assert rec.id == r.pending_action_id and rec.thread_id == "thread-123" and rec.status == "pending"
    with session_scope(factory) as s:
        assert s.get(PendingAction, rec.id).args == {"card_id": card_id, "reason": "lost"}


# --------------------------------------------------------------------------- #
# create_ticket
# --------------------------------------------------------------------------- #
def test_create_ticket(bank) -> None:
    factory, summary = bank
    cust = summary.demo_customers["overdue_transfer"]
    ctx = ToolContext(customer_id=cust, session_factory=factory, flow="transfer_issue", thread_id="t-1")
    args = {"subject": "Overdue SEPA transfer", "description": "Transfer still pending after expected date.",
            "priority": "high", "related_ids": [summary.planted.pending_transfers_overdue[0]]}
    first = execute_tool("create_ticket", args, ctx)
    second = execute_tool("create_ticket", args, ctx)
    assert first.ok and first.output["ticket_id"] == "TKT-00001" and second.output["ticket_id"] == "TKT-00002"
    assert not first.sensitive
    with session_scope(factory) as s:
        t = s.get(Ticket, "TKT-00001")
        assert (t.customer_id, t.flow, t.priority, t.thread_id) == (cust, "transfer_issue", "high", "t-1")


def test_create_ticket_validates_text(call) -> None:
    r = call("CUST-0003", "create_ticket", {"subject": "hi", "description": "short"})
    assert not r.ok and "subject" in r.error and "description" in r.error
