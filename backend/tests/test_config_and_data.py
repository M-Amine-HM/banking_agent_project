"""Tests for the routing config, the synthetic bank generator and the FAQ loader."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app.db import Card, Transaction, get_engine, make_session_factory, session_scope
from app.faq import load_faq_documents
from app.seed import seed_database
from app.settings import ESCALATE_FLOW, get_intent_routing, get_settings


# --------------------------------------------------------------------------- #
# Routing
# --------------------------------------------------------------------------- #
def test_unknown_intent_escalates() -> None:
    route = get_intent_routing().route("terminate_account")
    assert route.flow == ESCALATE_FLOW
    assert route.sensitive is False


@pytest.mark.parametrize("intent", ["lost_or_stolen_card", "compromised_card", "request_refund"])
def test_sensitive_intents(intent: str) -> None:
    routing = get_intent_routing()
    route = routing.route(intent)
    assert route.sensitive
    # a sensitive intent must belong to a flow that has a sensitive tool
    assert routing.flows[route.flow].sensitive_tools


def test_sensitive_tools_are_block_and_refund_only() -> None:
    sensitive = {t for f in get_intent_routing().flows.values() for t in f.sensitive_tools}
    assert sensitive == {"block_card", "request_refund"}


# --------------------------------------------------------------------------- #
# Synthetic bank
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def seeded():
    engine = get_engine("sqlite://")  # in-memory, never touches data/bank.db
    return engine, seed_database(engine)


def test_seed_is_deterministic(seeded) -> None:
    _, summary = seeded
    again = seed_database(get_engine("sqlite://"))
    assert again.model_dump() == summary.model_dump()


def test_seed_sizes_and_planted_cases(seeded) -> None:
    _, summary = seeded
    cfg = get_settings().synthetic_bank
    assert summary.counts["customers"] == cfg.n_customers
    assert abs(summary.counts["transactions"] - cfg.n_transactions_target) <= 0.1 * cfg.n_transactions_target
    planted = summary.planted
    assert len(planted.duplicate_charges) == 15
    assert len(planted.blocked_cards) == 6 and len(planted.expired_cards) == 6
    assert planted.pending_transfers_overdue and planted.failed_transfers


def test_planted_duplicates_are_real_duplicates(seeded) -> None:
    engine, summary = seeded
    with session_scope(make_session_factory(engine)) as s:
        for dup in summary.planted.duplicate_charges:
            a = s.get(Transaction, dup.original_tx_id)
            b = s.get(Transaction, dup.duplicate_tx_id)
            assert (a.card_id, a.description, a.amount_cents) == (b.card_id, b.description, b.amount_cents)
            assert abs((b.created_at - a.created_at).total_seconds()) <= 120


def test_blocked_cards_only_have_declined_payments_after_block(seeded) -> None:
    engine, summary = seeded
    with session_scope(make_session_factory(engine)) as s:
        for card_id in summary.planted.blocked_cards:
            card = s.get(Card, card_id)
            after = s.scalars(select(Transaction).where(
                Transaction.card_id == card_id, Transaction.type == "card_payment",
                Transaction.created_at > card.blocked_at)).all()
            assert after and all(t.status == "declined" for t in after)


# --------------------------------------------------------------------------- #
# FAQ documents
# --------------------------------------------------------------------------- #
def test_faq_documents_cover_every_flow() -> None:
    docs = load_faq_documents(get_settings().faq_dir)
    assert 20 <= len(docs) <= 30
    assert set(get_intent_routing().flows) <= {d.flow for d in docs}
