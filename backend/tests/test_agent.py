"""Offline tests for the LangGraph agent (app.agent).

The LLM, the classifier and the retriever are replaced by small fakes, so these tests run
without a GPU, without the exported models and without using any Gemini quota. They check
the graph's decisions: routing, tool restriction, guardrails and human-in-the-loop.
"""

from __future__ import annotations

import json
import sqlite3

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy import select

from app import llm
from app.agent import BankingAgent, ReviewDecision, guardrail_issues
from app.db import Card, PendingAction, Review, Ticket, Transaction, session_scope
from app.faq import load_faq_documents
from app.schemas import IntentPrediction, IntentScore, RetrievedDoc
from app.settings import get_settings
from app.tracing import load_trace


# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #
class FakeClassifier:
    threshold = 0.9

    def __init__(self, intent: str, confidence: float) -> None:
        self.intent, self.confidence = intent, confidence

    def predict(self, text: str) -> IntentPrediction:
        return IntentPrediction(intent=self.intent, confidence=self.confidence,
                                top3=[IntentScore(intent=self.intent, confidence=self.confidence)])


class FakeRetriever:
    def __init__(self, ids: list[str]) -> None:
        docs = {d.id: d for d in load_faq_documents(get_settings().faq_dir)}
        self.docs = [docs[i] for i in ids]

    def search(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]:
        return [RetrievedDoc(id=d.id, title=d.title, flow=d.flow, text=d.body, vector_score=0.8, rank=i + 1)
                for i, d in enumerate(self.docs)]


def _resp(text: str = "", calls: list[tuple[str, dict]] = ()) -> llm.LLMResponse:
    return llm.LLMResponse(
        text=text, model="fake", latency_s=0.01, usage=llm.LLMUsage(input_tokens=100, output_tokens=10),
        cost_usd=0.0001, tool_calls=[llm.ToolCallRequest(id=f"c{i}", name=n, args=a) for i, (n, a) in enumerate(calls)])


def _draft(answer: str, cited: list[str]) -> llm.LLMResponse:
    return _resp(json.dumps({"answer": answer, "cited_faq_ids": cited}))


class ScriptedLLM:
    """Returns the scripted responses in order; records what the agent sent."""

    def __init__(self, *responses) -> None:
        self.responses, self.calls = list(responses), []

    def __call__(self, prompt, **kwargs) -> llm.LLMResponse:
        self.calls.append({"prompt": prompt, **kwargs})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item(prompt) if callable(item) else item


@pytest.fixture
def make_agent(bank, monkeypatch, tmp_path):
    factory, summary = bank

    def make(intent: str, confidence: float, docs: list[str], *responses, checkpointer=None) -> tuple:
        fake = ScriptedLLM(*responses)
        monkeypatch.setattr(llm, "call_llm", fake)
        agent = BankingAgent(factory, FakeClassifier(intent, confidence), FakeRetriever(docs),
                             checkpointer=checkpointer, traces_dir=tmp_path / "traces")
        return agent, fake
    return make


def _active_card(factory, customer_id: str) -> Card:
    with session_scope(factory) as s:
        return s.scalars(select(Card).join(Card.account).where(
            Card.status == "active", Card.card_type == "physical",
            Card.account.has(customer_id=customer_id))).first()


# --------------------------------------------------------------------------- #
# Normal answer
# --------------------------------------------------------------------------- #
def test_normal_question_is_answered_with_citations_and_trace(make_agent, bank, tmp_path) -> None:
    agent, fake = make_agent(
        "cash_withdrawal_charge", 0.99, ["FAQ-018", "FAQ-017", "FAQ-019"],
        _resp(calls=[("get_customer", {})]),
        _resp("The customer is on the premium plan."),
        _draft("Hi! On the Premium plan, ATM withdrawals are free up to EUR 400 a month [FAQ-018].", ["FAQ-018"]),
    )
    turn = agent.chat("CUST-0003", "Why was I charged for a cash withdrawal?")

    assert turn.status == "answered" and turn.flow == "fees_and_charges"
    assert turn.citations == ["FAQ-018"] and turn.guardrail["passed"]
    assert [c["tool"] for c in turn.tool_calls] == ["get_customer"]
    assert [s.node for s in turn.steps] == ["classify", "route", "retrieve", "call_tools", "draft_answer",
                                            "guardrail_check", "answer", "finalize"]
    assert turn.llm.calls == 3
    # The LLM only saw the flow's tools.
    offered = {t["name"] for t in fake.calls[0]["tools"]}
    assert offered == {"get_customer", "get_transactions", "create_ticket"}

    trace = load_trace(bank[0], turn.thread_id)
    assert trace.status == "answered" and trace.final_answer == turn.answer
    assert json.loads((tmp_path / "traces" / f"{turn.thread_id}.json").read_text())["intent"] == "cash_withdrawal_charge"


# --------------------------------------------------------------------------- #
# Escalation without LLM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("intent, confidence, reason", [
    ("cash_withdrawal_charge", 0.50, "low_confidence"),
    ("terminate_account", 0.99, "out_of_scope"),
])
def test_escalation_opens_a_ticket_without_calling_the_llm(make_agent, bank, intent, confidence, reason) -> None:
    agent, fake = make_agent(intent, confidence, ["FAQ-025", "FAQ-017", "FAQ-015"])
    turn = agent.chat("CUST-0003", "something")
    assert turn.status == "escalated" and turn.escalation_reason == reason
    assert fake.calls == [] and turn.llm.calls == 0
    assert "FAQ-025" in turn.answer and turn.citations == ["FAQ-025"]
    with session_scope(bank[0]) as s:
        assert s.scalars(select(Ticket).where(Ticket.customer_id == "CUST-0003")).first() is not None


# --------------------------------------------------------------------------- #
# Human in the loop
# --------------------------------------------------------------------------- #
def _lost_card_agent(make_agent, card_id: str, **kw):
    return make_agent(
        "lost_or_stolen_card", 0.99, ["FAQ-006", "FAQ-007", "FAQ-008"],
        _resp(calls=[("get_card_status", {})]),
        _resp(calls=[("block_card", {"card_id": card_id, "reason": "lost"})]),
        _resp("Block requested."),
        _draft("Your request to block the card was sent to our team for review [FAQ-006].", ["FAQ-006"]), **kw)


def test_sensitive_action_waits_for_approval_then_executes(make_agent, bank) -> None:
    factory, _ = bank
    card = _active_card(factory, "CUST-0003")
    agent, _ = _lost_card_agent(make_agent, card.id)

    turn = agent.chat("CUST-0003", "I lost my card")
    assert turn.status == "awaiting_approval"
    assert [p.status for p in turn.pending_actions] == ["pending"]
    assert turn.review_request["pending_actions"][0]["args"]["card_id"] == card.id
    assert turn.answer.startswith("Your request to block")  # passed the guardrail, shown while waiting
    with session_scope(factory) as s:
        assert s.get(Card, card.id).status == "active"  # NOT blocked yet
    assert [r.review_id for r in agent.pending_reviews()] == [turn.thread_id]
    assert load_trace(factory, turn.thread_id).status == "awaiting_approval"

    done = agent.resume(turn.thread_id, ReviewDecision(decision="approve", reviewer="alice"))
    assert done.status == "approved" and "ending " + card.last4 in done.answer
    assert done.steps[-2].node == "human_review" and done.steps[-1].node == "finalize"
    with session_scope(factory) as s:
        assert s.get(Card, card.id).status == "blocked"
        assert s.get(Review, turn.thread_id).status == "decided"
    assert agent.pending_reviews() == []
    with pytest.raises(KeyError):  # cannot decide twice
        agent.resume(turn.thread_id, ReviewDecision(decision="approve"))


def test_rejected_action_changes_nothing_and_escalates(make_agent, bank) -> None:
    factory, _ = bank
    card = _active_card(factory, "CUST-0003")
    agent, _ = _lost_card_agent(make_agent, card.id)
    turn = agent.chat("CUST-0003", "I lost my card")
    done = agent.resume(turn.thread_id, ReviewDecision(decision="reject", reviewer="bob", note="card found"))
    assert done.status == "rejected" and "card found" in done.answer and "FAQ-025" in done.answer
    with session_scope(factory) as s:
        assert s.get(Card, card.id).status == "active"
        assert s.get(PendingAction, turn.pending_actions[0].id).status == "rejected"


def test_edit_changes_the_refund_amount(make_agent, bank) -> None:
    factory, summary = bank
    dup = summary.planted.duplicate_charges[0]
    agent, _ = make_agent(
        "transaction_charged_twice", 0.99, ["FAQ-001", "FAQ-022", "FAQ-003"],
        _resp(calls=[("find_duplicate_charges", {})]),
        _resp(calls=[("request_refund", {"transaction_id": dup.duplicate_tx_id, "reason": "duplicate_charge"})]),
        _resp("Refund requested."),
        _draft(f"I sent your refund request of EUR {dup.amount_eur:.2f} to our payments team for review [FAQ-022].",
               ["FAQ-022"]))
    turn = agent.chat(dup.customer_id, "I was charged twice, please refund it")
    assert turn.status == "awaiting_approval" and turn.guardrail["passed"]

    done = agent.resume(turn.thread_id, ReviewDecision(decision="edit", reviewer="carol",
                                                       edited_args={"amount_eur": 1.0}))
    assert done.status == "approved" and "EUR 1.00" in done.answer
    action = done.review["actions"][0]
    assert action["edited"] and action["result"]["amount_eur"] == 1.0
    with session_scope(factory) as s:
        assert s.get(Transaction, action["result"]["refund_transaction_id"]).amount_cents == 100


def test_paused_run_survives_a_restart(make_agent, bank, tmp_path) -> None:
    """The SQLite checkpointer stores the paused state: a new agent instance can resume it."""
    factory, _ = bank
    card = _active_card(factory, "CUST-0003")
    path = tmp_path / "checkpoints.db"
    agent1, _ = _lost_card_agent(make_agent, card.id,
                                 checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)))
    turn = agent1.chat("CUST-0003", "I lost my card")
    del agent1

    agent2, _ = make_agent("lost_or_stolen_card", 0.99, ["FAQ-006"],
                           checkpointer=SqliteSaver(sqlite3.connect(path, check_same_thread=False)))
    done = agent2.resume(turn.thread_id, ReviewDecision(decision="approve"))
    assert done.status == "approved"
    with session_scope(factory) as s:
        assert s.get(Card, card.id).status == "blocked"


# --------------------------------------------------------------------------- #
# Safety: tool restriction and guardrails
# --------------------------------------------------------------------------- #
def test_tool_outside_the_flow_is_refused(make_agent, bank) -> None:
    factory, _ = bank
    card = _active_card(factory, "CUST-0003")
    agent, _ = make_agent(
        "cash_withdrawal_charge", 0.99, ["FAQ-018"],
        _resp(calls=[("block_card", {"card_id": card.id, "reason": "lost"})]),  # not a fees tool
        _resp("Done."),
        _draft("ATM withdrawals are free up to your monthly allowance [FAQ-018].", ["FAQ-018"]))
    turn = agent.chat("CUST-0003", "cash withdrawal fee?")
    assert turn.tool_calls[0]["ok"] is False and "not allowed" in turn.tool_calls[0]["error"]
    assert turn.pending_actions == [] and turn.status == "answered"


def test_guardrail_sends_a_false_action_claim_to_review(make_agent) -> None:
    agent, _ = make_agent(
        "cash_withdrawal_charge", 0.99, ["FAQ-018"],
        _resp("Nothing to check."),
        _draft("I have refunded the fee of EUR 12.34 to your account [FAQ-018].", ["FAQ-018"]))
    turn = agent.chat("CUST-0003", "cash withdrawal fee?")
    assert turn.status == "awaiting_approval"
    issues = " ".join(turn.guardrail["issues"])
    assert "claims a sensitive action" in issues and "12.34" in issues
    assert "FAQ-025" in turn.answer and "12.34" not in turn.answer  # holding message, not the bad draft

    done = agent.resume(turn.thread_id, ReviewDecision(
        decision="edit", edited_answer="ATM withdrawals are free up to your monthly allowance [FAQ-018]."))
    assert done.status == "approved" and done.answer.startswith("ATM withdrawals are free")


def test_llm_failure_goes_to_human_review(make_agent) -> None:
    agent, _ = make_agent("cash_withdrawal_charge", 0.99, ["FAQ-018"],
                          llm.LLMError("quota exceeded"), llm.LLMError("quota exceeded"))
    turn = agent.chat("CUST-0003", "cash withdrawal fee?")
    assert turn.status == "awaiting_approval"
    assert any("LLM error" in i for i in turn.guardrail["issues"])


@pytest.mark.parametrize("answer, cited, expected", [
    ("Fees are listed in [FAQ-017].", ["FAQ-017"], None),
    ("Fees are listed in our help centre.", [], "no FAQ citation"),
    ("See [FAQ-099].", ["FAQ-099"], "not retrieved"),
    ("You paid EUR 8.98 [FAQ-017].", ["FAQ-017"], None),  # 8.98 is in the tool output
    ("You paid EUR 9.99 [FAQ-017].", ["FAQ-017"], "amounts not found"),
    ("Your card has been blocked [FAQ-017].", ["FAQ-017"], "claims a sensitive action"),
    ("Your IBAN is IE29 AIBK 9311 5212 3456 78 [FAQ-017].", ["FAQ-017"], "IBAN"),
])
def test_guardrail_rules(answer, cited, expected) -> None:
    tool_calls = [{"tool": "get_transactions", "ok": True, "output": {"transactions": [{"amount_eur": -8.98}]}}]
    issues = guardrail_issues(answer, cited, ["FAQ-017"], tool_calls, "Premium costs EUR 7.99 a month.",
                              pending_action_ids=["PA-00001"])
    if expected is None:
        assert issues == []
    else:
        assert any(expected in i for i in issues), issues
