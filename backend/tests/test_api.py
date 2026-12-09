"""API tests with FastAPI's TestClient. The agent uses the offline fakes from test_agent,
so no model files and no Gemini quota are needed."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app import llm
from app.agent import BankingAgent
from app.db import Card, session_scope
from app.main import create_app
from tests.test_agent import FakeClassifier, FakeRetriever, ScriptedLLM, _active_card, _draft, _resp


@pytest.fixture
def client_for(bank, monkeypatch, tmp_path):
    factory, _ = bank

    def make(intent: str, confidence: float, docs: list[str], *responses) -> TestClient:
        monkeypatch.setattr(llm, "call_llm", ScriptedLLM(*responses))
        agent = BankingAgent(factory, FakeClassifier(intent, confidence), FakeRetriever(docs),
                             traces_dir=tmp_path / "traces")
        return TestClient(create_app(agent))
    return make


def test_health_and_customers(client_for) -> None:
    with client_for("cash_withdrawal_charge", 0.99, ["FAQ-018"]) as client:
        health = client.get("/health").json()
        assert health["status"] == "ok" and health["customers"] == 100 and health["pending_reviews"] == 0
        customers = client.get("/customers").json()
        assert len(customers) == 100 and customers[0]["id"].startswith("CUST-")


def test_chat_answer_and_trace(client_for) -> None:
    with client_for("cash_withdrawal_charge", 0.99, ["FAQ-018"],
                    _resp("Nothing to check."),
                    _draft("ATM withdrawals are free up to your monthly allowance [FAQ-018].", ["FAQ-018"])) as client:
        r = client.post("/chat", json={"customer_id": "CUST-0003", "message": "ATM fee?"})
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "answered" and body["citations"] == ["FAQ-018"]
        assert [s["node"] for s in body["steps"]][0] == "classify"

        trace = client.get(f"/traces/{body['thread_id']}").json()
        assert trace["final_answer"] == body["answer"] and trace["intent"] == "cash_withdrawal_charge"
        assert client.get("/traces", params={"customer_id": "CUST-0003"}).json()[0]["trace_id"] == body["thread_id"]
        assert client.get("/traces/thr-unknown").status_code == 404


def test_chat_validation(client_for) -> None:
    with client_for("cash_withdrawal_charge", 0.99, ["FAQ-018"]) as client:
        assert client.post("/chat", json={"customer_id": "bob", "message": "hi"}).status_code == 422
        assert client.post("/chat", json={"customer_id": "CUST-0003", "message": ""}).status_code == 422
        assert client.post("/chat", json={"customer_id": "CUST-9999", "message": "hi"}).status_code == 404


def test_approval_flow(client_for, bank) -> None:
    factory, _ = bank
    card = _active_card(factory, "CUST-0003")
    with client_for("lost_or_stolen_card", 0.99, ["FAQ-006"],
                    _resp(calls=[("block_card", {"card_id": card.id, "reason": "stolen"})]),
                    _resp("Requested."),
                    _draft("Your block request was sent to our team for review [FAQ-006].", ["FAQ-006"])) as client:
        turn = client.post("/chat", json={"customer_id": "CUST-0003", "message": "my card was stolen"}).json()
        assert turn["status"] == "awaiting_approval"

        pending = client.get("/pending-approvals").json()
        assert [p["review_id"] for p in pending] == [turn["thread_id"]]
        assert pending[0]["request"]["pending_actions"][0]["tool"] == "block_card"

        # 'edit' without anything to edit is refused
        assert client.post(f"/approvals/{turn['thread_id']}", json={"decision": "edit"}).status_code == 422

        done = client.post(f"/approvals/{turn['thread_id']}", json={"decision": "approve", "reviewer": "alice"})
        assert done.status_code == 200 and done.json()["status"] == "approved"
        with session_scope(factory) as s:
            assert s.get(Card, card.id).status == "blocked"

        assert client.get("/pending-approvals").json() == []
        assert client.post(f"/approvals/{turn['thread_id']}", json={"decision": "approve"}).status_code == 404


def test_cors_allows_the_frontend(client_for) -> None:
    with client_for("cash_withdrawal_charge", 0.99, ["FAQ-018"]) as client:
        r = client.options("/health", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "GET"})
        assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
