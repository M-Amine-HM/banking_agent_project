"""FastAPI backend for the Bank X support agent.

Run (from `backend/`):   uvicorn app.main:app --reload --port 8000

The classifier, the FAQ index and the compiled LangGraph agent are loaded ONCE at startup
(lifespan) and shared by all requests. Endpoints are plain `def` functions: FastAPI runs
them in a thread pool, which suits the synchronous agent and SQLAlchemy code.

Authentication is out of scope for this demo: the caller passes `customer_id` (the chat
UI lets you pick a synthetic customer). In production it would come from the session.
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from .agent import AgentTurn, BankingAgent, ReviewDecision, ReviewItem, create_agent
from .db import Account, Card, Customer, session_scope
from .settings import get_settings
from .tracing import TraceRecord, list_traces, load_trace


class ChatRequest(BaseModel):
    customer_id: str = Field(pattern=r"^CUST-\d{4}$")
    message: str = Field(min_length=1, max_length=1000)


class CustomerSummary(BaseModel):
    id: str
    full_name: str
    plan: str
    n_accounts: int
    n_cards: int
    demo_scenario: str | None = None  # planted case for the demo (from reports/seed_summary.json)


class Health(BaseModel):
    status: str
    llm_model: str
    classifier_threshold: float | None
    faq_documents: int
    customers: int
    pending_reviews: int


def _demo_scenarios() -> dict[str, str]:
    path = get_settings().reports_dir / "seed_summary.json"
    if not path.exists():
        return {}
    demo = json.loads(path.read_text(encoding="utf-8")).get("demo_customers", {})
    return {cust: scenario for scenario, cust in demo.items()}


def create_app(agent: BankingAgent | None = None) -> FastAPI:
    """App factory. Tests pass a ready agent (with fakes); otherwise it is built at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.agent = agent or create_agent()
        yield

    app = FastAPI(title="Bank X Support Agent API", version="1.0.0", lifespan=lifespan,
                  description="Intent classification + RAG + tools + human-in-the-loop (synthetic data only).")
    origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])

    def get_agent() -> BankingAgent:
        return app.state.agent

    @app.get("/health", response_model=Health)
    def health() -> Health:
        a = get_agent()
        with session_scope(a.session_factory) as s:
            n_customers = s.scalar(select(func.count()).select_from(Customer)) or 0
        return Health(status="ok", llm_model=get_settings().llm.model,
                      classifier_threshold=a.classifier.threshold,
                      faq_documents=len(getattr(a.retriever, "docs", [])), customers=n_customers,
                      pending_reviews=len(a.pending_reviews()))

    @app.get("/customers", response_model=list[CustomerSummary])
    def customers(limit: int = Query(100, ge=1, le=500)) -> list[CustomerSummary]:
        scenarios = _demo_scenarios()
        with session_scope(get_agent().session_factory) as s:
            n_cards = dict(s.execute(select(Account.customer_id, func.count(Card.id))
                                     .join(Card, Card.account_id == Account.id).group_by(Account.customer_id)).all())
            rows = s.scalars(select(Customer).order_by(Customer.id).limit(limit)).all()
            out = [CustomerSummary(id=c.id, full_name=c.full_name, plan=c.plan, n_accounts=len(c.accounts),
                                   n_cards=n_cards.get(c.id, 0), demo_scenario=scenarios.get(c.id)) for c in rows]
        # Demo customers first, so the UI can offer them at the top.
        return sorted(out, key=lambda c: (c.demo_scenario is None, c.id))

    @app.post("/chat", response_model=AgentTurn)
    def chat(req: ChatRequest) -> AgentTurn:
        a = get_agent()
        with session_scope(a.session_factory) as s:
            if s.get(Customer, req.customer_id) is None:
                raise HTTPException(404, f"Unknown customer {req.customer_id}")
        return a.chat(req.customer_id, req.message)

    @app.get("/pending-approvals", response_model=list[ReviewItem])
    def pending_approvals() -> list[ReviewItem]:
        return get_agent().pending_reviews()

    @app.post("/approvals/{review_id}", response_model=AgentTurn)
    def decide(review_id: str, decision: ReviewDecision) -> AgentTurn:
        if decision.decision == "edit" and not (decision.edited_args or decision.edited_answer):
            raise HTTPException(422, "An 'edit' decision needs edited_args or edited_answer.")
        try:
            return get_agent().resume(review_id, decision)
        except KeyError as e:
            raise HTTPException(404, f"No pending review {review_id}") from e

    @app.get("/traces/{trace_id}", response_model=TraceRecord)
    def trace(trace_id: str) -> TraceRecord:
        record = load_trace(get_agent().session_factory, trace_id)
        if record is None:
            raise HTTPException(404, f"Unknown trace {trace_id}")
        return record

    @app.get("/traces", response_model=list[TraceRecord])
    def traces(customer_id: str | None = None, limit: int = Query(20, ge=1, le=200)) -> list[TraceRecord]:
        return list_traces(get_agent().session_factory, customer_id, limit)

    return app


app = create_app()

