"""Decision logging: one trace per agent run, stored in SQLite and as a JSON file.

The agent appends one `TraceStep` per graph node (what the node decided, and how long it
took). When a run pauses for human review, and again when it finishes, the whole run is
saved as a `TraceRecord`:

- in the `agent_traces` table (queried by `GET /traces/{id}` and the evaluation), and
- as `data/traces/<trace_id>.json`, easy to read or attach to a ticket.

Timestamps here are real (UTC) times; tool results use the synthetic bank's clock.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from .db import AgentTrace, session_scope


class TraceStep(BaseModel):
    node: str  # graph node name
    started_at: datetime
    duration_ms: float
    data: dict[str, Any] = {}  # the node's decision (intent, docs, tool calls, issues...)


class LLMTotals(BaseModel):
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0


class TraceRecord(BaseModel):
    trace_id: str
    customer_id: str
    message: str
    status: str  # answered | awaiting_approval | approved | rejected | escalated | error
    intent: str | None = None
    confidence: float | None = None
    flow: str | None = None
    escalation_reason: str | None = None
    retrieved_docs: list[str] = []
    citations: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    pending_action_ids: list[str] = []
    guardrail: dict[str, Any] | None = None
    review: dict[str, Any] | None = None
    draft_answer: str | None = None
    final_answer: str | None = None
    llm: LLMTotals = LLMTotals()
    steps: list[TraceStep] = []
    created_at: datetime
    updated_at: datetime
    total_ms: float = 0.0  # sum of node durations (excludes time waiting for the reviewer)


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def save_trace(session_factory: sessionmaker[Session], record: TraceRecord, json_dir: Path | None) -> None:
    """Insert or update the trace row, and (re)write its JSON file."""
    payload = record.model_dump(mode="json")
    with session_scope(session_factory) as s:
        row = s.get(AgentTrace, record.trace_id)
        if row is None:
            s.add(AgentTrace(id=record.trace_id, customer_id=record.customer_id, status=record.status,
                             created_at=record.created_at, updated_at=record.updated_at, payload=payload))
        else:
            row.status, row.updated_at, row.payload = record.status, record.updated_at, payload
    if json_dir is not None:
        json_dir.mkdir(parents=True, exist_ok=True)
        (json_dir / f"{record.trace_id}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_trace(session_factory: sessionmaker[Session], trace_id: str) -> TraceRecord | None:
    with session_scope(session_factory) as s:
        row = s.get(AgentTrace, trace_id)
        return None if row is None else TraceRecord.model_validate(row.payload)


def list_traces(session_factory: sessionmaker[Session], customer_id: str | None = None,
                limit: int = 50) -> list[TraceRecord]:
    with session_scope(session_factory) as s:
        q = select(AgentTrace).order_by(AgentTrace.created_at.desc()).limit(limit)
        if customer_id:
            q = q.where(AgentTrace.customer_id == customer_id)
        return [TraceRecord.model_validate(r.payload) for r in s.scalars(q)]
