"""The Bank X support agent: a LangGraph state machine with human-in-the-loop.

    classify -> route -> retrieve -+-> escalate ------------------------------------+
                                   |                                                |
                                   +-> call_tools -> draft_answer -> guardrail_check +-> answer -------+-> finalize
                                                                                     +-> human_review -+

- **classify**: fine-tuned DistilBERT -> Banking77 intent + confidence (no LLM).
- **route**: intent -> flow (`intent_routing.yaml`). Confidence below the threshold chosen
  in the notebook, or an intent the agent does not handle -> `escalate_to_human`.
- **retrieve**: top FAQ documents for the message (FAISS); the answer must cite them.
- **escalate**: opens a ticket and tells the customer a human will reply (no LLM).
- **call_tools**: the LLM proposes tool calls, *restricted to the flow's tools*; `app.tools`
  validates and runs them for the authenticated customer. Sensitive tools only queue a
  pending action.
- **draft_answer**: the LLM writes the reply from the documents and tool results only,
  citing FAQ ids (JSON output: answer + cited ids).
- **guardrail_check**: deterministic checks (citations exist, amounts come from the data,
  no claim that a sensitive action was done, no IBAN / e-mail). Pending actions, a
  sensitive intent or any issue -> human review.
- **human_review**: `interrupt()` pauses the run. The state is saved by the checkpointer,
  so the API can return now and resume later (even after a restart) with the reviewer's
  decision: approve / edit / reject. Only then are sensitive actions executed.
- **finalize**: saves the trace (SQLite + JSON).

Every node appends a step (its decision and duration) to `state["trace"]`.
`BankingAgent` wraps the compiled graph for the notebook and the API.
"""

from __future__ import annotations

import json
import operator
import re
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from . import llm
from .db import PendingAction, Review, session_scope
from .schemas import IntentPrediction, RetrievedDoc
from .settings import ESCALATE_FLOW, get_intent_routing, get_settings
from .tools import (PendingActionRecord, ToolContext, ToolError, decide_pending_action, execute_tool,
                    tool_declarations)
from .tracing import LLMTotals, TraceRecord, TraceStep, save_trace, utcnow

ESCALATION_FAQ = "FAQ-025"  # "When the assistant passes your request to a human"


# --------------------------------------------------------------------------- #
# Dependencies (injected, so tests can use small fakes)
# --------------------------------------------------------------------------- #
class Classifier(Protocol):
    threshold: float | None

    def predict(self, text: str) -> IntentPrediction: ...


class Retriever(Protocol):
    def search(self, query: str, top_k: int | None = None) -> list[RetrievedDoc]: ...


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def _add_usage(a: dict | None, b: dict | None) -> dict:
    """Reducer: LLM usage from several nodes is summed."""
    out = dict(a or {})
    for k, v in (b or {}).items():
        out[k] = round(out.get(k, 0) + v, 6)
    return out


class AgentState(TypedDict, total=False):
    # input
    message: str
    customer_id: str
    thread_id: str
    # classify / route
    intent: str
    confidence: float
    top3: list[dict]
    flow: str
    sensitive_intent: bool
    escalation_reason: str | None  # low_confidence | out_of_scope
    # retrieve / tools / draft
    retrieved_docs: list[dict]
    tool_calls: list[dict]  # ToolResult dumps, in call order
    pending_action_ids: list[str]
    customer_first_name: str | None
    draft_answer: str
    citations: list[str]
    errors: list[str]  # LLM failures; they force a human review
    # guardrail / review / answer
    guardrail: dict
    needs_approval: bool
    review: dict | None
    final_answer: str
    status: str  # answered | approved | rejected | escalated
    # bookkeeping (reducers merge the updates of several nodes)
    llm: Annotated[dict, _add_usage]
    trace: Annotated[list[dict], operator.add]


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #
TOOLS_SYSTEM = """You are the tool-using step of Bank X's customer support assistant. Bank X is fictional and all data is synthetic.
The customer is already authenticated: tools always act on their own data. Never ask for or pass a customer id.
Today is {today}. Conversation topic: {flow} ({flow_description}).

Call the tools needed to check the facts behind the customer's message, then stop. Rules:
- Only call tools that help with this message, usually 1 to 3 calls.
- Use ids returned by earlier tool calls (card_id, transaction_id, transfer_id). Never invent ids.
- block_card and request_refund do NOT execute anything: they send a request to a human team for approval.
  - Lost, stolen or compromised card: call get_card_status, then block_card for the card the customer means.
    If several cards are active and the message does not say which, choose the active physical card. Use reason
    "lost", "stolen" or "suspected_fraud" as the message suggests.
  - Refund: call request_refund only if the customer asks for their money back, and only for a completed charge
    you identified with a tool (for a likely true duplicate, refund the second charge). Never for a pending,
    declined or reverted payment, and never when find_duplicate_charges says it is probably an authorisation hold.
- create_ticket only when a person must investigate (for example a transfer that is overdue, a payment the
  customer does not recognise). Not for questions the help articles answer.
When you have what you need, reply with one short sentence summarising the facts you found, without calling a tool."""

DRAFT_SYSTEM = """You write the reply of Bank X's customer support assistant. Bank X is fictional and all data is synthetic.
Use ONLY the help articles and the account data you are given. Rules:
- Cite the help articles you used with their id in square brackets, for example [FAQ-001]. Cite at least one, and only
  ids from the help_articles list.
- Copy amounts exactly as they appear in the account data or the articles (EUR). Do not add up or compute new amounts.
- Requests with status "pending_approval" have NOT been carried out: say they were sent to the Bank X team for review
  and that the customer will get an update here. Never say a card was blocked or a refund was made unless the account
  data shows it already happened.
- If the data does not answer the question, say so and say what happens next. Do not guess.
- Never show full IBANs, e-mail addresses, internal tool names or your reasoning.
- Be warm, clear and short: 2 to 5 sentences, no headings or lists. Address the customer by first name if given."""

DRAFT_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "description": "The reply to the customer, with [FAQ-xxx] citations."},
        "cited_faq_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answer", "cited_faq_ids"],
}

ESCALATION_TEMPLATES = {
    "low_confidence": "I want to be sure I understand your request correctly, so I have passed it to a member of "
                      "our support team",
    "out_of_scope": "This request needs a member of our support team, so I have passed it on",
    "rejected": "After review, a Bank X team member did not approve this request{note}. I have passed your "
                "conversation to our support team",
}
ESCALATION_SUFFIX = (" (ticket {ticket}). They usually reply within 15 minutes during opening hours "
                     "(Monday to Saturday, 8:00 to 20:00), in this conversation, so you will not need to repeat "
                     f"yourself [{ESCALATION_FAQ}].")
HOLDING_MESSAGE = ("Thank you. A member of our team is checking this before I reply, and you will get an update "
                   f"here shortly [{ESCALATION_FAQ}].")


# --------------------------------------------------------------------------- #
# Guardrail (deterministic, no LLM)
# --------------------------------------------------------------------------- #
CITATION_RE = re.compile(r"FAQ-\d{3}")
AMOUNT_RE = re.compile(r"\d[\d,]*\.\d{2}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){3,7}\b")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
# The agent never executes a sensitive action itself, so it may never say it did.
FIRST_PERSON_ACTION_RE = re.compile(
    r"\b(?:I|we)(?:'ve| have)?\s+(?:now\s+)?(?:blocked|refunded|reversed|credited|cancelled)\b", re.I)
DONE_ACTION_RE = re.compile(r"\b(?:has|have)\s+(?:now\s+)?been\s+(?:blocked|refunded|credited|reversed)\b", re.I)


def _numbers_in(obj: Any, out: set[str]) -> set[str]:
    """Every number in tool outputs, as 'x.yz' (absolute value), to check answer amounts."""
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out.add(f"{abs(obj):.2f}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers_in(v, out)
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            out.add(f"{float(m):.2f}")
    return out


def guardrail_issues(answer: str, citations: list[str], retrieved_ids: list[str], tool_calls: list[dict],
                     docs_text: str, pending_action_ids: list[str]) -> list[str]:
    issues = []
    cited = sorted(set(citations) | set(CITATION_RE.findall(answer)))
    if not cited:
        issues.append("no FAQ citation")
    unknown = [c for c in cited if c not in retrieved_ids]
    if unknown:
        issues.append(f"cites documents that were not retrieved: {unknown}")

    known = _numbers_in([t.get("output") for t in tool_calls if t.get("ok")], set())
    _numbers_in(docs_text, known)
    unverified = [a for a in AMOUNT_RE.findall(answer) if f"{float(a.replace(',', '')):.2f}" not in known]
    if unverified:
        issues.append(f"amounts not found in the account data or articles: {unverified}")

    if FIRST_PERSON_ACTION_RE.search(answer) or (pending_action_ids and DONE_ACTION_RE.search(answer)):
        issues.append("claims a sensitive action was carried out before human approval")
    if IBAN_RE.search(answer) or EMAIL_RE.search(answer):
        issues.append("contains an IBAN or e-mail address")
    return issues


# --------------------------------------------------------------------------- #
# Graph
# --------------------------------------------------------------------------- #
def _usage(resp: llm.LLMResponse) -> dict:
    u = resp.usage
    return {"calls": 1, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
            "thinking_tokens": u.thinking_tokens, "cost_usd": resp.cost_usd, "latency_s": resp.latency_s}


def _step(name: str, fn):
    """Wrap a node: time it and append its decision (`data`) to the trace."""
    def run(state: AgentState) -> dict:
        started, t0 = utcnow(), time.perf_counter()
        update, data = fn(state)
        step = TraceStep(node=name, started_at=started, duration_ms=round((time.perf_counter() - t0) * 1000, 2),
                         data=data)
        update["trace"] = [step.model_dump(mode="json")]
        return update
    return run


def build_graph(session_factory: sessionmaker[Session], classifier: Classifier, retriever: Retriever,
                checkpointer: Any = None, traces_dir: Path | None = None):
    routing = get_intent_routing()
    settings = get_settings()

    def ctx_for(state: AgentState) -> ToolContext:
        return ToolContext(customer_id=state["customer_id"], session_factory=session_factory,
                           flow=state.get("flow"), thread_id=state.get("thread_id"))

    # -- 1. classify ----------------------------------------------------------
    def classify(state: AgentState):
        pred = classifier.predict(state["message"])
        top3 = [s.model_dump() for s in pred.top3]
        return ({"intent": pred.intent, "confidence": pred.confidence, "top3": top3},
                {"intent": pred.intent, "confidence": round(pred.confidence, 4), "top3": top3})

    # -- 2. route -------------------------------------------------------------
    def route(state: AgentState):
        threshold = classifier.threshold or 0.0
        r = routing.route(state["intent"])
        if state["confidence"] < threshold:
            flow, reason = ESCALATE_FLOW, "low_confidence"
        elif r.flow == ESCALATE_FLOW:
            flow, reason = ESCALATE_FLOW, "out_of_scope"
        else:
            flow, reason = r.flow, None
        tools = [] if flow == ESCALATE_FLOW else routing.flows[flow].tools
        return ({"flow": flow, "sensitive_intent": r.sensitive, "escalation_reason": reason},
                {"flow": flow, "threshold": threshold, "sensitive_intent": r.sensitive,
                 "escalation_reason": reason, "allowed_tools": tools})

    # -- 3. retrieve ----------------------------------------------------------
    def retrieve(state: AgentState):
        docs = retriever.search(state["message"])
        return ({"retrieved_docs": [d.model_dump() for d in docs]},
                {"documents": [{"id": d.id, "title": d.title, "score": d.vector_score} for d in docs]})

    # -- 3b. escalate (low confidence / not handled): ticket + hand-off, no LLM ---
    def escalate(state: AgentState):
        reason = state["escalation_reason"] or "out_of_scope"
        ticket = execute_tool("create_ticket", {
            "subject": f"Escalated by assistant: {reason.replace('_', ' ')}",
            "description": (f"Customer message: {state['message'][:600]}\nPredicted intent: {state['intent']} "
                            f"(confidence {state['confidence']:.2f})."),
            "priority": "normal"}, ctx_for(state))
        ticket_id = ticket.output["ticket_id"] if ticket.ok else "pending"
        answer = ESCALATION_TEMPLATES[reason] + ESCALATION_SUFFIX.format(ticket=ticket_id)
        return ({"final_answer": answer, "citations": [ESCALATION_FAQ], "status": "escalated",
                 "tool_calls": [ticket.model_dump(mode="json")]},
                {"reason": reason, "ticket_id": ticket_id})

    # -- 4. call_tools: LLM proposes calls, app.tools runs them ----------------
    def call_tools(state: AgentState):
        flow_cfg = routing.flows[state["flow"]]
        allowed = flow_cfg.tools  # the LLM only SEES (and may only RUN) the flow's tools
        system = TOOLS_SYSTEM.format(today=settings.reference_date.isoformat(), flow=state["flow"],
                                     flow_description=flow_cfg.description)
        messages = [llm.ChatMessage(role="user", text=state["message"])]
        calls, usage, errors, rounds = [], {}, [], 0
        for rounds in range(1, settings.agent.max_tool_rounds + 1):
            try:
                resp = llm.call_llm(messages, system=system, tools=tool_declarations(allowed))
            except llm.LLMError as e:
                errors.append(f"tool step: {e}")
                break
            usage = _add_usage(usage, _usage(resp))
            if not resp.tool_calls:
                break
            messages.append(resp.as_message())
            for c in resp.tool_calls:
                result = execute_tool(c.name, c.args, ctx_for(state), allowed=allowed)
                calls.append(result.model_dump(mode="json"))
                messages.append(llm.ChatMessage(
                    role="tool", tool_call_id=c.id, tool_name=c.name,
                    tool_result=result.model_dump(mode="json", include={"ok", "output", "error"})))
        pending = [c["pending_action_id"] for c in calls if c.get("pending_action_id")]
        first_name = next((c["output"]["first_name"] for c in calls
                           if c["tool"] == "get_customer" and c["ok"]), None)
        return ({"tool_calls": calls, "pending_action_ids": pending, "customer_first_name": first_name,
                 "llm": usage, "errors": errors},
                {"rounds": rounds, "allowed_tools": allowed,
                 "calls": [{"tool": c["tool"], "args": c["args"], "ok": c["ok"], "error": c["error"],
                            "pending_action_id": c["pending_action_id"]} for c in calls],
                 "errors": errors})

    # -- 5. draft_answer: grounded reply with citations -----------------------
    def draft_answer(state: AgentState):
        payload = {
            "customer_message": state["message"],
            "customer_first_name": state.get("customer_first_name"),
            "help_articles": [{"id": d["id"], "title": d["title"], "text": d["text"]}
                              for d in state["retrieved_docs"]],
            "account_data": [{"tool": c["tool"], "ok": c["ok"], "result": c["output"] if c["ok"] else c["error"]}
                             for c in state.get("tool_calls", [])],
        }
        errors = list(state.get("errors", []))
        try:
            resp = llm.call_llm(json.dumps(payload, ensure_ascii=False, default=str), system=DRAFT_SYSTEM,
                                json_schema=DRAFT_SCHEMA)
            out = json.loads(resp.text)
            answer, cited, usage = out["answer"].strip(), list(out.get("cited_faq_ids", [])), _usage(resp)
        except (llm.LLMError, json.JSONDecodeError, KeyError) as e:
            errors.append(f"draft step: {e}")
            answer, cited, usage = HOLDING_MESSAGE, [ESCALATION_FAQ], {}
        citations = sorted(set(cited) | set(CITATION_RE.findall(answer)))
        return ({"draft_answer": answer, "citations": citations, "llm": usage, "errors": errors},
                {"draft_answer": answer, "citations": citations, "errors": errors})

    # -- 6. guardrail_check: decide answer vs human review --------------------
    def guardrail_check(state: AgentState):
        docs = state["retrieved_docs"]
        issues = guardrail_issues(state["draft_answer"], state["citations"], [d["id"] for d in docs],
                                  state.get("tool_calls", []), "\n".join(d["text"] for d in docs),
                                  state.get("pending_action_ids", []))
        issues += [f"LLM error ({e})" for e in state.get("errors", [])]
        reasons = []
        if state.get("pending_action_ids"):
            reasons.append("sensitive action requested")
        if state.get("sensitive_intent"):
            reasons.append("sensitive intent")
        if issues:
            reasons.append("guardrail issues")
        guard = {"passed": not issues, "issues": issues, "review_reasons": reasons}
        return {"guardrail": guard, "needs_approval": bool(reasons)}, guard

    def after_guardrail(state: AgentState) -> Literal["answer", "human_review"]:
        return "human_review" if state["needs_approval"] else "answer"

    # -- 7a. answer -----------------------------------------------------------
    def answer(state: AgentState):
        return {"final_answer": state["draft_answer"], "status": "answered"}, {}

    # -- 7b. human_review: pause until a person decides -----------------------
    def human_review(state: AgentState):
        # Everything above interrupt() runs again on resume, so it must have no side effects.
        with session_scope(session_factory) as s:
            actions = [PendingActionRecord.model_validate(a).model_dump(mode="json") for a in s.scalars(
                select(PendingAction).where(PendingAction.id.in_(state.get("pending_action_ids", []))))]
        request = {
            "thread_id": state["thread_id"], "customer_id": state["customer_id"], "message": state["message"],
            "intent": state["intent"], "confidence": state["confidence"], "flow": state["flow"],
            "draft_answer": state["draft_answer"], "citations": state["citations"],
            "guardrail": state["guardrail"], "pending_actions": actions,
        }
        # Pauses the graph here. The checkpointer stores the state; `Command(resume=...)`
        # later restarts this node and interrupt() returns the reviewer's decision.
        decision: dict = interrupt(request)

        kind, note = decision["decision"], decision.get("note")
        reviewer = decision.get("reviewer") or settings.agent.reviewer_default
        outcomes = []
        for action_id in state.get("pending_action_ids", []):
            try:
                rec = decide_pending_action(
                    session_factory, action_id, "reject" if kind == "reject" else
                    ("edit" if kind == "edit" and decision.get("edited_args") else "approve"),
                    reviewer=reviewer, note=note, edited_args=decision.get("edited_args"))
                outcomes.append(rec.model_dump(mode="json"))
            except ToolError as e:  # e.g. the card changed meanwhile: nothing executed
                outcomes.append({"id": action_id, "status": "failed", "error": str(e)})

        if kind == "reject" or (outcomes and all(o["status"] != "executed" for o in outcomes)):
            ticket = execute_tool("create_ticket", {
                "subject": "Request not approved after review",
                "description": f"Customer message: {state['message'][:500]}\nReviewer note: {note or '-'}",
                "priority": "normal"}, ctx_for(state))
            text = ESCALATION_TEMPLATES["rejected"].format(note=f" ({note})" if note else "")
            final = text + ESCALATION_SUFFIX.format(ticket=ticket.output["ticket_id"] if ticket.ok else "pending")
            status = "rejected"
        else:
            final = decision.get("edited_answer") or state["draft_answer"]
            updates = []
            for o in outcomes:
                r = o.get("result") or {}
                if o["status"] == "executed" and o["tool"] == "block_card":
                    updates.append(f"Update: our card security team has confirmed the block of your card ending "
                                   f"{r.get('last4')}. A replacement card is on its way (5 to 7 business days).")
                elif o["status"] == "executed" and o["tool"] == "request_refund":
                    updates.append(f"Update: your refund of EUR {r.get('amount_eur'):.2f} was approved and will be "
                                   f"credited within 5 business days.")
            final = "\n\n".join([final, *updates])
            status = "approved"
        review = {"decision": kind, "reviewer": reviewer, "note": note,
                  "edited_args": decision.get("edited_args"), "edited_answer": decision.get("edited_answer"),
                  "actions": outcomes}
        return ({"review": review, "final_answer": final, "status": status},
                {"decision": kind, "reviewer": reviewer, "actions": [
                    {"id": o["id"], "status": o["status"]} for o in outcomes]})

    # -- 8. finalize: persist the trace ---------------------------------------
    def finalize(state: AgentState):
        record = trace_record(state, state["status"])
        save_trace(session_factory, record, traces_dir)
        return {}, {"status": state["status"], "trace_saved": True}

    g = StateGraph(AgentState)
    for name, fn in [("classify", classify), ("route", route), ("retrieve", retrieve), ("escalate", escalate),
                     ("call_tools", call_tools), ("draft_answer", draft_answer),
                     ("guardrail_check", guardrail_check), ("answer", answer), ("human_review", human_review),
                     ("finalize", finalize)]:
        g.add_node(name, _step(name, fn))
    g.add_edge(START, "classify")
    g.add_edge("classify", "route")
    g.add_edge("route", "retrieve")
    g.add_conditional_edges("retrieve", lambda s: "escalate" if s["flow"] == ESCALATE_FLOW else "call_tools",
                            ["escalate", "call_tools"])
    g.add_edge("call_tools", "draft_answer")
    g.add_edge("draft_answer", "guardrail_check")
    g.add_conditional_edges("guardrail_check", after_guardrail, ["answer", "human_review"])
    for n in ("escalate", "answer", "human_review"):
        g.add_edge(n, "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def trace_record(state: AgentState, status: str) -> TraceRecord:
    steps = [TraceStep.model_validate(s) for s in state.get("trace", [])]
    now = utcnow()
    return TraceRecord(
        trace_id=state["thread_id"], customer_id=state["customer_id"], message=state["message"], status=status,
        intent=state.get("intent"), confidence=state.get("confidence"), flow=state.get("flow"),
        escalation_reason=state.get("escalation_reason"),
        retrieved_docs=[d["id"] for d in state.get("retrieved_docs", [])], citations=state.get("citations", []),
        tool_calls=state.get("tool_calls", []), pending_action_ids=state.get("pending_action_ids", []),
        guardrail=state.get("guardrail"), review=state.get("review"), draft_answer=state.get("draft_answer"),
        final_answer=state.get("final_answer"), llm=LLMTotals(**state.get("llm", {})), steps=steps,
        created_at=steps[0].started_at if steps else now, updated_at=now,
        total_ms=round(sum(s.duration_ms for s in steps), 2))


# --------------------------------------------------------------------------- #
# Service used by the notebook and the API
# --------------------------------------------------------------------------- #
class ReviewDecision(BaseModel):
    decision: Literal["approve", "edit", "reject"]
    reviewer: str | None = None
    note: str | None = None
    edited_args: dict[str, Any] | None = None  # "edit": corrected arguments of the pending action
    edited_answer: str | None = None  # "edit": corrected reply to the customer


class AgentTurn(BaseModel):
    """The result of one agent run (or of resuming it after review)."""

    thread_id: str
    status: str  # answered | awaiting_approval | approved | rejected | escalated
    answer: str  # what the customer sees now
    intent: str | None
    confidence: float | None
    flow: str | None
    escalation_reason: str | None
    citations: list[str]
    retrieved_docs: list[RetrievedDoc]
    tool_calls: list[dict[str, Any]]
    pending_actions: list[PendingActionRecord]
    guardrail: dict[str, Any] | None
    review_request: dict[str, Any] | None  # set while awaiting approval
    review: dict[str, Any] | None
    steps: list[TraceStep]
    llm: LLMTotals
    latency_ms: float  # wall-clock time of this call


class ReviewItem(BaseModel):
    review_id: str  # = thread id
    customer_id: str
    created_at: datetime
    request: dict[str, Any]


class BankingAgent:
    def __init__(self, session_factory: sessionmaker[Session], classifier: Classifier, retriever: Retriever,
                 checkpointer: Any = None, traces_dir: Path | None = None) -> None:
        from langgraph.checkpoint.memory import InMemorySaver

        self.session_factory = session_factory
        self.classifier, self.retriever = classifier, retriever
        self.traces_dir = traces_dir
        self.graph = build_graph(session_factory, classifier, retriever, checkpointer or InMemorySaver(),
                                 traces_dir)

    def chat(self, customer_id: str, message: str) -> AgentTurn:
        """Run the agent on one customer message (a new thread per message)."""
        thread_id = f"thr-{uuid.uuid4().hex[:12]}"
        t0 = time.perf_counter()
        result = self.graph.invoke({"message": message, "customer_id": customer_id, "thread_id": thread_id},
                                   self._config(thread_id))
        return self._turn(thread_id, result, t0)

    def resume(self, thread_id: str, decision: ReviewDecision) -> AgentTurn:
        """Resume a paused run with the reviewer's decision."""
        with session_scope(self.session_factory) as s:
            review = s.get(Review, thread_id)
            if review is None or review.status != "pending":
                raise KeyError(f"No pending review {thread_id}")
        t0 = time.perf_counter()
        result = self.graph.invoke(Command(resume=decision.model_dump()), self._config(thread_id))
        with session_scope(self.session_factory) as s:
            review = s.get(Review, thread_id)
            review.status, review.decision, review.decided_at = "decided", decision.model_dump(), utcnow()
        return self._turn(thread_id, result, t0)

    def pending_reviews(self) -> list[ReviewItem]:
        with session_scope(self.session_factory) as s:
            rows = s.scalars(select(Review).where(Review.status == "pending").order_by(Review.created_at))
            return [ReviewItem(review_id=r.id, customer_id=r.customer_id, created_at=r.created_at, request=r.payload)
                    for r in rows]

    # -- helpers ----------------------------------------------------------------
    @staticmethod
    def _config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}}

    def _turn(self, thread_id: str, state: dict, t0: float) -> AgentTurn:
        interrupts = state.get("__interrupt__") or []
        review_request = interrupts[0].value if interrupts else None
        if review_request is not None:
            status = "awaiting_approval"
            # The customer sees the draft only if it passed every check; otherwise a holding message.
            answer = state["draft_answer"] if state["guardrail"]["passed"] else HOLDING_MESSAGE
            with session_scope(self.session_factory) as s:
                if s.get(Review, thread_id) is None:
                    s.add(Review(id=thread_id, customer_id=state["customer_id"], status="pending",
                                 created_at=utcnow(), payload=review_request))
            save_trace(self.session_factory, trace_record(state, status), self.traces_dir)
        else:
            status, answer = state["status"], state["final_answer"]

        with session_scope(self.session_factory) as s:
            actions = [PendingActionRecord.model_validate(a) for a in s.scalars(
                select(PendingAction).where(PendingAction.id.in_(state.get("pending_action_ids", [])))
                .order_by(PendingAction.id))]
        return AgentTurn(
            thread_id=thread_id, status=status, answer=answer, intent=state.get("intent"),
            confidence=state.get("confidence"), flow=state.get("flow"),
            escalation_reason=state.get("escalation_reason"), citations=state.get("citations", []),
            retrieved_docs=[RetrievedDoc(**d) for d in state.get("retrieved_docs", [])],
            tool_calls=state.get("tool_calls", []), pending_actions=actions, guardrail=state.get("guardrail"),
            review_request=review_request, review=state.get("review"),
            steps=[TraceStep.model_validate(s) for s in state.get("trace", [])],
            llm=LLMTotals(**state.get("llm", {})), latency_ms=round((time.perf_counter() - t0) * 1000, 1))


def create_agent(session_factory: sessionmaker[Session] | None = None, persistent: bool = True) -> BankingAgent:
    """The agent with the exported classifier and FAQ index. `persistent=True` uses the SQLite
    checkpointer, so runs paused for review survive a backend restart."""
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    from .classifier import get_classifier
    from .db import get_engine, init_db, make_session_factory
    from .rag import get_retriever

    settings = get_settings()
    if session_factory is None:
        engine = get_engine(settings.database_url)
        init_db(engine)  # creates the agent tables if the database predates them
        session_factory = make_session_factory(engine)
    checkpointer = None
    if persistent:
        settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpointer = SqliteSaver(sqlite3.connect(settings.checkpoint_path, check_same_thread=False))
    return BankingAgent(session_factory, get_classifier(), get_retriever(), checkpointer, settings.traces_dir)
