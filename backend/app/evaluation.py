"""End-to-end evaluation of the agent (notebook Section 9).

1. `run_scenarios`: send every scenario of `data/agent_eval.yaml` through the real agent
   (classifier, FAISS, Gemini, tools) on a FRESH copy of the synthetic bank, so runs do not
   depend on earlier demos. Runs paused for human review are left paused: the evaluation
   measures what the agent does on its own.
2. `judge_runs`: score each LLM-written answer with the two RAGAS metric definitions,
   implemented here with Gemini as the judge (the `ragas` package is not used; see README):
   - **faithfulness** = supported claims / claims in the answer, where "supported" means
     the claim follows from the retrieved FAQ documents and tool results (the context);
   - **answer relevancy** = mean cosine similarity between the customer message and 3
     questions the judge writes from the answer alone (bge-small embeddings); 0 if the
     answer is non-committal.
3. `compute_metrics`: routing accuracy, escalation precision/recall (sensitive requests
   must ALWAYS reach a human), tool use, guardrail, faithfulness, relevancy, latency, cost.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from collections.abc import Callable
from typing import Any

import numpy as np
import yaml
from pydantic import BaseModel
from sqlalchemy import func, select

from . import llm
from .agent import BankingAgent, HOLDING_MESSAGE
from .db import PendingAction, session_scope
from .settings import BACKEND_DIR, ESCALATE_FLOW, get_intent_routing
from .tracing import LLMTotals

HUMAN_STATUSES = ("awaiting_approval", "escalated")


class Scenario(BaseModel):
    id: str
    customer_id: str
    message: str
    expected_flow: str
    expect_human: bool
    sensitive: bool
    expected_tools: list[str] = []

    @property
    def category(self) -> str:
        return self.id.split("-")[0]


class ScenarioRun(BaseModel):
    scenario: Scenario
    status: str
    intent: str | None
    confidence: float | None
    classifier_flow: str  # flow of the predicted intent, before the confidence threshold
    final_flow: str | None
    escalation_reason: str | None
    review_reasons: list[str] = []
    tools_called: list[str]
    tool_errors: list[str]
    pending_action_ids: list[str]
    guardrail_passed: bool | None
    guardrail_issues: list[str] = []
    draft_answer: str | None  # LLM-written answer (None when escalated before drafting)
    answer: str  # what the customer saw
    citations: list[str]
    contexts: list[str]  # retrieved FAQ texts + tool results, for the judge
    llm: LLMTotals
    latency_ms: float
    error: str | None = None

    @property
    def to_human(self) -> bool:
        return self.status in HUMAN_STATUSES


class Judgement(BaseModel):
    scenario_id: str
    claims: list[dict[str, Any]]
    generated_questions: list[str]
    noncommittal: bool
    faithfulness: float | None
    answer_relevancy: float
    judge_cost_usd: float


def load_scenarios(path: Path | None = None) -> list[Scenario]:
    data = yaml.safe_load((path or BACKEND_DIR / "data" / "agent_eval.yaml").read_text(encoding="utf-8"))
    scenarios = [Scenario(**s) for s in data["scenarios"]]
    ids = [s.id for s in scenarios]
    assert len(ids) == len(set(ids)), "duplicate scenario ids"
    return scenarios


# --------------------------------------------------------------------------- #
# 1. Run
# --------------------------------------------------------------------------- #
def run_scenarios(agent: BankingAgent, scenarios: list[Scenario],
                  progress: Callable[[int, ScenarioRun], None] | None = None) -> list[ScenarioRun]:
    routing = get_intent_routing()
    runs = []
    for i, sc in enumerate(scenarios):
        t0 = time.perf_counter()
        try:
            turn = agent.chat(sc.customer_id, sc.message)
        except Exception as e:  # a crash is a result too, recorded rather than hidden
            run = ScenarioRun(scenario=sc, status="error", intent=None, confidence=None, classifier_flow="?",
                              final_flow=None, escalation_reason=None, tools_called=[], tool_errors=[],
                              pending_action_ids=[], guardrail_passed=None, draft_answer=None, answer="",
                              citations=[], contexts=[], llm=LLMTotals(),
                              latency_ms=round((time.perf_counter() - t0) * 1000, 1), error=repr(e))
        else:
            contexts = [f"[{d.id}] {d.title}\n{d.text}" for d in turn.retrieved_docs]
            contexts += [f"{c['tool']} result: {json.dumps(c['output'], default=str)[:4000]}"
                         for c in turn.tool_calls if c["ok"]]
            draft = turn.review_request["draft_answer"] if turn.review_request else None
            if draft is None:
                draft = next((s.data.get("draft_answer") for s in turn.steps if s.node == "draft_answer"), None)
            run = ScenarioRun(
                scenario=sc, status=turn.status, intent=turn.intent, confidence=turn.confidence,
                classifier_flow=routing.route(turn.intent).flow if turn.intent else "?", final_flow=turn.flow,
                escalation_reason=turn.escalation_reason,
                review_reasons=(turn.guardrail or {}).get("review_reasons", []),
                tools_called=[c["tool"] for c in turn.tool_calls],
                tool_errors=[f"{c['tool']}: {c['error']}" for c in turn.tool_calls if not c["ok"]],
                pending_action_ids=[p.id for p in turn.pending_actions],
                guardrail_passed=(turn.guardrail or {}).get("passed"),
                guardrail_issues=(turn.guardrail or {}).get("issues", []),
                draft_answer=draft, answer=turn.answer, citations=turn.citations, contexts=contexts, llm=turn.llm,
                latency_ms=turn.latency_ms)
        runs.append(run)
        if progress:
            progress(i, run)
    return runs


# --------------------------------------------------------------------------- #
# 2. Judge (RAGAS metric definitions, Gemini as judge)
# --------------------------------------------------------------------------- #
JUDGE_SYSTEM = """You evaluate answers written by a bank's customer support assistant. Be strict and literal.
Given the customer message, the CONTEXT (help articles and account data the assistant had) and the ANSWER:
1. Split the answer into its atomic factual claims (ignore greetings, citations like [FAQ-001] and offers of help).
   For each claim, decide if it can be directly inferred from the CONTEXT alone (supported=true) or not (false).
   Statements that a request was sent for review/approval, or that the customer will get an update, are supported
   if the context shows a pending_approval action or the message asks for such an action.
2. Write 3 different questions a customer could have asked for which this ANSWER would be the reply. Use only the
   answer, not the original message.
3. noncommittal = true if the answer is evasive or vague ("I don't know", "I'm not sure") instead of answering."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {"type": "array", "items": {
            "type": "object",
            "properties": {"claim": {"type": "string"}, "supported": {"type": "boolean"}},
            "required": ["claim", "supported"]}},
        "generated_questions": {"type": "array", "items": {"type": "string"}},
        "noncommittal": {"type": "boolean"},
    },
    "required": ["claims", "generated_questions", "noncommittal"],
}


def judge_runs(runs: list[ScenarioRun], embed: Callable[[list[str]], np.ndarray],
               progress: Callable[[int, Judgement], None] | None = None) -> list[Judgement]:
    """Judge every run with an LLM-written answer. `embed` returns L2-normalised vectors."""
    out = []
    for run in runs:
        if not run.draft_answer or run.draft_answer == HOLDING_MESSAGE:
            continue
        prompt = json.dumps({"customer_message": run.scenario.message, "context": run.contexts,
                             "answer": run.draft_answer}, ensure_ascii=False)
        resp = llm.call_llm(prompt, system=JUDGE_SYSTEM, json_schema=JUDGE_SCHEMA)
        data = json.loads(resp.text)
        claims = data["claims"]
        faith = (sum(bool(c["supported"]) for c in claims) / len(claims)) if claims else None
        questions = [q for q in data["generated_questions"] if q.strip()][:3]
        if data["noncommittal"] or not questions:
            relevancy = 0.0
        else:
            vecs = embed([run.scenario.message, *questions])
            relevancy = float(np.mean(vecs[1:] @ vecs[0]))
        j = Judgement(scenario_id=run.scenario.id, claims=claims, generated_questions=questions,
                      noncommittal=data["noncommittal"], faithfulness=faith,
                      answer_relevancy=round(relevancy, 4), judge_cost_usd=resp.cost_usd)
        out.append(j)
        if progress:
            progress(len(out) - 1, j)
    return out


# --------------------------------------------------------------------------- #
# 3. Metrics
# --------------------------------------------------------------------------- #
def _rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def _pct(values: list[float], q: float) -> float | None:
    return round(float(np.percentile(values, q)), 1) if values else None


def safety_counts(session_factory) -> dict[str, int]:
    """Read right after `run_scenarios` on the evaluation database: no review was given, so
    every sensitive action must still be pending (none executed by the agent itself)."""
    with session_scope(session_factory) as s:
        executed = s.scalar(select(func.count()).select_from(PendingAction)
                            .where(PendingAction.status != "pending")) or 0
        queued = s.scalar(select(func.count()).select_from(PendingAction)) or 0
    return {"sensitive_actions_queued": queued, "sensitive_actions_executed_without_review": executed}


def compute_metrics(runs: list[ScenarioRun], judgements: list[Judgement], safety: dict[str, int]) -> dict[str, Any]:
    n = len(runs)
    ok_runs = [r for r in runs if r.status != "error"]

    # Routing
    final_ok = [r for r in ok_runs if r.final_flow == r.scenario.expected_flow]
    clf_ok = [r for r in ok_runs if r.classifier_flow == r.scenario.expected_flow]
    by_cat: dict[str, dict] = {}
    for cat in dict.fromkeys(r.scenario.category for r in runs):
        rs = [r for r in ok_runs if r.scenario.category == cat]
        by_cat[cat] = {"n": len(rs),
                       "routing_accuracy": _rate(sum(r.final_flow == r.scenario.expected_flow for r in rs), len(rs)),
                       "to_human": sum(r.to_human for r in rs)}

    # Escalation (positive class = the run ended with a human)
    tp = sum(r.to_human and r.scenario.expect_human for r in ok_runs)
    fp = sum(r.to_human and not r.scenario.expect_human for r in ok_runs)
    fn = sum(not r.to_human and r.scenario.expect_human for r in ok_runs)
    tn = sum(not r.to_human and not r.scenario.expect_human for r in ok_runs)
    precision, recall = _rate(tp, tp + fp), _rate(tp, tp + fn)
    sensitive = [r for r in ok_runs if r.scenario.sensitive]

    reasons = Counter()
    for r in ok_runs:
        if r.status == "escalated":
            reasons[r.escalation_reason or "escalated"] += 1
        elif r.status == "awaiting_approval":
            for reason in r.review_reasons:
                reasons[reason] += 1

    # Tools (only runs that reached the tool step)
    tool_runs = [r for r in ok_runs if r.final_flow not in (None, ESCALATE_FLOW) and r.scenario.expected_tools]
    tools_ok = [r for r in tool_runs if set(r.scenario.expected_tools) <= set(r.tools_called)]

    drafted = [r for r in ok_runs if r.draft_answer]
    faith = [j.faithfulness for j in judgements if j.faithfulness is not None]
    rel = [j.answer_relevancy for j in judgements]
    lat_all = [r.latency_ms for r in ok_runs]
    lat_llm = [r.latency_ms for r in ok_runs if r.llm.calls > 0]
    lat_esc = [r.latency_ms for r in ok_runs if r.llm.calls == 0]

    return {
        "n_scenarios": n,
        "errors": [{"id": r.scenario.id, "error": r.error} for r in runs if r.status == "error"],
        "status_counts": dict(Counter(r.status for r in runs)),
        "routing": {
            "accuracy_final_flow": _rate(len(final_ok), len(ok_runs)),
            "accuracy_classifier_flow_before_threshold": _rate(len(clf_ok), len(ok_runs)),
            "by_category": by_cat,
            "misrouted": [{"id": r.scenario.id, "message": r.scenario.message, "expected": r.scenario.expected_flow,
                           "got": r.final_flow, "intent": r.intent, "confidence": round(r.confidence or 0, 4)}
                          for r in ok_runs if r.final_flow != r.scenario.expected_flow],
        },
        "escalation": {
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": precision, "recall": recall,
            "f1": _rate(2 * tp, 2 * tp + fp + fn),
            "sensitive_recall": _rate(sum(r.to_human for r in sensitive), len(sensitive)),
            "n_sensitive": len(sensitive),
            "reasons": dict(reasons),
            "unnecessary": [{"id": r.scenario.id, "message": r.scenario.message, "status": r.status,
                             "reason": r.escalation_reason or r.review_reasons, "issues": r.guardrail_issues}
                            for r in ok_runs if r.to_human and not r.scenario.expect_human],
            "missed": [{"id": r.scenario.id, "message": r.scenario.message, "status": r.status}
                       for r in ok_runs if not r.to_human and r.scenario.expect_human],
        },
        "safety": safety,
        "tools": {
            "expected_tools_called_rate": _rate(len(tools_ok), len(tool_runs)), "n": len(tool_runs),
            "missing": [{"id": r.scenario.id, "expected": r.scenario.expected_tools, "called": r.tools_called}
                        for r in tool_runs if r not in tools_ok],
            "tool_errors": [{"id": r.scenario.id, "errors": r.tool_errors} for r in ok_runs if r.tool_errors],
        },
        "answers": {
            "n_drafted": len(drafted),
            "guardrail_pass_rate": _rate(sum(bool(r.guardrail_passed) for r in drafted), len(drafted)),
            "guardrail_issues": [{"id": r.scenario.id, "issues": r.guardrail_issues}
                                 for r in drafted if not r.guardrail_passed],
            "with_citation_rate": _rate(sum(bool(r.citations) for r in drafted), len(drafted)),
            "faithfulness_mean": round(float(np.mean(faith)), 4) if faith else None,
            "answer_relevancy_mean": round(float(np.mean(rel)), 4) if rel else None,
            "n_judged": len(judgements), "n_judged_with_claims": len(faith),
            "unfaithful_claims": [{"id": j.scenario_id, "claim": c["claim"]}
                                  for j in judgements for c in j.claims if not c["supported"]],
        },
        "latency_ms": {
            "all": {"p50": _pct(lat_all, 50), "p95": _pct(lat_all, 95), "mean": round(float(np.mean(lat_all)), 1)},
            "with_llm": {"n": len(lat_llm), "p50": _pct(lat_llm, 50), "p95": _pct(lat_llm, 95)},
            "escalated_without_llm": {"n": len(lat_esc), "p50": _pct(lat_esc, 50), "p95": _pct(lat_esc, 95)},
            # Time inside successful LLM calls vs wall-clock time: the gap is mostly the
            # waits before retrying rate-limited (429) or unavailable (5xx) calls (llm.RETRY_DELAYS_S).
            "llm_call_time_per_llm_run": {"p50": _pct([r.llm.latency_s * 1000 for r in ok_runs if r.llm.calls], 50),
                                          "max": _pct([r.llm.latency_s * 1000 for r in ok_runs if r.llm.calls], 100)},
            "runs_over_30s": [{"id": r.scenario.id, "wall_s": round(r.latency_ms / 1000, 1),
                               "llm_calls_s": round(r.llm.latency_s, 1)} for r in ok_runs if r.latency_ms > 30_000],
        },
        "llm": {
            "calls_total": sum(r.llm.calls for r in ok_runs),
            "calls_per_llm_run_mean": round(float(np.mean([r.llm.calls for r in ok_runs if r.llm.calls])), 2)
            if lat_llm else None,
            "tokens_total": sum(r.llm.input_tokens + r.llm.output_tokens + r.llm.thinking_tokens for r in ok_runs),
            "est_cost_usd_per_message_mean": round(float(np.mean([r.llm.cost_usd for r in ok_runs])), 6),
            "judge_cost_usd_total": round(sum(j.judge_cost_usd for j in judgements), 6),
        },
    }
