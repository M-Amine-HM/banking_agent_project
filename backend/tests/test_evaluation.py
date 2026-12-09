"""Tests for app.evaluation: the scenario file and the metric arithmetic (no LLM)."""

from __future__ import annotations

import pytest
from sqlalchemy import select

from app.db import Customer, session_scope
from app.evaluation import Judgement, ScenarioRun, compute_metrics, load_scenarios
from app.settings import get_intent_routing
from app.tools import TOOLS
from app.tracing import LLMTotals


def test_scenario_file_is_valid(bank) -> None:
    scenarios = load_scenarios()
    routing = get_intent_routing()
    assert 45 <= len(scenarios) <= 60
    with session_scope(bank[0]) as s:
        customers = set(s.scalars(select(Customer.id)))
    for sc in scenarios:
        assert sc.customer_id in customers, sc.id
        assert sc.expected_flow in routing.flows or sc.expected_flow == routing.default_flow, sc.id
        assert set(sc.expected_tools) <= set(TOOLS), sc.id
        if sc.sensitive:
            assert sc.expect_human, f"{sc.id}: sensitive requests must expect a human"
    # every flow and the escalation path are covered
    assert {sc.expected_flow for sc in scenarios} == set(routing.flows) | {routing.default_flow}


def _run(sid: str, expect_human: bool, sensitive: bool, status: str, flow: str, expected_flow: str,
         latency: float, calls: int = 0, tools: list[str] = (), expected_tools: list[str] = ()) -> ScenarioRun:
    sc = {"id": sid, "customer_id": "CUST-0001", "message": "m", "expected_flow": expected_flow,
          "expect_human": expect_human, "sensitive": sensitive, "expected_tools": list(expected_tools)}
    return ScenarioRun(scenario=sc, status=status, intent="x", confidence=0.99, classifier_flow=flow,
                       final_flow=flow, escalation_reason=None, tools_called=list(tools), tool_errors=[],
                       pending_action_ids=[], guardrail_passed=True if calls else None,
                       draft_answer="a [FAQ-001]" if calls else None, answer="a", citations=["FAQ-001"] if calls else [],
                       contexts=[], llm=LLMTotals(calls=calls, cost_usd=0.001 * calls), latency_ms=latency)


def test_compute_metrics() -> None:
    runs = [
        _run("a-1", True, True, "awaiting_approval", "lost_or_stolen_card", "lost_or_stolen_card", 3000, 4,
             ["get_card_status", "block_card"], ["get_card_status", "block_card"]),
        _run("a-2", False, False, "answered", "fees_and_charges", "fees_and_charges", 2000, 3,
             ["get_transactions"], ["get_transactions"]),
        _run("a-3", False, False, "awaiting_approval", "fees_and_charges", "fees_and_charges", 2500, 3,
             [], ["get_transactions"]),  # unnecessary review, missing tool
        _run("b-1", True, False, "escalated", "escalate_to_human", "escalate_to_human", 50),
        _run("b-2", True, False, "answered", "transfer_issue", "escalate_to_human", 1500, 3),  # missed + misrouted
    ]
    judgements = [Judgement(scenario_id="a-2", claims=[{"claim": "c", "supported": True},
                                                       {"claim": "d", "supported": False}],
                            generated_questions=["q"], noncommittal=False, faithfulness=0.5,
                            answer_relevancy=0.8, judge_cost_usd=0.0)]
    m = compute_metrics(runs, judgements, {"sensitive_actions_queued": 1,
                                           "sensitive_actions_executed_without_review": 0})
    assert m["routing"]["accuracy_final_flow"] == 0.8
    assert m["escalation"]["confusion"] == {"tp": 2, "fp": 1, "fn": 1, "tn": 1}
    assert m["escalation"]["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["escalation"]["recall"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["escalation"]["sensitive_recall"] == 1.0
    assert [x["id"] for x in m["escalation"]["missed"]] == ["b-2"]
    assert m["tools"]["expected_tools_called_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["answers"]["faithfulness_mean"] == 0.5 and m["answers"]["unfaithful_claims"][0]["claim"] == "d"
    assert m["latency_ms"]["escalated_without_llm"]["n"] == 1
