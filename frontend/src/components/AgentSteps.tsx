// "Why did the agent answer this?" Shows the decision of every graph node for one turn.
import type { AgentTurn, ToolCall } from "../types";
import { StatusBadge } from "./StatusBadge";

const NODE_LABELS: Record<string, string> = {
  classify: "Classify intent",
  route: "Route to flow",
  retrieve: "Retrieve FAQ",
  escalate: "Escalate to human",
  call_tools: "Call tools",
  draft_answer: "Draft answer",
  guardrail_check: "Guardrail check",
  answer: "Answer",
  human_review: "Human review",
  finalize: "Save trace",
};

function ToolCallRow({ call }: { call: ToolCall }) {
  return (
    <li className={`tool ${call.ok ? "" : "tool-error"}`}>
      <div className="tool-head">
        <code>{call.tool}</code>
        {call.sensitive && <span className="pill pill-warn">sensitive</span>}
        {call.pending_action_id && <span className="pill pill-warn">{call.pending_action_id} · pending</span>}
        {!call.ok && <span className="pill pill-bad">refused</span>}
        <span className="muted small">{call.latency_ms.toFixed(0)} ms</span>
      </div>
      {Object.keys(call.args).length > 0 && (
        <div className="small mono muted">
          {Object.entries(call.args)
            .filter(([, v]) => v !== null && v !== "")
            .map(([k, v]) => `${k}=${JSON.stringify(v)}`)
            .join("  ")}
        </div>
      )}
      {call.error && <div className="small bad">{call.error}</div>}
    </li>
  );
}

export function AgentSteps({ turn }: { turn: AgentTurn | null }) {
  if (!turn) {
    return (
      <aside className="steps panel">
        <h2>Agent steps</h2>
        <p className="muted">Send a message, then click an answer to see how the agent decided.</p>
      </aside>
    );
  }
  const conf = turn.confidence ?? 0;
  const threshold = (turn.steps.find((s) => s.node === "route")?.data.threshold as number | undefined) ?? null;

  return (
    <aside className="steps panel">
      <div className="steps-title">
        <h2>Agent steps</h2>
        <StatusBadge status={turn.status} />
      </div>

      <section>
        <h3>Intent</h3>
        <div className="kv">
          <code>{turn.intent}</code>
          <span className={conf >= (threshold ?? 0) ? "good" : "bad"}>{(conf * 100).toFixed(1)}%</span>
        </div>
        <div className="bar">
          <div className="bar-fill" style={{ width: `${conf * 100}%` }} />
          {threshold !== null && <div className="bar-mark" style={{ left: `${threshold * 100}%` }} title="threshold" />}
        </div>
        <div className="small muted">
          Flow <b>{turn.flow}</b>
          {turn.escalation_reason && <> · escalated: {turn.escalation_reason.replace("_", " ")}</>}
        </div>
      </section>

      <section>
        <h3>Retrieved FAQ</h3>
        <ul className="docs">
          {turn.retrieved_docs.map((d) => (
            <li key={d.id} className={turn.citations.includes(d.id) ? "cited" : ""}>
              <code>{d.id}</code> {d.title}
              <span className="muted small"> {d.vector_score.toFixed(2)}</span>
              {turn.citations.includes(d.id) && <span className="pill pill-good">cited</span>}
            </li>
          ))}
        </ul>
      </section>

      <section>
        <h3>Tool calls ({turn.tool_calls.length})</h3>
        {turn.tool_calls.length === 0 ? (
          <p className="muted small">None.</p>
        ) : (
          <ul className="tools">{turn.tool_calls.map((c, i) => <ToolCallRow key={i} call={c} />)}</ul>
        )}
      </section>

      {turn.guardrail && (
        <section>
          <h3>Guardrail</h3>
          {turn.guardrail.passed ? (
            <p className="good small">All checks passed.</p>
          ) : (
            <ul className="small bad">{turn.guardrail.issues.map((i) => <li key={i}>{i}</li>)}</ul>
          )}
          {turn.guardrail.review_reasons.length > 0 && (
            <p className="small">Human review: {turn.guardrail.review_reasons.join(", ")}</p>
          )}
        </section>
      )}

      <section>
        <h3>Timeline</h3>
        <ol className="timeline">
          {turn.steps.map((s, i) => (
            <li key={i}>
              <span>{NODE_LABELS[s.node] ?? s.node}</span>
              <span className="muted small">{s.duration_ms.toFixed(0)} ms</span>
            </li>
          ))}
        </ol>
        <p className="small muted">
          {turn.llm.calls} LLM calls · {turn.llm.input_tokens + turn.llm.output_tokens + turn.llm.thinking_tokens} tokens ·
          est. ${turn.llm.cost_usd.toFixed(4)} · {(turn.latency_ms / 1000).toFixed(1)} s total
        </p>
        <p className="small muted mono">trace {turn.thread_id}</p>
      </section>
    </aside>
  );
}
