// Human review queue: every agent run paused by the human_review node (sensitive action,
// sensitive intent or guardrail issue). The reviewer approves, edits or rejects; only then
// does the backend execute the pending action and resume the LangGraph run.
import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import { StatusBadge } from "../components/StatusBadge";
import type { AgentTurn, ReviewDecision, ReviewItem } from "../types";

function ReviewCard({ item, onDone }: { item: ReviewItem; onDone: (turn: AgentTurn) => void }) {
  const req = item.request;
  const action = req.pending_actions[0];
  const [reviewer, setReviewer] = useState(() => localStorage.getItem("reviewer") ?? "support-agent");
  const [note, setNote] = useState("");
  const [answer, setAnswer] = useState(req.draft_answer);
  const [args, setArgs] = useState(action ? JSON.stringify(action.args, null, 2) : "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function decide(kind: ReviewDecision["decision"]) {
    setError(null);
    const decision: ReviewDecision = { decision: kind, reviewer, note: note || undefined };
    if (kind === "edit") {
      if (action) {
        try {
          const parsed = JSON.parse(args);
          if (JSON.stringify(parsed) !== JSON.stringify(action.args)) decision.edited_args = parsed;
        } catch {
          setError("The action arguments are not valid JSON.");
          return;
        }
      }
      if (answer !== req.draft_answer) decision.edited_answer = answer;
      if (!decision.edited_args && !decision.edited_answer) {
        setError("Nothing was edited. Use Approve instead.");
        return;
      }
    }
    localStorage.setItem("reviewer", reviewer);
    setBusy(true);
    try {
      onDone(await api.decide(item.review_id, decision));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <article className="panel review">
      <header className="review-head">
        <div>
          <b>{req.customer_id}</b> <span className="muted small">· {new Date(item.created_at + "Z").toLocaleString()}</span>
        </div>
        <span className="muted small mono">{item.review_id}</span>
      </header>

      <blockquote>“{req.message}”</blockquote>
      <p className="small">
        Intent <code>{req.intent}</code> ({(req.confidence * 100).toFixed(1)}%) · flow <b>{req.flow}</b> ·
        why review: {req.guardrail.review_reasons.join(", ")}
      </p>

      {!req.guardrail.passed && (
        <div className="issues">
          <b>Guardrail issues</b>
          <ul>{req.guardrail.issues.map((i) => <li key={i}>{i}</li>)}</ul>
        </div>
      )}

      {req.pending_actions.map((a) => (
        <div key={a.id} className="action">
          <div>
            <span className="pill pill-warn">{a.tool}</span> <b>{a.summary}</b>
          </div>
          <label className="small muted">Arguments (edit, then “Edit &amp; approve”)</label>
          <textarea className="mono" rows={5} value={args} onChange={(e) => setArgs(e.target.value)} />
        </div>
      ))}

      <label className="small muted">Draft reply to the customer</label>
      <textarea rows={4} value={answer} onChange={(e) => setAnswer(e.target.value)} />

      <div className="review-form">
        <input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Reviewer" />
        <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Note (shown to the customer if rejected)" />
      </div>
      {error && <div className="error">{error}</div>}
      <div className="buttons">
        <button className="btn-good" disabled={busy} onClick={() => decide("approve")}>Approve</button>
        <button disabled={busy} onClick={() => decide("edit")}>Edit &amp; approve</button>
        <button className="btn-bad" disabled={busy} onClick={() => decide("reject")}>Reject</button>
      </div>
    </article>
  );
}

export function ReviewPage({ onCountChange }: { onCountChange: (n: number) => void }) {
  const [items, setItems] = useState<ReviewItem[]>([]);
  const [done, setDone] = useState<AgentTurn[]>([]);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(() => {
    api
      .pendingApprovals()
      .then((xs) => {
        setItems(xs);
        onCountChange(xs.length);
        setError(null);
      })
      .catch((e: Error) => setError(`Cannot reach the API: ${e.message}`));
  }, [onCountChange]);

  useEffect(() => {
    load();
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [load]);

  return (
    <div className="review-layout">
      <div>
        <h2>Pending approvals ({items.length})</h2>
        {error && <div className="error">{error}</div>}
        {items.length === 0 && !error && <p className="muted">Nothing to review. Sensitive requests from the chat appear here.</p>}
        {items.map((item) => (
          <ReviewCard
            key={item.review_id}
            item={item}
            onDone={(turn) => {
              setDone((prev) => [turn, ...prev]);
              load();
            }}
          />
        ))}
      </div>
      <aside>
        <h2>Decided in this session</h2>
        {done.length === 0 && <p className="muted small">None yet.</p>}
        {done.map((t) => (
          <div key={t.thread_id} className="panel decided">
            <StatusBadge status={t.status} />
            <p className="small">{t.answer}</p>
            <p className="small muted mono">{t.thread_id}</p>
          </div>
        ))}
      </aside>
    </div>
  );
}
