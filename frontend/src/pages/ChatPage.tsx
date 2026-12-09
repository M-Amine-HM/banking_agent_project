// Customer chat. Pick a synthetic customer, send messages, inspect each answer in the
// Agent steps panel. While a sensitive request awaits approval, the page polls its trace
// and appends the reviewer's outcome when it arrives.
import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import { AgentSteps } from "../components/AgentSteps";
import { StatusBadge } from "../components/StatusBadge";
import type { AgentTurn, CustomerSummary, TurnStatus } from "../types";

interface Message {
  id: number;
  role: "customer" | "agent";
  text: string;
  status?: TurnStatus;
  turn?: AgentTurn;
}

const SCENARIO_LABELS: Record<string, string> = {
  duplicate_charge: "duplicate charge",
  overdue_transfer: "overdue transfer",
  blocked_card: "blocked card",
  expired_card: "expired card",
  no_planted_issue: "no issue",
};

const SUGGESTIONS = [
  "I was charged twice at Corner Grocer, please refund the duplicate payment",
  "I lost my card",
  "My transfer still hasn't arrived",
  "Why was I charged a fee for withdrawing cash?",
  "How do I close my account?",
];

// Renders [FAQ-001] and [FAQ-001, FAQ-022] citations as tags.
const CITATION = /^\[FAQ-\d{3}(?:,\s*FAQ-\d{3})*\]$/;

function AnswerText({ text }: { text: string }) {
  const parts = text.split(/(\[FAQ-\d{3}(?:,\s*FAQ-\d{3})*\])/g);
  return (
    <>
      {parts.map((p, i) =>
        CITATION.test(p) ? (
          p.match(/FAQ-\d{3}/g)!.map((id) => <span key={`${i}-${id}`} className="cite">{id}</span>)
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </>
  );
}

export function ChatPage() {
  const [customers, setCustomers] = useState<CustomerSummary[]>([]);
  const [customerId, setCustomerId] = useState<string>("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<AgentTurn | null>(null);
  const nextId = useRef(1);
  const bottom = useRef<HTMLDivElement>(null);

  // Load customers; while the API is down (or still loading its models), retry every 3 s.
  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | undefined;
    let cancelled = false;
    const load = () => {
      api
        .customers()
        .then((cs) => {
          if (cancelled) return;
          setError(null);
          setCustomers(cs);
          if (cs.length) setCustomerId(cs[0].id);
        })
        .catch((e: Error) => {
          if (cancelled) return;
          setError(`Cannot reach the API (${e.message}). Is the backend running on port 8000? Retrying…`);
          timer = setTimeout(load, 3000);
        });
    };
    load();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  // Poll the traces of turns waiting for a human decision.
  useEffect(() => {
    const waiting = messages.filter((m) => m.status === "awaiting_approval" && m.turn);
    if (!waiting.length) return;
    const timer = setInterval(async () => {
      for (const m of waiting) {
        try {
          const trace = await api.trace(m.turn!.thread_id);
          if (trace.status !== "awaiting_approval") {
            // The final answer repeats the draft the customer already saw: show only what is new.
            const final = trace.final_answer ?? "";
            const text = final.startsWith(m.text) ? final.slice(m.text.length).trim() : final;
            const turn = { ...m.turn!, status: trace.status };
            setMessages((prev) => [
              ...prev.map((x) => (x.id === m.id ? { ...x, status: trace.status, turn } : x)),
              { id: nextId.current++, role: "agent", text: text || final, status: trace.status, turn },
            ]);
            setSelected((sel) => (sel?.thread_id === turn.thread_id ? turn : sel));
          }
        } catch {
          /* keep polling */
        }
      }
    }, 3000);
    return () => clearInterval(timer);
  }, [messages]);

  const customer = customers.find((c) => c.id === customerId);

  async function send(text: string) {
    if (!text.trim() || !customerId || busy) return;
    setError(null);
    setBusy(true);
    setInput("");
    setMessages((prev) => [...prev, { id: nextId.current++, role: "customer", text }]);
    try {
      const turn = await api.chat(customerId, text);
      setMessages((prev) => [...prev, { id: nextId.current++, role: "agent", text: turn.answer, status: turn.status, turn }]);
      setSelected(turn);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="chat-layout">
      <aside className="panel sidebar">
        <h2>Customer</h2>
        <select
          value={customerId}
          onChange={(e) => {
            setCustomerId(e.target.value);
            setMessages([]);
            setSelected(null);
          }}
        >
          {customers.map((c) => (
            <option key={c.id} value={c.id}>
              {c.demo_scenario ? "★ " : ""}
              {c.id} · {c.full_name}
            </option>
          ))}
        </select>
        {customer && (
          <p className="small muted">
            {customer.plan} plan · {customer.n_accounts} account(s) · {customer.n_cards} card(s)
            {customer.demo_scenario && (
              <>
                <br />
                <span className="pill pill-warn">demo: {SCENARIO_LABELS[customer.demo_scenario] ?? customer.demo_scenario}</span>
              </>
            )}
          </p>
        )}
        <h3>Try</h3>
        <ul className="suggestions">
          {SUGGESTIONS.map((s) => (
            <li key={s}>
              <button className="link" onClick={() => send(s)} disabled={busy}>
                {s}
              </button>
            </li>
          ))}
        </ul>
        <p className="small muted note">All customers and transactions are synthetic. Bank X is fictional.</p>
      </aside>

      <section className="panel chat">
        <div className="messages">
          {messages.length === 0 && <p className="muted center">Ask Bank X support anything about cards, payments, transfers or fees.</p>}
          {messages.map((m) => (
            <div
              key={m.id}
              className={`msg msg-${m.role} ${m.turn && selected?.thread_id === m.turn.thread_id ? "msg-selected" : ""}`}
              onClick={() => m.turn && setSelected(m.turn)}
            >
              <div className="bubble">
                <AnswerText text={m.text} />
              </div>
              {m.status && (
                <div className="msg-meta">
                  <StatusBadge status={m.status} />
                  {m.turn && <span className="muted small">{m.turn.intent} · {((m.turn.confidence ?? 0) * 100).toFixed(1)}%</span>}
                </div>
              )}
            </div>
          ))}
          {busy && <div className="msg msg-agent"><div className="bubble typing">Agent is working…</div></div>}
          <div ref={bottom} />
        </div>
        {error && <div className="error">{error}</div>}
        <form
          className="composer"
          onSubmit={(e) => {
            e.preventDefault();
            send(input);
          }}
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={customer ? `Message as ${customer.full_name}…` : "Loading customers…"}
            maxLength={1000}
            disabled={busy}
          />
          <button type="submit" disabled={busy || !input.trim()}>
            Send
          </button>
        </form>
      </section>

      <AgentSteps turn={selected} />
    </div>
  );
}
