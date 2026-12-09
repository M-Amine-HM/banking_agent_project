// Thin client for the FastAPI backend. The base URL comes from VITE_API_URL (.env).
import type { AgentTurn, CustomerSummary, ReviewDecision, ReviewItem, TraceRecord } from "./types";

export const API_URL: string = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<{ status: string; llm_model: string; pending_reviews: number }>("/health"),
  customers: () => request<CustomerSummary[]>("/customers"),
  chat: (customer_id: string, message: string) =>
    request<AgentTurn>("/chat", { method: "POST", body: JSON.stringify({ customer_id, message }) }),
  pendingApprovals: () => request<ReviewItem[]>("/pending-approvals"),
  decide: (reviewId: string, decision: ReviewDecision) =>
    request<AgentTurn>(`/approvals/${reviewId}`, { method: "POST", body: JSON.stringify(decision) }),
  trace: (traceId: string) => request<TraceRecord>(`/traces/${traceId}`),
};
