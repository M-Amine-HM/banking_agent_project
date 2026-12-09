// Types mirroring the FastAPI response models (backend/app/agent.py, tracing.py, tools.py).

export type TurnStatus = "answered" | "awaiting_approval" | "approved" | "rejected" | "escalated";

export interface CustomerSummary {
  id: string;
  full_name: string;
  plan: string;
  n_accounts: number;
  n_cards: number;
  demo_scenario: string | null;
}

export interface RetrievedDoc {
  id: string;
  title: string;
  flow: string;
  text: string;
  vector_score: number;
  rerank_score: number | null;
  rank: number;
}

export interface ToolCall {
  tool: string;
  args: Record<string, unknown>;
  ok: boolean;
  output: Record<string, unknown> | null;
  error: string | null;
  sensitive: boolean;
  pending_action_id: string | null;
  latency_ms: number;
}

export interface PendingAction {
  id: string;
  customer_id: string;
  tool: string;
  args: Record<string, unknown>;
  summary: string;
  status: string;
  created_at: string;
  thread_id: string | null;
  decided_at: string | null;
  reviewer: string | null;
  reviewer_note: string | null;
  edited: boolean;
  result: Record<string, unknown> | null;
}

export interface TraceStep {
  node: string;
  started_at: string;
  duration_ms: number;
  data: Record<string, unknown>;
}

export interface LLMTotals {
  calls: number;
  input_tokens: number;
  output_tokens: number;
  thinking_tokens: number;
  cost_usd: number;
  latency_s: number;
}

export interface Guardrail {
  passed: boolean;
  issues: string[];
  review_reasons: string[];
}

export interface AgentTurn {
  thread_id: string;
  status: TurnStatus;
  answer: string;
  intent: string | null;
  confidence: number | null;
  flow: string | null;
  escalation_reason: string | null;
  citations: string[];
  retrieved_docs: RetrievedDoc[];
  tool_calls: ToolCall[];
  pending_actions: PendingAction[];
  guardrail: Guardrail | null;
  review_request: ReviewRequest | null;
  review: Record<string, unknown> | null;
  steps: TraceStep[];
  llm: LLMTotals;
  latency_ms: number;
}

export interface ReviewRequest {
  thread_id: string;
  customer_id: string;
  message: string;
  intent: string;
  confidence: number;
  flow: string;
  draft_answer: string;
  citations: string[];
  guardrail: Guardrail;
  pending_actions: PendingAction[];
}

export interface ReviewItem {
  review_id: string;
  customer_id: string;
  created_at: string;
  request: ReviewRequest;
}

export interface TraceRecord {
  trace_id: string;
  status: TurnStatus;
  final_answer: string | null;
  review: Record<string, unknown> | null;
}

export interface ReviewDecision {
  decision: "approve" | "edit" | "reject";
  reviewer?: string;
  note?: string;
  edited_args?: Record<string, unknown>;
  edited_answer?: string;
}
