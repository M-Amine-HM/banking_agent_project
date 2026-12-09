import type { TurnStatus } from "../types";

const LABELS: Record<TurnStatus, string> = {
  answered: "Answered",
  awaiting_approval: "Awaiting approval",
  approved: "Approved",
  rejected: "Rejected",
  escalated: "Escalated to human",
};

export function StatusBadge({ status }: { status: TurnStatus }) {
  return <span className={`badge badge-${status}`}>{LABELS[status] ?? status}</span>;
}
