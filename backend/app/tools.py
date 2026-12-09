"""Tools the agent can call on the synthetic Bank X database.

Every tool has a Pydantic **input** model (what the LLM may send) and **output** model
(what it gets back), and is registered in `TOOLS` with a description. Step 6 turns
`input_model.model_json_schema()` into the LLM's function declarations.

Safety rules, enforced here rather than trusted to the prompt:

1. **The customer comes from the context, never from the LLM.** Inputs forbid extra
   fields, so the model cannot pass a `customer_id`; every query is filtered on
   `ToolContext.customer_id`, and another customer's card / transaction / transfer is
   reported as "not found" (its existence is not revealed).
2. **Only the flow's tools.** `execute_tool(..., allowed=...)` refuses any tool that is
   not listed for the current flow in `intent_routing.yaml`.
3. **Sensitive tools never act.** `block_card` and `request_refund` validate the
   request and store a `PendingAction` (status `pending`). Nothing changes on the card
   or the balance until a human calls `decide_pending_action` (approve / edit / reject);
   only then do `_EXECUTORS` run.
4. **Errors are results, not crashes.** Invalid arguments or business-rule violations
   come back as `ToolResult(ok=False, error=...)`, so the agent can explain or escalate.

Amounts: the database stores integer cents; tools speak EUR with 2 decimals.
Time: tools use `Settings.reference_now` (noon on the reference date), the same clock
as the seed generator, so results are reproducible.
"""

from __future__ import annotations

import re
import time as _time
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from .db import Account, Card, Customer, PendingAction, Ticket, Transaction, Transfer, session_scope
from .settings import get_settings

TxType = Literal["card_payment", "atm_withdrawal", "transfer_in", "transfer_out", "fee", "refund"]
TxStatus = Literal["completed", "pending", "declined", "reverted"]
TransferStatus = Literal["completed", "pending", "failed"]
BlockReason = Literal["lost", "stolen", "suspected_fraud"]
RefundReason = Literal["duplicate_charge", "fee_charged_in_error", "failed_payment_not_returned", "other"]

REFUNDABLE_TYPES = ("card_payment", "fee")


# --------------------------------------------------------------------------- #
# Context, errors, results
# --------------------------------------------------------------------------- #
@dataclass
class ToolContext:
    """Who the tools act for. Built by the agent/API from the authenticated session."""

    customer_id: str
    session_factory: sessionmaker[Session]
    now: datetime = field(default_factory=lambda: get_settings().reference_now)
    flow: str | None = None  # stored on tickets
    thread_id: str | None = None  # LangGraph thread, stored on pending actions and tickets


class ToolError(Exception):
    """A business-rule violation the agent should explain (not a bug)."""


class ToolResult(BaseModel):
    """What `execute_tool` returns, and what the agent trace records."""

    tool: str
    args: dict[str, Any]
    ok: bool
    output: dict[str, Any] | None = None
    error: str | None = None
    sensitive: bool = False
    pending_action_id: str | None = None  # set when a sensitive tool queued an action
    latency_ms: float = 0.0


class _Input(BaseModel):
    # extra="forbid": the LLM cannot smuggle in fields such as customer_id.
    model_config = ConfigDict(extra="forbid")


def _eur(cents: int) -> float:
    return round(cents / 100, 2)


def _cents(eur: float) -> int:
    return int(round(eur * 100))


def _next_id(s: Session, column, prefix: str, width: int) -> str:
    """Next sequential id such as PA-00003 (max existing number + 1)."""
    ids = s.scalars(select(column).where(column.like(f"{prefix}-%"))).all()
    n = max((int(re.sub(r"\D", "", i)) for i in ids), default=0)
    return f"{prefix}-{n + 1:0{width}d}"


# --------------------------------------------------------------------------- #
# Ownership helpers: every lookup is scoped to ctx.customer_id
# --------------------------------------------------------------------------- #
def _account_ids(s: Session, ctx: ToolContext) -> list[str]:
    return list(s.scalars(select(Account.id).where(Account.customer_id == ctx.customer_id)))


def _owned_card(s: Session, ctx: ToolContext, card_id: str) -> Card:
    card = s.get(Card, card_id)
    if card is None or card.account_id not in _account_ids(s, ctx):
        raise ToolError(f"Card {card_id} was not found for this customer.")
    return card


def _owned_transaction(s: Session, ctx: ToolContext, tx_id: str) -> Transaction:
    tx = s.get(Transaction, tx_id)
    if tx is None or tx.account_id not in _account_ids(s, ctx):
        raise ToolError(f"Transaction {tx_id} was not found for this customer.")
    return tx


def _card_last4(s: Session, ctx: ToolContext) -> dict[str, str]:
    cards = s.scalars(select(Card).where(Card.account_id.in_(_account_ids(s, ctx))))
    return {c.id: c.last4 for c in cards}


# --------------------------------------------------------------------------- #
# Shared output models
# --------------------------------------------------------------------------- #
class TransactionOut(BaseModel):
    transaction_id: str
    created_at: datetime
    type: str
    description: str
    category: str
    amount_eur: float  # negative = money out
    original_currency: str
    original_amount: float | None = None  # only for foreign-currency payments
    status: str
    card_last4: str | None = None
    transfer_id: str | None = None


def _tx_out(tx: Transaction, last4: dict[str, str]) -> TransactionOut:
    return TransactionOut(
        transaction_id=tx.id, created_at=tx.created_at, type=tx.type, description=tx.description,
        category=tx.category, amount_eur=_eur(tx.amount_cents), original_currency=tx.original_currency,
        original_amount=_eur(tx.original_amount_cents) if tx.original_currency != "EUR" else None,
        status=tx.status, card_last4=last4.get(tx.card_id) if tx.card_id else None, transfer_id=tx.transfer_id,
    )


class PendingActionOut(BaseModel):
    """Returned by the sensitive tools: the request is queued, NOT executed."""

    action_id: str
    tool: str
    status: Literal["pending_approval"] = "pending_approval"
    summary: str
    args: dict[str, Any]
    created_at: datetime
    note: str = "This action needs approval by a Bank X team member. It has NOT been executed yet."


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    fn: Callable[[ToolContext, Session, Any], BaseModel]
    sensitive: bool = False

    def declaration(self) -> dict[str, Any]:
        """Name, description and JSON schema of the input: what the LLM sees."""
        return {"name": self.name, "description": self.description,
                "parameters": self.input_model.model_json_schema()}


TOOLS: dict[str, ToolSpec] = {}


def _tool(name: str, description: str, input_model: type[BaseModel], output_model: type[BaseModel],
          sensitive: bool = False):
    def register(fn):
        TOOLS[name] = ToolSpec(name, description, input_model, output_model, fn, sensitive)
        return fn
    return register


# --------------------------------------------------------------------------- #
# 1. get_customer
# --------------------------------------------------------------------------- #
class GetCustomerInput(_Input):
    pass


class AccountOut(BaseModel):
    account_id: str
    account_type: str
    iban_masked: str
    currency: str
    balance_eur: float  # booked balance
    available_eur: float  # balance minus pending card payments / transfers
    pending_debits_eur: float
    status: str


class CustomerOut(BaseModel):
    customer_id: str
    first_name: str
    plan: str
    kyc_status: str
    customer_since: date
    accounts: list[AccountOut]


@_tool("get_customer",
       "Profile of the customer in this conversation: first name, plan (standard or premium), "
       "and each account with its booked balance, available balance and pending debits.",
       GetCustomerInput, CustomerOut)
def get_customer(ctx: ToolContext, s: Session, _: GetCustomerInput) -> CustomerOut:
    cust = s.get(Customer, ctx.customer_id)
    if cust is None:
        raise ToolError(f"Customer {ctx.customer_id} does not exist.")
    # Data minimisation: no e-mail, phone, date of birth or full IBAN.
    return CustomerOut(
        customer_id=cust.id, first_name=cust.first_name, plan=cust.plan, kyc_status=cust.kyc_status,
        customer_since=cust.created_at.date(),
        accounts=[AccountOut(account_id=a.id, account_type=a.account_type, iban_masked=f"**** {a.iban[-4:]}",
                             currency=a.currency, balance_eur=_eur(a.balance_cents),
                             available_eur=_eur(a.available_cents),
                             pending_debits_eur=_eur(a.balance_cents - a.available_cents), status=a.status)
                  for a in sorted(cust.accounts, key=lambda a: a.id)],
    )


# --------------------------------------------------------------------------- #
# 2. get_transactions
# --------------------------------------------------------------------------- #
class GetTransactionsInput(_Input):
    days: int = Field(90, ge=1, le=90, description="How many days back to look (history covers 90 days).")
    type: TxType | None = Field(None, description="Only this transaction type.")
    status: TxStatus | None = Field(None, description="Only this status.")
    merchant: str | None = Field(None, max_length=64, description="Text contained in the description, any case.")
    card_id: str | None = Field(None, description="Only payments with this card (e.g. CARD-00012).")
    limit: int = Field(20, ge=1, le=50, description="Maximum number of transactions returned (newest first).")


class TransactionsOut(BaseModel):
    period_start: datetime
    period_end: datetime
    total_matched: int
    returned: int
    transactions: list[TransactionOut]


@_tool("get_transactions",
       "The customer's transactions, newest first, with optional filters (days back, type, status, "
       "merchant text, card). Amounts in EUR, negative = money out.",
       GetTransactionsInput, TransactionsOut)
def get_transactions(ctx: ToolContext, s: Session, inp: GetTransactionsInput) -> TransactionsOut:
    start = ctx.now - timedelta(days=inp.days)
    q = select(Transaction).where(Transaction.account_id.in_(_account_ids(s, ctx)),
                                  Transaction.created_at >= start, Transaction.created_at <= ctx.now)
    if inp.type:
        q = q.where(Transaction.type == inp.type)
    if inp.status:
        q = q.where(Transaction.status == inp.status)
    if inp.merchant:
        q = q.where(func.lower(Transaction.description).contains(inp.merchant.lower()))
    if inp.card_id:
        q = q.where(Transaction.card_id == inp.card_id)
    rows = s.scalars(q.order_by(Transaction.created_at.desc(), Transaction.id.desc())).all()
    last4 = _card_last4(s, ctx)
    return TransactionsOut(period_start=start, period_end=ctx.now, total_matched=len(rows),
                           returned=min(len(rows), inp.limit),
                           transactions=[_tx_out(t, last4) for t in rows[:inp.limit]])


# --------------------------------------------------------------------------- #
# 3. find_duplicate_charges
# --------------------------------------------------------------------------- #
class FindDuplicatesInput(_Input):
    days: int = Field(90, ge=1, le=90, description="How many days back to look (history covers 90 days).")
    window_minutes: int = Field(10, ge=1, le=1440,
                                description="Max minutes between two charges to count as a duplicate.")


class DuplicatePair(BaseModel):
    card_last4: str | None
    merchant: str
    amount_eur: float
    seconds_apart: int
    original: TransactionOut
    duplicate: TransactionOut
    # FAQ-001: a true duplicate has BOTH lines completed; pending + completed is usually
    # an authorisation hold that disappears by itself.
    likely_true_duplicate: bool
    refund_request_id: str | None = None  # an existing refund request for the duplicate line


class DuplicatesOut(BaseModel):
    card_payments_checked: int
    pairs: list[DuplicatePair]


@_tool("find_duplicate_charges",
       "Finds card payments charged twice: same card, same merchant, same amount, within a few minutes. "
       "Says whether each pair is a likely true duplicate (both completed) or probably an authorisation hold.",
       FindDuplicatesInput, DuplicatesOut)
def find_duplicate_charges(ctx: ToolContext, s: Session, inp: FindDuplicatesInput) -> DuplicatesOut:
    txs = s.scalars(select(Transaction).where(
        Transaction.account_id.in_(_account_ids(s, ctx)), Transaction.type == "card_payment",
        Transaction.status.in_(("completed", "pending")), Transaction.amount_cents < 0,
        Transaction.created_at >= ctx.now - timedelta(days=inp.days), Transaction.created_at <= ctx.now,
    ).order_by(Transaction.created_at, Transaction.id)).all()

    groups: dict[tuple, list[Transaction]] = {}
    for t in txs:
        groups.setdefault((t.card_id, t.description, t.amount_cents), []).append(t)

    last4, refunds = _card_last4(s, ctx), _open_refund_requests(s, ctx)
    pairs = []
    for (_, merchant, amount), items in groups.items():
        for a, b in zip(items, items[1:]):  # consecutive charges of the same group
            gap = int((b.created_at - a.created_at).total_seconds())
            if gap <= inp.window_minutes * 60:
                pairs.append(DuplicatePair(
                    card_last4=last4.get(a.card_id), merchant=merchant, amount_eur=_eur(-amount),
                    seconds_apart=gap, original=_tx_out(a, last4), duplicate=_tx_out(b, last4),
                    likely_true_duplicate=a.status == b.status == "completed",
                    refund_request_id=refunds.get(b.id) or refunds.get(a.id)))
    pairs.sort(key=lambda p: p.duplicate.created_at, reverse=True)
    return DuplicatesOut(card_payments_checked=len(txs), pairs=pairs)


# --------------------------------------------------------------------------- #
# 4. get_card_status
# --------------------------------------------------------------------------- #
class GetCardStatusInput(_Input):
    card_id: str | None = Field(None, description="One card (e.g. CARD-00012); omit for all the customer's cards.")


class CardStatusOut(BaseModel):
    card_id: str
    last4: str
    brand: str
    card_type: str
    status: str  # active | blocked | expired
    expiry_date: date
    expires_in_days: int
    blocked_at: datetime | None
    blocked_reason: str | None
    declined_attempts_since_block: int
    can_be_blocked: bool  # active and no block request already pending
    pending_block_request_id: str | None


class CardsOut(BaseModel):
    cards: list[CardStatusOut]


@_tool("get_card_status",
       "Status of the customer's cards (active, blocked or expired), expiry date, block date and reason, "
       "declined attempts after a block, and whether a block request is already pending.",
       GetCardStatusInput, CardsOut)
def get_card_status(ctx: ToolContext, s: Session, inp: GetCardStatusInput) -> CardsOut:
    if inp.card_id:
        cards = [_owned_card(s, ctx, inp.card_id)]
    else:
        cards = list(s.scalars(select(Card).where(Card.account_id.in_(_account_ids(s, ctx))).order_by(Card.id)))
    pending_blocks = {a.args["card_id"]: a.id for a in s.scalars(select(PendingAction).where(
        PendingAction.customer_id == ctx.customer_id, PendingAction.tool == "block_card",
        PendingAction.status == "pending"))}
    out = []
    for c in cards:
        declined = 0
        if c.blocked_at is not None:
            declined = s.scalar(select(func.count()).select_from(Transaction).where(
                Transaction.card_id == c.id, Transaction.status == "declined",
                Transaction.created_at > c.blocked_at)) or 0
        out.append(CardStatusOut(
            card_id=c.id, last4=c.last4, brand=c.brand, card_type=c.card_type, status=c.status,
            expiry_date=c.expiry_date, expires_in_days=(c.expiry_date - ctx.now.date()).days,
            blocked_at=c.blocked_at, blocked_reason=c.blocked_reason, declined_attempts_since_block=declined,
            can_be_blocked=c.status == "active" and c.id not in pending_blocks,
            pending_block_request_id=pending_blocks.get(c.id)))
    return CardsOut(cards=out)


# --------------------------------------------------------------------------- #
# 5. get_transfer_status
# --------------------------------------------------------------------------- #
class GetTransferStatusInput(_Input):
    transfer_id: str | None = Field(None, description="One transfer (e.g. TRF-00042); omit to list recent ones.")
    status: TransferStatus | None = Field(None, description="Only transfers with this status.")
    days: int = Field(90, ge=1, le=90, description="How many days back to look (ignored with transfer_id).")
    limit: int = Field(10, ge=1, le=50)


class TransferOut(BaseModel):
    transfer_id: str
    direction: str
    scheme: str  # sepa | instant | international
    counterparty_name: str
    amount_eur: float
    currency: str
    reference: str
    status: str
    created_at: datetime
    expected_by: datetime
    completed_at: datetime | None
    is_overdue: bool  # still pending after the expected date
    failure_reason: str | None


class TransfersOut(BaseModel):
    transfers: list[TransferOut]


@_tool("get_transfer_status",
       "Status of the customer's bank transfers: completed, pending or failed, the expected arrival date, "
       "whether a pending transfer is overdue, and the failure reason.",
       GetTransferStatusInput, TransfersOut)
def get_transfer_status(ctx: ToolContext, s: Session, inp: GetTransferStatusInput) -> TransfersOut:
    acc_ids = _account_ids(s, ctx)
    if inp.transfer_id:
        t = s.get(Transfer, inp.transfer_id)
        if t is None or t.account_id not in acc_ids:
            raise ToolError(f"Transfer {inp.transfer_id} was not found for this customer.")
        rows = [t]
    else:
        q = select(Transfer).where(Transfer.account_id.in_(acc_ids),
                                   Transfer.created_at >= ctx.now - timedelta(days=inp.days),
                                   Transfer.created_at <= ctx.now)
        if inp.status:
            q = q.where(Transfer.status == inp.status)
        rows = list(s.scalars(q.order_by(Transfer.created_at.desc()).limit(inp.limit)))
    return TransfersOut(transfers=[TransferOut(
        transfer_id=t.id, direction=t.direction, scheme=t.scheme, counterparty_name=t.counterparty_name,
        amount_eur=_eur(t.amount_cents), currency=t.currency, reference=t.reference, status=t.status,
        created_at=t.created_at, expected_by=t.expected_by, completed_at=t.completed_at,
        is_overdue=t.status == "pending" and ctx.now > t.expected_by, failure_reason=t.failure_reason,
    ) for t in rows])


# --------------------------------------------------------------------------- #
# Sensitive tools: validate, then queue a PendingAction (never execute)
# --------------------------------------------------------------------------- #
class BlockCardInput(_Input):
    card_id: str = Field(description="The card to block permanently (e.g. CARD-00012).")
    reason: BlockReason


class RequestRefundInput(_Input):
    transaction_id: str = Field(description="The charge to refund (e.g. TX-001234).")
    reason: RefundReason
    amount_eur: float | None = Field(None, gt=0, description="Amount to refund; omit for the full charge.")
    explanation: str = Field("", max_length=300, description="Short explanation for the reviewer.")


def _open_refund_requests(s: Session, ctx: ToolContext) -> dict[str, str]:
    """transaction_id -> id of a refund request that is pending or already executed."""
    return {a.args["transaction_id"]: a.id for a in s.scalars(select(PendingAction).where(
        PendingAction.customer_id == ctx.customer_id, PendingAction.tool == "request_refund",
        PendingAction.status.in_(("pending", "executed"))))}


def _check_block(s: Session, ctx: ToolContext, inp: BlockCardInput) -> tuple[Card, str]:
    card = _owned_card(s, ctx, inp.card_id)
    if card.status != "active":
        raise ToolError(f"Card {card.id} (**** {card.last4}) is {card.status} and cannot be blocked.")
    return card, f"Block card {card.id} (**** {card.last4}, {card.card_type}) - reason: {inp.reason}"


def _check_refund(s: Session, ctx: ToolContext, inp: RequestRefundInput,
                  ignore_action: str | None = None) -> tuple[Transaction, int, str]:
    tx = _owned_transaction(s, ctx, inp.transaction_id)
    if tx.type not in REFUNDABLE_TYPES or tx.amount_cents >= 0:
        raise ToolError(f"Transaction {tx.id} ({tx.type}) is not a charge that Bank X can refund.")
    if tx.status == "pending":
        raise ToolError(f"Transaction {tx.id} is still pending: wait until it completes (FAQ-001).")
    if tx.status in ("declined", "reverted"):
        raise ToolError(f"Transaction {tx.id} is {tx.status}: no money was taken.")
    existing = _open_refund_requests(s, ctx).get(tx.id)
    if existing and existing != ignore_action:
        raise ToolError(f"A refund request for {tx.id} already exists ({existing}).")
    charged = -tx.amount_cents
    amount = charged if inp.amount_eur is None else _cents(inp.amount_eur)
    if amount > charged:
        raise ToolError(f"Refund EUR {_eur(amount):.2f} is more than the charge of EUR {_eur(charged):.2f}.")
    return tx, amount, (f"Refund EUR {_eur(amount):.2f} of {tx.id} ({tx.description}, "
                        f"{tx.created_at:%Y-%m-%d}) - reason: {inp.reason}")


def _queue(s: Session, ctx: ToolContext, tool: str, inp: BaseModel, summary: str) -> PendingActionOut:
    action = PendingAction(id=_next_id(s, PendingAction.id, "PA", 5), customer_id=ctx.customer_id, tool=tool,
                           args=inp.model_dump(mode="json"), summary=summary, status="pending",
                           created_at=ctx.now, thread_id=ctx.thread_id)
    s.add(action)
    return PendingActionOut(action_id=action.id, tool=tool, summary=summary, args=action.args,
                            created_at=action.created_at)


@_tool("block_card",
       "SENSITIVE. Prepares a permanent block of a lost, stolen or compromised card. The block is NOT done "
       "now: it is sent to the card security team for approval. Get the card_id from get_card_status first.",
       BlockCardInput, PendingActionOut, sensitive=True)
def block_card(ctx: ToolContext, s: Session, inp: BlockCardInput) -> PendingActionOut:
    card, summary = _check_block(s, ctx, inp)
    pending = s.scalar(select(PendingAction.id).where(
        PendingAction.customer_id == ctx.customer_id, PendingAction.tool == "block_card",
        PendingAction.status == "pending", PendingAction.args["card_id"].as_string() == card.id))
    if pending:
        raise ToolError(f"A block request for card {card.id} is already waiting for approval ({pending}).")
    return _queue(s, ctx, "block_card", inp, summary)


@_tool("request_refund",
       "SENSITIVE. Prepares a refund request for a completed charge (card payment or fee), e.g. a confirmed "
       "duplicate. No money moves now: the payments team reviews it. Get the transaction_id from "
       "get_transactions or find_duplicate_charges first.",
       RequestRefundInput, PendingActionOut, sensitive=True)
def request_refund(ctx: ToolContext, s: Session, inp: RequestRefundInput) -> PendingActionOut:
    _, _, summary = _check_refund(s, ctx, inp)
    return _queue(s, ctx, "request_refund", inp, summary)


# --------------------------------------------------------------------------- #
# 8. create_ticket
# --------------------------------------------------------------------------- #
class CreateTicketInput(_Input):
    subject: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=1000,
                             description="What the customer needs and what was already checked.")
    priority: Literal["low", "normal", "high"] = "normal"
    related_ids: list[str] = Field(default_factory=list, max_length=10,
                                   description="Transaction, transfer or card ids involved.")


class TicketOut(BaseModel):
    ticket_id: str
    status: Literal["open"] = "open"
    priority: str
    subject: str
    created_at: datetime
    expected_response: str


@_tool("create_ticket",
       "Opens a support ticket for a human agent, e.g. an overdue transfer to investigate or a problem the "
       "assistant cannot solve. Does not change any account, card or balance.",
       CreateTicketInput, TicketOut)
def create_ticket(ctx: ToolContext, s: Session, inp: CreateTicketInput) -> TicketOut:
    ticket = Ticket(id=_next_id(s, Ticket.id, "TKT", 5), customer_id=ctx.customer_id, flow=ctx.flow,
                    subject=inp.subject, description=inp.description, priority=inp.priority, status="open",
                    related_ids=inp.related_ids, created_at=ctx.now, thread_id=ctx.thread_id)
    s.add(ticket)
    # FAQ-025: human agents usually reply within 15 minutes during opening hours.
    return TicketOut(ticket_id=ticket.id, priority=ticket.priority, subject=ticket.subject,
                     created_at=ticket.created_at,
                     expected_response="usually within 15 minutes during opening hours (Mon-Sat, 8:00-20:00)")


# --------------------------------------------------------------------------- #
# Executing tools
# --------------------------------------------------------------------------- #
def execute_tool(name: str, args: dict[str, Any] | None, ctx: ToolContext,
                 allowed: Collection[str] | None = None) -> ToolResult:
    """Validate and run one tool call; never raises for bad calls (returns ok=False).

    `allowed` is the current flow's tool list: the agent passes it so the LLM cannot call
    a tool outside its flow, even if it names one.
    """
    args = args or {}
    spec = TOOLS.get(name)
    if spec is None:
        return ToolResult(tool=name, args=args, ok=False, error=f"Unknown tool '{name}'.")
    if allowed is not None and name not in allowed:
        return ToolResult(tool=name, args=args, ok=False, sensitive=spec.sensitive,
                          error=f"Tool '{name}' is not allowed in this flow.")
    try:
        inp = spec.input_model.model_validate(args)
    except ValidationError as e:
        msg = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'input'}: {err['msg']}" for err in e.errors())
        return ToolResult(tool=name, args=args, ok=False, sensitive=spec.sensitive, error=f"Invalid arguments: {msg}")

    t0 = _time.perf_counter()
    try:
        with session_scope(ctx.session_factory) as s:
            out = spec.fn(ctx, s, inp)
    except ToolError as e:
        return ToolResult(tool=name, args=inp.model_dump(mode="json"), ok=False, sensitive=spec.sensitive,
                          error=str(e), latency_ms=round((_time.perf_counter() - t0) * 1000, 2))
    return ToolResult(tool=name, args=inp.model_dump(mode="json"), ok=True, output=out.model_dump(mode="json"),
                      sensitive=spec.sensitive, pending_action_id=getattr(out, "action_id", None),
                      latency_ms=round((_time.perf_counter() - t0) * 1000, 2))


def tool_declarations(names: Collection[str]) -> list[dict[str, Any]]:
    """Function declarations (name, description, JSON schema) for the given tools."""
    return [TOOLS[n].declaration() for n in names]


# --------------------------------------------------------------------------- #
# Human review of pending actions (used by the agent's resume step and the API)
# --------------------------------------------------------------------------- #
class PendingActionRecord(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    customer_id: str
    tool: str
    args: dict[str, Any]
    summary: str
    status: str
    created_at: datetime
    thread_id: str | None
    decided_at: datetime | None
    reviewer: str | None
    reviewer_note: str | None
    edited: bool
    result: dict[str, Any] | None


def _execute_block(s: Session, ctx: ToolContext, inp: BlockCardInput) -> dict[str, Any]:
    card, _ = _check_block(s, ctx, inp)  # re-checked: the card may have changed since the request
    card.status, card.blocked_at, card.blocked_reason = "blocked", ctx.now, inp.reason
    # FAQ-006 / FAQ-008: a replacement card is ordered automatically.
    return {"card_id": card.id, "last4": card.last4, "card_status": "blocked", "blocked_at": ctx.now.isoformat(),
            "replacement_card": "ordered, delivery in 5 to 7 business days"}


def _execute_refund(s: Session, ctx: ToolContext, inp: RequestRefundInput, action_id: str) -> dict[str, Any]:
    tx, amount, _ = _check_refund(s, ctx, inp, ignore_action=action_id)
    refund = Transaction(id=_next_id(s, Transaction.id, "TX", 6), account_id=tx.account_id, card_id=tx.card_id,
                         type="refund", description=f"Refund {tx.description}", category=tx.category,
                         amount_cents=amount, original_currency="EUR", original_amount_cents=amount,
                         status="pending", created_at=ctx.now)
    s.add(refund)
    # FAQ-022: approved refunds are credited within 5 business days (pending credit until then).
    return {"refund_transaction_id": refund.id, "amount_eur": _eur(amount), "refund_status": "pending",
            "credited_within": "5 business days"}


def decide_pending_action(session_factory: sessionmaker[Session], action_id: str,
                          decision: Literal["approve", "edit", "reject"], reviewer: str,
                          note: str | None = None, edited_args: dict[str, Any] | None = None,
                          now: datetime | None = None) -> PendingActionRecord:
    """Apply a human decision. Only here does a sensitive action actually change data.

    - approve: execute with the original arguments.
    - edit: execute with `edited_args` (validated like the LLM's input; same tool, same customer).
    - reject: mark rejected, change nothing.
    Raises ToolError if the action is unknown, already decided, or no longer valid.
    """
    now = now or get_settings().reference_now
    with session_scope(session_factory) as s:
        action = s.get(PendingAction, action_id)
        if action is None:
            raise ToolError(f"Pending action {action_id} does not exist.")
        if action.status != "pending":
            raise ToolError(f"Pending action {action_id} was already {action.status}.")
        action.decided_at, action.reviewer, action.reviewer_note = now, reviewer, note

        if decision == "reject":
            action.status = "rejected"
        else:
            if decision == "edit":
                if not edited_args:
                    raise ToolError("An 'edit' decision needs edited_args.")
                action.args, action.edited = {**action.args, **edited_args}, True
            spec = TOOLS[action.tool]
            try:
                inp = spec.input_model.model_validate(action.args)
            except ValidationError as e:
                raise ToolError(f"Edited arguments are invalid: {e.errors()[0]['msg']}") from e
            action.args = inp.model_dump(mode="json")
            ctx = ToolContext(customer_id=action.customer_id, session_factory=session_factory, now=now)
            if action.tool == "block_card":
                action.result = _execute_block(s, ctx, inp)
            elif action.tool == "request_refund":
                action.result = _execute_refund(s, ctx, inp, action.id)
            else:  # pragma: no cover - only sensitive tools create pending actions
                raise ToolError(f"No executor for tool {action.tool}.")
            action.status = "executed"
        s.flush()
        return PendingActionRecord.model_validate(action)


def list_pending_actions(session_factory: sessionmaker[Session], status: str | None = "pending",
                         customer_id: str | None = None) -> list[PendingActionRecord]:
    with session_scope(session_factory) as s:
        q = select(PendingAction)
        if status:
            q = q.where(PendingAction.status == status)
        if customer_id:
            q = q.where(PendingAction.customer_id == customer_id)
        return [PendingActionRecord.model_validate(a) for a in s.scalars(q.order_by(PendingAction.created_at,
                                                                                     PendingAction.id))]
