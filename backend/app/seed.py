"""Synthetic data generator for the fictional "Bank X".

ALL data is synthetic: names, IBANs and phone numbers come from Faker, merchants
are invented, and e-mails use the reserved `example.com` domain. A fixed seed and a
fixed reference date (`settings.yaml`) make the database identical on every run.

On top of normal activity the generator *plants* problem cases the agent must handle:
duplicate card charges, pending (on-time and overdue) transfers, failed transfers,
blocked cards (with declined attempts after the block) and expired cards.
The fee rules in `FEES` are the same as the ones written in the FAQ documents.

Run:  python -m app.seed      (from the `backend/` directory)
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

from faker import Faker
from pydantic import BaseModel
from sqlalchemy import Engine, func, select

from .db import Account, Card, Customer, Transaction, Transfer, get_engine, init_db, make_session_factory, session_scope
from .settings import get_settings

# --------------------------------------------------------------------------- #
# Bank X fee schedule (mirrors FAQ-017 .. FAQ-021). Amounts in cents.
# --------------------------------------------------------------------------- #
FEES = {
    "premium_monthly_cents": 799,
    "atm_free_allowance_cents": {"standard": 20_000, "premium": 40_000},  # per calendar month
    "atm_fee_rate": 0.02,  # on the part above the allowance
    "fx_fee_rate": {"standard": 0.005, "premium": 0.0},  # card payments in a foreign currency
    "international_transfer_cents": 300,
    "card_replacement_cents": {"standard": 500, "premium": 0},
}
FX_TO_EUR = {"USD": 0.92, "GBP": 1.17}
TRANSFER_BUSINESS_DAYS = {"sepa": 1, "instant": 0, "international": 5}

# Invented merchants: (name, category, typical amount in EUR, foreign currency or None)
MERCHANTS: list[tuple[str, str, float, str | None]] = [
    ("FreshMart", "groceries", 45, None),
    ("GreenLeaf Market", "groceries", 30, None),
    ("Corner Grocer", "groceries", 15, None),
    ("UrbanFuel", "transport", 55, None),
    ("CityTransit", "transport", 12, None),
    ("QuickRide Taxi", "transport", 18, None),
    ("Cafe Lumen", "restaurants", 9, None),
    ("Olive & Thyme", "restaurants", 38, None),
    ("StreamBox", "subscriptions", 13, None),
    ("PageTurn Books", "shopping", 22, None),
    ("TechNest", "electronics", 120, None),
    ("Northwind Clothing", "shopping", 60, None),
    ("Bloom Pharmacy", "health", 16, None),
    ("PixelPlay Games", "entertainment", 25, None),
    ("SkyHop Airlines", "travel", 180, "USD"),
    ("Harbor Hotel London", "travel", 140, "GBP"),
    ("Maple Diner NYC", "restaurants", 35, "USD"),
    ("Thames Bookshop", "shopping", 28, "GBP"),
    ("CloudHost Inc", "subscriptions", 19, "USD"),
]
# Foreign merchants are picked less often (~8% of card payments).
MERCHANT_WEIGHTS = [0.25 if m[3] else 1.0 for m in MERCHANTS]
TRANSFER_FAILURE_REASONS = [
    "Beneficiary IBAN is invalid",
    "Rejected by the beneficiary bank",
    "Beneficiary account closed",
]
BLOCK_REASONS = ["lost", "stolen", "suspected_fraud"]


# --------------------------------------------------------------------------- #
# Summary schemas (returned by `seed_database`, saved to reports/ by the notebook)
# --------------------------------------------------------------------------- #
class DuplicateCharge(BaseModel):
    customer_id: str
    card_id: str
    original_tx_id: str
    duplicate_tx_id: str
    merchant: str
    amount_eur: float


class PlantedCases(BaseModel):
    duplicate_charges: list[DuplicateCharge]
    pending_transfers_on_time: list[str]
    pending_transfers_overdue: list[str]
    failed_transfers: list[str]
    blocked_cards: list[str]
    expired_cards: list[str]


class SeedSummary(BaseModel):
    seed: int
    reference_date: date
    counts: dict[str, int]
    transactions_by_type: dict[str, int]
    transactions_by_status: dict[str, int]
    planted: PlantedCases
    demo_customers: dict[str, str]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def add_business_days(start: datetime, days: int) -> datetime:
    """Add `days` business days (Mon-Fri). 0 days = same moment."""
    current = start
    added = 0
    while added < days:
        current += timedelta(days=1)
        if current.weekday() < 5:
            added += 1
    return current


def _month_key(ts: datetime) -> tuple[int, int]:
    return ts.year, ts.month


@dataclass
class _Event:
    """A not-yet-materialised core activity, sorted by time before processing."""
    ts: datetime
    kind: str  # card_payment | atm_withdrawal | transfer_out | refund
    account: Account
    customer: Customer


@dataclass
class _Builder:
    seed: int
    reference_date: date
    rng: random.Random = field(init=False)
    fake: Faker = field(init=False)
    now: datetime = field(init=False)
    customers: list[Customer] = field(default_factory=list)
    accounts: list[Account] = field(default_factory=list)
    cards: list[Card] = field(default_factory=list)
    transfers: list[Transfer] = field(default_factory=list)
    transactions: list[Transaction] = field(default_factory=list)
    _counters: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)
        self.fake = Faker("en_IE")
        self.fake.seed_instance(self.seed)
        # "Now" for the synthetic bank (noon on the reference date, see Settings.reference_now).
        self.now = datetime.combine(self.reference_date, time(12, 0))

    # -- ids ----------------------------------------------------------------
    def next_id(self, prefix: str, width: int) -> str:
        self._counters[prefix] = self._counters.get(prefix, 0) + 1
        return f"{prefix}-{self._counters[prefix]:0{width}d}"

    # -- random helpers -----------------------------------------------------
    def rand_ts(self, start: datetime, end: datetime) -> datetime:
        seconds = int((end - start).total_seconds())
        return start + timedelta(seconds=self.rng.randrange(seconds))

    def rand_amount(self, typical_eur: float) -> int:
        """Log-normal amount around a typical value, in cents."""
        eur = self.rng.lognormvariate(0, 0.5) * typical_eur
        return max(100, int(round(eur * 100)))

    # -- transactions -------------------------------------------------------
    def add_tx(
        self,
        account: Account,
        ts: datetime,
        type_: str,
        description: str,
        category: str,
        amount_cents: int,
        status: str = "completed",
        card: Card | None = None,
        transfer: Transfer | None = None,
        original_currency: str = "EUR",
        original_amount_cents: int | None = None,
    ) -> Transaction:
        tx = Transaction(
            id=self.next_id("TX", 6),
            account_id=account.id,
            card_id=card.id if card else None,
            transfer_id=transfer.id if transfer else None,
            type=type_,
            description=description,
            category=category,
            amount_cents=amount_cents,
            original_currency=original_currency,
            original_amount_cents=original_amount_cents if original_amount_cents is not None else amount_cents,
            status=status,
            created_at=ts,
        )
        self.transactions.append(tx)
        return tx


def _plan_of(builder: _Builder, account: Account) -> str:
    return next(c.plan for c in builder.customers if c.id == account.customer_id)


# --------------------------------------------------------------------------- #
# Generation steps
# --------------------------------------------------------------------------- #
def _make_customers(b: _Builder, n: int) -> None:
    for i in range(n):
        first, last = b.fake.first_name(), b.fake.last_name()
        age_days = b.rng.randint(18 * 365, 80 * 365)
        b.customers.append(
            Customer(
                id=b.next_id("CUST", 4),
                first_name=first,
                last_name=last,
                email=f"{first}.{last}.{i + 1}@example.com".lower().replace(" ", "").replace("'", ""),
                phone=b.fake.phone_number(),
                city=b.fake.city(),
                date_of_birth=b.reference_date - timedelta(days=age_days),
                plan="premium" if b.rng.random() < 0.2 else "standard",
                kyc_status="verified" if b.rng.random() < 0.95 else "pending",
                created_at=b.now - timedelta(days=b.rng.randint(120, 2000)),
            )
        )


def _make_accounts_and_cards(b: _Builder) -> None:
    for cust in b.customers:
        types = ["current"] + (["savings"] if b.rng.random() < 0.3 else [])
        for acc_type in types:
            acc = Account(
                id=b.next_id("ACC", 5),
                customer_id=cust.id,
                iban=b.fake.unique.iban(),
                account_type=acc_type,
                currency="EUR",
                balance_cents=0,
                available_cents=0,
                status="active",
                opened_at=cust.created_at,
            )
            b.accounts.append(acc)
            if acc_type != "current":
                continue
            card_types = ["physical"] + (["virtual"] if b.rng.random() < 0.4 else [])
            for card_type in card_types:
                b.cards.append(
                    Card(
                        id=b.next_id("CARD", 5),
                        account_id=acc.id,
                        last4=f"{b.rng.randint(0, 9999):04d}",
                        brand=b.rng.choice(["visa", "mastercard"]),
                        card_type=card_type,
                        status="active",
                        expiry_date=b.reference_date + timedelta(days=b.rng.randint(180, 1460)),
                        issued_at=cust.created_at,
                    )
                )


def _plant_card_statuses(b: _Builder, n_blocked: int, n_expired: int) -> tuple[list[str], list[str]]:
    physical = [c for c in b.cards if c.card_type == "physical"]
    chosen = b.rng.sample(physical, n_blocked + n_expired)
    for card in chosen[:n_blocked]:
        card.status = "blocked"
        card.blocked_at = b.now - timedelta(days=b.rng.randint(2, 30), hours=b.rng.randint(0, 12))
        card.blocked_reason = b.rng.choice(BLOCK_REASONS)
    for card in chosen[n_blocked:]:
        card.status = "expired"
        card.expiry_date = b.reference_date - timedelta(days=b.rng.randint(5, 60))
    return [c.id for c in chosen[:n_blocked]], [c.id for c in chosen[n_blocked:]]


def _card_usable(card: Card, ts: datetime) -> bool:
    if card.status == "blocked" and card.blocked_at is not None and ts >= card.blocked_at:
        return False
    return ts.date() <= card.expiry_date


def _make_transfer(
    b: _Builder,
    account: Account,
    ts: datetime,
    direction: str,
    scheme: str,
    amount_cents: int,
    counterparty: str,
    reference: str,
    status: str | None = None,
    failure_reason: str | None = None,
) -> Transfer:
    expected_by = add_business_days(ts, TRANSFER_BUSINESS_DAYS[scheme])
    if scheme == "instant":
        expected_by = ts + timedelta(minutes=10)
    if status is None:
        status = "completed" if expected_by <= b.now else "pending"
    trf = Transfer(
        id=b.next_id("TRF", 5),
        account_id=account.id,
        direction=direction,
        scheme=scheme,
        counterparty_name=counterparty,
        counterparty_iban=b.fake.iban(),
        amount_cents=amount_cents,
        currency="EUR",
        reference=reference,
        status=status,
        created_at=ts,
        expected_by=expected_by,
        completed_at=expected_by if status == "completed" else None,
        failure_reason=failure_reason,
    )
    b.transfers.append(trf)
    return trf


def _make_salaries(b: _Builder, history_days: int) -> None:
    """Three monthly salary transfers (25th of the month) per customer."""
    start = b.now - timedelta(days=history_days)
    for cust in b.customers:
        acc = next(a for a in b.accounts if a.customer_id == cust.id and a.account_type == "current")
        employer = b.fake.company()
        base = b.rng.randint(1800, 4500) * 100
        for months_back in range(3, -1, -1):
            y, m = b.reference_date.year, b.reference_date.month - months_back
            while m <= 0:
                y, m = y - 1, m + 12
            ts = datetime(y, m, 25, 8, 0)
            if not (start <= ts < b.now):
                continue
            amount = base + b.rng.randint(-50, 50) * 100
            trf = _make_transfer(b, acc, ts, "incoming", "sepa", amount, employer, f"Salary {y}-{m:02d}",
                                 status="completed")
            trf.completed_at = ts
            b.add_tx(acc, ts, "transfer_in", f"Salary - {employer}", "income", amount, transfer=trf)


def _make_premium_fees(b: _Builder, history_days: int) -> None:
    start = b.now - timedelta(days=history_days)
    for cust in b.customers:
        if cust.plan != "premium":
            continue
        acc = next(a for a in b.accounts if a.customer_id == cust.id and a.account_type == "current")
        day = start.date().replace(day=1)
        while day <= b.reference_date:
            ts = datetime.combine(day, time(3, 0))
            if start <= ts < b.now:
                b.add_tx(acc, ts, "fee", "Premium plan monthly fee", "fees", -FEES["premium_monthly_cents"])
            day = (day.replace(day=28) + timedelta(days=4)).replace(day=1)


def _core_events(b: _Builder, n_events: int, history_days: int) -> list[_Event]:
    start = b.now - timedelta(days=history_days)
    current = [a for a in b.accounts if a.account_type == "current"]
    cust_by_id = {c.id: c for c in b.customers}
    activity = [b.rng.gammavariate(2.0, 1.0) for _ in current]  # some customers are busier
    kinds = ["card_payment", "atm_withdrawal", "transfer_out", "refund"]
    kind_weights = [0.80, 0.09, 0.08, 0.03]
    events = []
    for _ in range(n_events):
        acc = b.rng.choices(current, weights=activity)[0]
        events.append(
            _Event(
                ts=b.rand_ts(start, b.now),
                kind=b.rng.choices(kinds, weights=kind_weights)[0],
                account=acc,
                customer=cust_by_id[acc.customer_id],
            )
        )
    events.sort(key=lambda e: e.ts)
    return events


def _materialise_events(b: _Builder, events: list[_Event]) -> None:
    """Turn events into transactions, applying the Bank X fee rules in time order."""
    cards_by_acc: dict[str, list[Card]] = {}
    for card in b.cards:
        cards_by_acc.setdefault(card.account_id, []).append(card)
    atm_used: dict[tuple[str, tuple[int, int]], int] = {}
    recent = b.now - timedelta(days=2)

    for ev in events:
        acc, plan, ts = ev.account, ev.customer.plan, ev.ts
        usable = [c for c in cards_by_acc[acc.id] if _card_usable(c, ts)]
        physical = [c for c in usable if c.card_type == "physical"]

        if ev.kind == "card_payment" and usable:
            name, category, typical, fx = b.rng.choices(MERCHANTS, weights=MERCHANT_WEIGHTS)[0]
            card = b.rng.choice(usable)
            eur = b.rand_amount(typical)
            status = "pending" if ts >= recent and b.rng.random() < 0.7 else "completed"
            if status == "completed" and b.rng.random() < 0.01:
                status = "reverted"
            orig_ccy, orig_amt = "EUR", -eur
            if fx:
                orig_ccy, orig_amt = fx, -int(round(eur / FX_TO_EUR[fx]))
            b.add_tx(acc, ts, "card_payment", name, category, -eur, status, card=card,
                     original_currency=orig_ccy, original_amount_cents=orig_amt)
            rate = FEES["fx_fee_rate"][plan]
            if fx and rate > 0 and status in ("completed", "pending"):
                fee = max(1, int(round(eur * rate)))
                b.add_tx(acc, ts + timedelta(seconds=1), "fee", f"Currency exchange fee - {name}", "fees",
                         -fee, status, card=card)

        elif ev.kind == "atm_withdrawal" and physical:
            card = b.rng.choice(physical)
            amount = b.rng.choice([20, 50, 100, 150, 200, 300]) * 100
            b.add_tx(acc, ts, "atm_withdrawal", "ATM withdrawal", "cash", -amount, card=card)
            key = (acc.id, _month_key(ts))
            used_before = atm_used.get(key, 0)
            atm_used[key] = used_before + amount
            allowance = FEES["atm_free_allowance_cents"][plan]
            over = max(0, atm_used[key] - max(allowance, used_before))
            if over > 0:
                fee = max(1, int(round(over * FEES["atm_fee_rate"])))
                b.add_tx(acc, ts + timedelta(seconds=1), "fee", "ATM withdrawal fee (above free allowance)",
                         "fees", -fee, card=card)

        elif ev.kind == "transfer_out":
            scheme = b.rng.choices(["sepa", "instant", "international"], weights=[0.7, 0.2, 0.1])[0]
            amount = b.rand_amount(250)
            trf = _make_transfer(b, acc, ts, "outgoing", scheme, amount, b.fake.name(),
                                 b.rng.choice(["Rent", "Dinner", "Loan repayment", "Gift", "Invoice"]))
            b.add_tx(acc, ts, "transfer_out", f"Transfer to {trf.counterparty_name}", "transfers", -amount,
                     "pending" if trf.status == "pending" else "completed", transfer=trf)
            if scheme == "international":
                b.add_tx(acc, ts + timedelta(seconds=1), "fee", "International transfer fee", "fees",
                         -FEES["international_transfer_cents"], transfer=trf)

        elif ev.kind == "refund" and usable:
            name, category, typical, _ = b.rng.choice(MERCHANTS)
            b.add_tx(acc, ts, "refund", f"Refund - {name}", category, b.rand_amount(typical * 0.6),
                     card=b.rng.choice(usable))


def _plant_duplicates(b: _Builder, n: int) -> list[DuplicateCharge]:
    """Same card, merchant and amount charged twice within two minutes."""
    cutoff = b.now - timedelta(days=2)
    candidates = [
        t for t in b.transactions
        if t.type == "card_payment" and t.status == "completed" and t.original_currency == "EUR"
        and t.created_at < cutoff
    ]
    acc_owner = {a.id: a.customer_id for a in b.accounts}
    seen_customers: set[str] = set()
    planted: list[DuplicateCharge] = []
    for tx in b.rng.sample(candidates, len(candidates)):
        cust = acc_owner[tx.account_id]
        if cust in seen_customers:
            continue
        seen_customers.add(cust)
        acc = next(a for a in b.accounts if a.id == tx.account_id)
        card = next(c for c in b.cards if c.id == tx.card_id)
        dup = b.add_tx(acc, tx.created_at + timedelta(seconds=b.rng.randint(5, 120)), "card_payment",
                       tx.description, tx.category, tx.amount_cents, "completed", card=card)
        planted.append(DuplicateCharge(customer_id=cust, card_id=card.id, original_tx_id=tx.id,
                                       duplicate_tx_id=dup.id, merchant=tx.description,
                                       amount_eur=-tx.amount_cents / 100))
        if len(planted) == n:
            break
    return planted


def _plant_transfers(b: _Builder, n_on_time: int, n_overdue: int, n_failed: int) -> tuple[list[str], list[str], list[str]]:
    current = [a for a in b.accounts if a.account_type == "current"]
    chosen = b.rng.sample(current, n_on_time + n_overdue + n_failed)
    on_time, overdue, failed = [], [], []

    for acc in chosen[:n_on_time]:  # international, sent a few hours ago -> still within the delay
        ts = b.now - timedelta(hours=b.rng.randint(1, 20))
        amount = b.rand_amount(400)
        trf = _make_transfer(b, acc, ts, "outgoing", "international", amount, b.fake.name(), "Invoice",
                             status="pending")
        b.add_tx(acc, ts, "transfer_out", f"Transfer to {trf.counterparty_name}", "transfers", -amount,
                 "pending", transfer=trf)
        b.add_tx(acc, ts + timedelta(seconds=1), "fee", "International transfer fee", "fees",
                 -FEES["international_transfer_cents"], transfer=trf)
        on_time.append(trf.id)

    for acc in chosen[n_on_time:n_on_time + n_overdue]:  # expected date already passed
        ts = b.now - timedelta(days=b.rng.randint(6, 12), hours=b.rng.randint(0, 8))
        scheme = b.rng.choice(["sepa", "international"])
        amount = b.rand_amount(400)
        trf = _make_transfer(b, acc, ts, "outgoing", scheme, amount, b.fake.name(), "Rent", status="pending")
        b.add_tx(acc, ts, "transfer_out", f"Transfer to {trf.counterparty_name}", "transfers", -amount,
                 "pending", transfer=trf)
        if scheme == "international":
            b.add_tx(acc, ts + timedelta(seconds=1), "fee", "International transfer fee", "fees",
                     -FEES["international_transfer_cents"], transfer=trf)
        overdue.append(trf.id)

    for acc in chosen[n_on_time + n_overdue:]:  # failed; money returned to the account
        ts = b.now - timedelta(days=b.rng.randint(1, 20))
        amount = b.rand_amount(300)
        trf = _make_transfer(b, acc, ts, "outgoing", "sepa", amount, b.fake.name(), "Payment",
                             status="failed", failure_reason=b.rng.choice(TRANSFER_FAILURE_REASONS))
        b.add_tx(acc, ts, "transfer_out", f"Transfer to {trf.counterparty_name}", "transfers", -amount,
                 "reverted", transfer=trf)
        failed.append(trf.id)

    return on_time, overdue, failed


def _plant_blocked_card_activity(b: _Builder) -> None:
    """Replacement fee + 1-2 declined attempts after each block."""
    for card in b.cards:
        if card.status != "blocked" or card.blocked_at is None:
            continue
        acc = next(a for a in b.accounts if a.id == card.account_id)
        plan = _plan_of(b, acc)
        fee = FEES["card_replacement_cents"][plan]
        if card.blocked_reason in ("lost", "stolen") and fee > 0:
            b.add_tx(acc, card.blocked_at + timedelta(hours=1), "fee", "Card replacement fee", "fees", -fee,
                     card=card)
        for _ in range(b.rng.randint(1, 2)):
            name, category, typical, _ = b.rng.choice([m for m in MERCHANTS if m[3] is None])
            ts = b.rand_ts(card.blocked_at + timedelta(hours=2), b.now)
            b.add_tx(acc, ts, "card_payment", name, category, -b.rand_amount(typical), "declined", card=card)


def _compute_balances(b: _Builder) -> None:
    by_acc: dict[str, list[Transaction]] = {}
    for tx in b.transactions:
        by_acc.setdefault(tx.account_id, []).append(tx)
    for acc in b.accounts:
        if acc.account_type == "savings":
            acc.balance_cents = acc.available_cents = b.rng.randint(1_000, 30_000) * 100
            continue
        txs = by_acc.get(acc.id, [])
        booked = sum(t.amount_cents for t in txs if t.status == "completed")
        pending_debits = sum(t.amount_cents for t in txs if t.status == "pending" and t.amount_cents < 0)
        opening = b.rng.randint(500, 4000) * 100
        # Keep accounts in credit: raise the opening balance if activity would go negative.
        lowest = opening + booked + pending_debits
        if lowest < 5_000:
            opening += 5_000 - lowest + b.rng.randint(0, 500) * 100
        acc.balance_cents = opening + booked
        acc.available_cents = acc.balance_cents + pending_debits


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def seed_database(engine: Engine, seed: int | None = None) -> SeedSummary:
    """(Re)create all tables and fill them with deterministic synthetic data."""
    settings = get_settings()
    seed = settings.seed if seed is None else seed
    cfg = settings.synthetic_bank
    b = _Builder(seed=seed, reference_date=settings.reference_date)

    _make_customers(b, cfg.n_customers)
    _make_accounts_and_cards(b)
    blocked, expired = _plant_card_statuses(b, n_blocked=6, n_expired=6)
    _make_salaries(b, cfg.history_days)
    _make_premium_fees(b, cfg.history_days)

    # Core activity: ~7% of core events also create a fee row, and the fixed rows
    # (salaries, plan fees, planted cases) are counted, so the total lands near the target.
    fixed = len(b.transactions) + 60
    n_core = max(0, round((cfg.n_transactions_target - fixed) / 1.07))
    _materialise_events(b, _core_events(b, n_core, cfg.history_days))

    duplicates = _plant_duplicates(b, n=15)
    on_time, overdue, failed = _plant_transfers(b, n_on_time=6, n_overdue=6, n_failed=5)
    _plant_blocked_card_activity(b)
    _compute_balances(b)

    # IDs were assigned in creation order; renumber transactions chronologically
    # so TX ids read naturally in statements.
    b.transactions.sort(key=lambda t: (t.created_at, t.id))
    id_map = {t.id: f"TX-{i + 1:06d}" for i, t in enumerate(b.transactions)}
    for t in b.transactions:
        t.id = id_map[t.id]
    for d in duplicates:
        d.original_tx_id, d.duplicate_tx_id = id_map[d.original_tx_id], id_map[d.duplicate_tx_id]

    init_db(engine, drop=True)
    factory = make_session_factory(engine)
    with session_scope(factory) as s:
        s.add_all(b.customers)
        s.add_all(b.accounts)
        s.add_all(b.cards)
        s.add_all(b.transfers)
        s.flush()
        s.add_all(b.transactions)

    with session_scope(factory) as s:
        counts = {
            model.__tablename__: s.scalar(select(func.count()).select_from(model))
            for model in (Customer, Account, Card, Transfer, Transaction)
        }
        by_type = dict(s.execute(select(Transaction.type, func.count()).group_by(Transaction.type)).all())
        by_status = dict(s.execute(select(Transaction.status, func.count()).group_by(Transaction.status)).all())

    card_owner = {c.id: next(a.customer_id for a in b.accounts if a.id == c.account_id) for c in b.cards}
    trf_owner = {t.id: next(a.customer_id for a in b.accounts if a.id == t.account_id) for t in b.transfers}
    planted_customers = (
        {d.customer_id for d in duplicates}
        | {trf_owner[t] for t in on_time + overdue + failed}
        | {card_owner[c] for c in blocked + expired}
    )
    demo_customers = {
        "duplicate_charge": duplicates[0].customer_id,
        "overdue_transfer": trf_owner[overdue[0]],
        "blocked_card": card_owner[blocked[0]],
        "expired_card": card_owner[expired[0]],
        "no_planted_issue": next(c.id for c in b.customers if c.id not in planted_customers),
    }

    return SeedSummary(
        seed=seed,
        reference_date=settings.reference_date,
        counts=counts,
        transactions_by_type=by_type,
        transactions_by_status=by_status,
        planted=PlantedCases(
            duplicate_charges=duplicates,
            pending_transfers_on_time=on_time,
            pending_transfers_overdue=overdue,
            failed_transfers=failed,
            blocked_cards=blocked,
            expired_cards=expired,
        ),
        demo_customers=demo_customers,
    )


def main() -> None:
    settings = get_settings()
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    summary = seed_database(get_engine(settings.database_url))
    print(summary.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
