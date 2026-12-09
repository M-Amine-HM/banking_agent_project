"""SQLAlchemy 2.0 models and session helpers for the synthetic Bank X database.

SQLite by default; set `DATABASE_URL` to switch to PostgreSQL without code changes.
Money is stored as integer cents (`*_cents`) to avoid floating-point errors.
Debits are negative, credits positive.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime

from sqlalchemy import (
    Date,
    DateTime,
    Engine,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
    create_engine,
    event,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)


class Base(DeclarativeBase):
    pass


class Customer(Base):
    __tablename__ = "customers"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. CUST-0001
    first_name: Mapped[str] = mapped_column(String(64))
    last_name: Mapped[str] = mapped_column(String(64))
    email: Mapped[str] = mapped_column(String(128), unique=True)
    phone: Mapped[str] = mapped_column(String(32))
    city: Mapped[str] = mapped_column(String(64))
    date_of_birth: Mapped[date] = mapped_column(Date)
    plan: Mapped[str] = mapped_column(String(16))  # standard | premium
    kyc_status: Mapped[str] = mapped_column(String(16))  # verified | pending
    created_at: Mapped[datetime] = mapped_column(DateTime)

    accounts: Mapped[list[Account]] = relationship(back_populates="customer")

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


class Account(Base):
    __tablename__ = "accounts"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. ACC-00001
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    iban: Mapped[str] = mapped_column(String(34), unique=True)
    account_type: Mapped[str] = mapped_column(String(16))  # current | savings
    currency: Mapped[str] = mapped_column(String(3), default="EUR")
    balance_cents: Mapped[int] = mapped_column(Integer)  # booked (completed) balance
    available_cents: Mapped[int] = mapped_column(Integer)  # balance minus pending debits
    status: Mapped[str] = mapped_column(String(16))  # active | frozen
    opened_at: Mapped[datetime] = mapped_column(DateTime)

    customer: Mapped[Customer] = relationship(back_populates="accounts")
    cards: Mapped[list[Card]] = relationship(back_populates="account")
    transactions: Mapped[list[Transaction]] = relationship(back_populates="account")
    transfers: Mapped[list[Transfer]] = relationship(back_populates="account")


class Card(Base):
    __tablename__ = "cards"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. CARD-00001
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id"), index=True)
    last4: Mapped[str] = mapped_column(String(4))
    brand: Mapped[str] = mapped_column(String(16))  # visa | mastercard
    card_type: Mapped[str] = mapped_column(String(16))  # physical | virtual
    status: Mapped[str] = mapped_column(String(16))  # active | blocked | expired
    expiry_date: Mapped[date] = mapped_column(Date)
    issued_at: Mapped[datetime] = mapped_column(DateTime)
    blocked_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    blocked_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)

    account: Mapped[Account] = relationship(back_populates="cards")


class Transfer(Base):
    __tablename__ = "transfers"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. TRF-00001
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id"), index=True)
    direction: Mapped[str] = mapped_column(String(8))  # outgoing | incoming
    scheme: Mapped[str] = mapped_column(String(16))  # sepa | instant | international
    counterparty_name: Mapped[str] = mapped_column(String(128))
    counterparty_iban: Mapped[str] = mapped_column(String(34))
    amount_cents: Mapped[int] = mapped_column(Integer)  # always positive
    currency: Mapped[str] = mapped_column(String(3))
    reference: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(16))  # completed | pending | failed
    created_at: Mapped[datetime] = mapped_column(DateTime)
    expected_by: Mapped[datetime] = mapped_column(DateTime)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    failure_reason: Mapped[str | None] = mapped_column(String(128), nullable=True)

    account: Mapped[Account] = relationship(back_populates="transfers")


class Transaction(Base):
    __tablename__ = "transactions"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. TX-000001
    account_id: Mapped[str] = mapped_column(ForeignKey("accounts.id"), index=True)
    card_id: Mapped[str | None] = mapped_column(ForeignKey("cards.id"), nullable=True, index=True)
    transfer_id: Mapped[str | None] = mapped_column(ForeignKey("transfers.id"), nullable=True)
    # card_payment | atm_withdrawal | transfer_in | transfer_out | fee | refund
    type: Mapped[str] = mapped_column(String(16))
    description: Mapped[str] = mapped_column(String(128))  # merchant or label
    category: Mapped[str] = mapped_column(String(32))
    amount_cents: Mapped[int] = mapped_column(Integer)  # signed, in EUR
    # Original currency / amount for foreign payments (EUR otherwise).
    original_currency: Mapped[str] = mapped_column(String(3), default="EUR")
    original_amount_cents: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16))  # completed | pending | declined | reverted
    created_at: Mapped[datetime] = mapped_column(DateTime, index=True)

    account: Mapped[Account] = relationship(back_populates="transactions")


# --------------------------------------------------------------------------- #
# Written by the agent (not by the seed generator)
# --------------------------------------------------------------------------- #
class PendingAction(Base):
    """A sensitive action (block a card, refund) prepared by the agent.

    The agent never executes these itself: it stores the request here with status
    `pending`, and only a human reviewer's decision (`app.tools.decide_pending_action`)
    executes it (`executed`) or rejects it (`rejected`).
    """

    __tablename__ = "pending_actions"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. PA-00001
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    tool: Mapped[str] = mapped_column(String(32))  # block_card | request_refund
    args: Mapped[dict] = mapped_column(JSON)  # validated tool input
    summary: Mapped[str] = mapped_column(String(256))  # one line for the reviewer
    status: Mapped[str] = mapped_column(String(16), index=True)  # pending | executed | rejected
    created_at: Mapped[datetime] = mapped_column(DateTime)
    thread_id: Mapped[str | None] = mapped_column(String(64), nullable=True)  # LangGraph thread to resume
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reviewer: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewer_note: Mapped[str | None] = mapped_column(String(512), nullable=True)
    edited: Mapped[bool] = mapped_column(default=False)  # reviewer changed the arguments
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)


class Ticket(Base):
    """A support ticket opened by the agent (no money or card state changes)."""

    __tablename__ = "tickets"

    id: Mapped[str] = mapped_column(String(16), primary_key=True)  # e.g. TKT-00001
    customer_id: Mapped[str] = mapped_column(ForeignKey("customers.id"), index=True)
    flow: Mapped[str | None] = mapped_column(String(32), nullable=True)
    subject: Mapped[str] = mapped_column(String(128))
    description: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(8))  # low | normal | high
    status: Mapped[str] = mapped_column(String(16))  # open
    related_ids: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    thread_id: Mapped[str | None] = mapped_column(String(64), nullable=True)


class AgentTrace(Base):
    """One agent run (one customer message): every node's decision, see app.tracing."""

    __tablename__ = "agent_traces"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # = LangGraph thread id
    customer_id: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(24), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[dict] = mapped_column(JSON)  # the full TraceRecord


class Review(Base):
    """A paused agent run waiting for a human decision (LangGraph interrupt)."""

    __tablename__ = "reviews"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)  # = LangGraph thread id
    customer_id: Mapped[str] = mapped_column(String(16), index=True)
    status: Mapped[str] = mapped_column(String(16), index=True)  # pending | decided
    created_at: Mapped[datetime] = mapped_column(DateTime)
    payload: Mapped[dict] = mapped_column(JSON)  # what the reviewer sees (interrupt value)
    decision: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


# --------------------------------------------------------------------------- #
# Engine / session helpers
# --------------------------------------------------------------------------- #
def get_engine(database_url: str, echo: bool = False) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    engine = create_engine(database_url, echo=echo, connect_args=connect_args)

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_fk(dbapi_conn, _record) -> None:  # SQLite ignores FKs unless asked
            dbapi_conn.execute("PRAGMA foreign_keys=ON")

    return engine


def init_db(engine: Engine, drop: bool = False) -> None:
    """Create all tables (optionally dropping them first)."""
    if drop:
        Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@contextmanager
def session_scope(factory: sessionmaker[Session]) -> Iterator[Session]:
    """Transactional scope: commit on success, roll back on error."""
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
