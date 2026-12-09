"""Shared fixtures: a seeded synthetic bank in a temporary SQLite file (never data/bank.db)."""

from __future__ import annotations

import shutil

import pytest

from app.db import get_engine, make_session_factory
from app.seed import SeedSummary, seed_database


@pytest.fixture(scope="session")
def seeded_file(tmp_path_factory) -> tuple[str, SeedSummary]:
    """Seed once per test session; tests work on copies."""
    path = tmp_path_factory.mktemp("bank") / "template.db"
    engine = get_engine(f"sqlite:///{path.as_posix()}")
    summary = seed_database(engine)
    engine.dispose()
    return str(path), summary


@pytest.fixture
def bank(seeded_file, tmp_path):
    """(session_factory, seed summary) on a private copy of the seeded database, so tests
    that block cards or queue refunds do not affect each other."""
    template, summary = seeded_file
    db = tmp_path / "bank.db"
    shutil.copy(template, db)
    engine = get_engine(f"sqlite:///{db.as_posix()}")
    yield make_session_factory(engine), summary
    engine.dispose()
