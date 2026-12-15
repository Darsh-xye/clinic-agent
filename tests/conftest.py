"""Shared test fixtures.

Database tests need Postgres with the schema and seed data loaded
(`docker compose up -d`). If it can't be reached they are skipped, not failed.
"""

from collections.abc import AsyncIterator

import psycopg
import pytest

from clinic_agent.config import get_settings
from clinic_agent.db import Database

DB_URL = get_settings().database_url


@pytest.fixture(scope="session")
def postgres_url() -> str:
    """Checks once per test run that Postgres is up; skips every db test if not."""
    try:
        psycopg.connect(DB_URL, connect_timeout=3).close()
    except psycopg.OperationalError as exc:
        pytest.skip(f"Postgres not reachable (run `docker compose up -d`): {exc}")
    return DB_URL


@pytest.fixture
async def db(postgres_url: str) -> AsyncIterator[Database]:
    """The app's Database class, against the seeded database. Read-only use."""
    async with Database(postgres_url, max_size=2) as database:
        yield database


@pytest.fixture
async def conn(postgres_url: str) -> AsyncIterator[psycopg.AsyncConnection]:
    """A raw connection inside a transaction that is always rolled back,
    so tests can write freely without changing the seed data."""
    async with await psycopg.AsyncConnection.connect(postgres_url) as connection:
        async with connection.transaction(force_rollback=True):
            yield connection
