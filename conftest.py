"""Databases for the tests. `make test` starts a Postgres for them, CI brings its own.

Every test gets a new database with a random name, and only databases made here are ever dropped.
So even a TEST_DATABASE_URL that points to a database in use is safe: nothing in it is changed.
"""

import os
import secrets
import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from sqlalchemy import Engine, create_engine, make_url, text

from pipelines.demo import build_demo

ROOT = Path(__file__).parent
Migrate = Callable[[Engine], None]


@pytest.fixture(scope="session")
def server_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", "")
    if not url:
        pytest.fail("TEST_DATABASE_URL is not set: use `make test`, which starts a Postgres")
    return url


@contextmanager
def _database(server_url: str, template: str = "template0") -> Iterator[Engine]:
    name = f"qts_test_{secrets.token_hex(6)}"
    server = create_engine(server_url, isolation_level="AUTOCOMMIT")
    engine = create_engine(make_url(server_url).set(database=name))
    try:
        with server.connect() as connection:
            connection.execute(text(f"CREATE DATABASE {name} TEMPLATE {template}"))
        yield engine
    finally:
        engine.dispose()
        with server.connect() as connection:
            connection.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        server.dispose()


def _name(engine: Engine) -> str:
    engine.dispose()  # a database with an open connection cannot be copied
    return str(engine.url.database)


@pytest.fixture(scope="session")
def migrate_to() -> Callable[[Engine, str], None]:
    """The same command as in `make dev`, for any revision."""

    def run(engine: Engine, revision: str) -> None:
        url = engine.url.render_as_string(hide_password=False)
        subprocess.run(
            ["alembic", "-c", "db/alembic.ini", "upgrade", revision],  # noqa: S607
            cwd=ROOT,
            env={**os.environ, "DATABASE_URL": url},
            check=True,
            capture_output=True,
        )

    return run


@pytest.fixture(scope="session")
def migrate(migrate_to: Callable[[Engine, str], None]) -> Migrate:
    return lambda engine: migrate_to(engine, "head")


@pytest.fixture(scope="session")
def _migrated(server_url: str, migrate: Migrate) -> Iterator[Engine]:
    with _database(server_url) as engine:
        migrate(engine)
        yield engine


@pytest.fixture(scope="session")
def _with_demo(server_url: str, _migrated: Engine) -> Iterator[Engine]:
    with _database(server_url, _name(_migrated)) as engine:
        build_demo(engine, 42)
        yield engine


@pytest.fixture
def empty_database(server_url: str) -> Iterator[Engine]:
    """Without any table."""
    with _database(server_url) as engine:
        yield engine


@pytest.fixture
def database(server_url: str, _migrated: Engine) -> Iterator[Engine]:
    """With every table and no rows."""
    with _database(server_url, _name(_migrated)) as engine:
        yield engine


@pytest.fixture
def demo_database(server_url: str, _with_demo: Engine) -> Iterator[Engine]:
    """With the demo data of seed 42."""
    with _database(server_url, _name(_with_demo)) as engine:
        yield engine
