"""Runs the migrations on DATABASE_URL, all in one transaction."""

from alembic import context
from app.db.engine import get_engine
from sqlalchemy import text

MIGRATION_LOCK = 21_000_001  # two `make dev` at the same time wait for each other

if context.is_offline_mode():
    raise SystemExit("offline mode is not supported: run the migrations on a database")

with get_engine().connect() as connection:
    context.configure(connection=connection)
    with context.begin_transaction():
        connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
        context.run_migrations()
