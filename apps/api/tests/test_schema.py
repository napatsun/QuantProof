"""The schema of the migrations (spec 04; 12, section 5)."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError

SPEC = Path(__file__).resolve().parents[3] / "docs/specs/04-database.md"

CATALOG = {
    "columns": """
        SELECT c.relname, a.attnum, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,
               pg_get_expr(d.adbin, d.adrelid), a.attidentity, a.attgenerated
        FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
        LEFT JOIN pg_attrdef d ON (d.adrelid, d.adnum) = (a.attrelid, a.attnum)
        WHERE c.relkind = 'r' AND a.attnum > 0 AND c.relnamespace = 'public'::regnamespace""",
    "constraints": """
        SELECT conrelid::regclass::text, conname, pg_get_constraintdef(oid), convalidated
        FROM pg_constraint WHERE connamespace = 'public'::regnamespace""",
    "indexes": "SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = 'public'",
    "triggers": """
        SELECT tgrelid::regclass::text, pg_get_triggerdef(oid), tgenabled::text
        FROM pg_trigger WHERE NOT tgisinternal""",
    "functions": """
        SELECT proname, pg_get_functiondef(oid) FROM pg_proc
        WHERE pronamespace = 'public'::regnamespace""",
    "others": """
        SELECT relname, relkind::text FROM pg_class
        WHERE relnamespace = 'public'::regnamespace AND relkind NOT IN ('r', 'i')""",
}


def schema(engine: Engine) -> dict[str, set[tuple[Any, ...]]]:
    """Everything that Postgres knows about it, without the table of Alembic itself."""
    with engine.connect() as connection:
        return {
            part: {
                tuple(row) for row in connection.execute(text(query)) if row[0] != "alembic_version"
            }
            for part, query in CATALOG.items()
        }


def spec_sql() -> str:
    return "\n".join(re.findall(r"```sql\n(.*?)```", SPEC.read_text(encoding="utf-8"), re.DOTALL))


def test_migrations_make_the_schema_of_spec_04(empty_database: Engine, database: Engine) -> None:
    with empty_database.begin() as connection:
        connection.exec_driver_sql(spec_sql(), execution_options={"no_parameters": True})
    expected, actual = schema(empty_database), schema(database)
    assert len({row[0] for row in expected["columns"]}) == spec_sql().count("CREATE TABLE") == 35
    assert len(expected["triggers"]) == 4
    for part in CATALOG:
        assert actual[part] == expected[part], part


def test_second_run_changes_nothing(
    demo_database: Engine, migrate: Callable[[Engine], None]
) -> None:
    def rows() -> int:
        with demo_database.connect() as connection:
            count: int = connection.execute(text("SELECT count(*) FROM prices_daily")).scalar_one()
            return count

    before = schema(demo_database), rows()
    migrate(demo_database)
    assert (schema(demo_database), rows()) == before


def test_an_older_database_keeps_its_rows(
    empty_database: Engine, migrate_to: Callable[[Engine, str], None]
) -> None:
    """Demo rows and rows of the owner that were made before 0002."""
    migrate_to(empty_database, "0001")
    with empty_database.begin() as connection:
        connection.exec_driver_sql(
            """
            INSERT INTO instruments (symbol, name_en, asset_class, market, currency, calendar,
                                     is_demo)
                VALUES ('TW', 'x', 'equity', 'US', 'USD', 'XNYS', false),
                       ('DM01', 'x', 'equity', 'DEMO', 'USD', '24/5', true);
            INSERT INTO fundamentals (instrument_id, as_of, shares_outstanding, roe, source)
                SELECT id, '2026-09-30', 5, 0.1, CASE WHEN is_demo THEN 'synthetic' ELSE 'x' END
                FROM instruments;
            INSERT INTO valuations_latest (instrument_id, as_of, market_cap)
                SELECT id, '2026-09-30', 7 FROM instruments;
            """
        )
        tables = ("fundamentals", "valuations_latest")
        before = {
            name: connection.exec_driver_sql(f"SELECT * FROM {name} ORDER BY 1").all()
            for name in tables
        }
    migrate_to(empty_database, "head")
    with empty_database.connect() as connection:
        for name in tables:
            rows = connection.exec_driver_sql(f"SELECT * FROM {name} ORDER BY 1").all()
            assert [tuple(row)[: len(before[name][0])] for row in rows] == before[name]
            assert [row.notes for row in rows] == [{}, {}]


@pytest.fixture
def signal(database: Engine) -> Engine:
    """One row in `trials` and one in `forward_signals`."""
    with database.begin() as connection:
        connection.exec_driver_sql(
            """
            WITH family AS (
                INSERT INTO strategy_families (name, hypothesis) VALUES ('f', 'h') RETURNING id
            ), run AS (
                INSERT INTO backtest_runs (family_id, strategy, instrument_ids, params, config,
                                           seed, code_version, data_hash, metrics)
                SELECT id, 'buy_hold', '{1}', '{}', '{}', 42, 'c', 'd', '{}' FROM family
                RETURNING id, family_id
            ), trial AS (
                INSERT INTO trials (family_id, run_id, config, config_hash, data_hash,
                                    code_version, n_obs)
                SELECT family_id, id, '{}', 'h', 'd', 'c', 10 FROM run
            ), track AS (
                INSERT INTO forward_tracks (run_id) SELECT id FROM run RETURNING run_id
            )
            INSERT INTO forward_signals (run_id, signal_date, target_weights, code_version,
                                         data_hash)
            SELECT run_id, '2026-01-05', '{}', 'c', 'd' FROM track
            """
        )
    return database


@pytest.mark.parametrize("table", ["trials", "forward_signals"])
@pytest.mark.parametrize(
    "command",
    [
        "UPDATE {} SET code_version = 'x'",
        "DELETE FROM {}",
        "TRUNCATE {}",
        "TRUNCATE {} CASCADE",
        "TRUNCATE strategy_families CASCADE",
    ],
)
def test_trials_and_forward_signals_are_append_only(
    signal: Engine, table: str, command: str
) -> None:
    with pytest.raises(DBAPIError, match="is append-only"), signal.begin() as connection:
        connection.exec_driver_sql(command.format(table))
    with signal.connect() as connection:
        assert _count(connection, table) == 1


@pytest.mark.parametrize("table", ["strategy_families", "backtest_runs"])
def test_what_a_trial_refers_to_stays(signal: Engine, table: str) -> None:
    with pytest.raises(DBAPIError, match="foreign key"), signal.begin() as connection:
        connection.exec_driver_sql(f"DELETE FROM {table}")


def test_rates_can_be_zero_or_negative(database: Engine) -> None:
    with database.begin() as connection:
        connection.exec_driver_sql(
            "INSERT INTO rates_daily VALUES ('UST13W', '2026-01-05', 0, 'us_treasury'), "
            "('UST13W', '2026-01-06', -0.005, 'us_treasury')"
        )
        values = connection.exec_driver_sql("SELECT value FROM rates_daily ORDER BY date")
        assert values.scalars().all() == [0, -0.005]


def _count(connection: Connection, table: str) -> int:
    count: int = connection.exec_driver_sql(f"SELECT count(*) FROM {table}").scalar_one()
    return count
