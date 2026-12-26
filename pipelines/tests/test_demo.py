"""`qts demo build` on a real Postgres (spec 03, section 10)."""

import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from app.db.engine import get_engine
from app.db.indicators import returns
from app.db.market import read_market
from app.db.write import InvalidValueError
from quanttouchstone.provenance import data_hash
from quanttouchstone.synthetic import DemoData, build_demo_data
from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from pipelines import demo
from pipelines.cli import main
from pipelines.demo import DemoError, build_demo
from pipelines.demo._load import TABLES

TABLE_NAMES = [table.name for table in TABLES]
SERIAL = {"corporate_events", "news_items"}  # nothing refers to the ids of these demo rows


def content(engine: Engine, *, ids: bool = True) -> dict[str, set[str]]:
    """Every row of the demo tables as text. Without `ids`, the ones that nothing refers to."""

    def row(name: str) -> str:
        if name == "prices_daily":
            return "t::text"  # as exact as JSON, and much faster for 100,000 rows
        return "to_jsonb(t)::text" if ids or name not in SERIAL else "(to_jsonb(t) - 'id')::text"

    with engine.connect() as connection:
        return {
            name: set(connection.execute(text(f"SELECT {row(name)} FROM {name} t")).scalars())
            for name in TABLE_NAMES
        }


def sizes(data: DemoData) -> dict[str, int]:
    """How many rows each table must have."""
    found = {name: len(getattr(data, name)) for name in TABLE_NAMES if hasattr(data, name)}
    return found | {"indicators_latest": len(data.instruments)}


def runs(engine: Engine) -> list[Any]:
    with engine.connect() as connection:
        query = "SELECT * FROM ingest_runs ORDER BY id"
        return list(connection.execute(text(query)).all())


def execute(engine: Engine, command: str) -> None:
    with engine.begin() as connection:
        connection.exec_driver_sql(command)


def add_real_data(engine: Engine) -> None:
    """Made-up rows that look like the ones of the owner, in every table of the demo."""
    execute(
        engine,
        """
        INSERT INTO instruments (symbol, name_en, asset_class, market, currency, calendar)
            VALUES ('DM01', 'Not a demo', 'equity', 'US', 'USD', 'XNYS');
        INSERT INTO universes VALUES ('SP500', 'x', 'x');
        INSERT INTO universe_members SELECT 'SP500', id, '2020-01-01' FROM instruments
            WHERE NOT is_demo;
        INSERT INTO prices_daily SELECT id, '2026-12-18', 1, 1, 1, 1, 1, 1, 'alpaca'
            FROM instruments WHERE NOT is_demo;
        INSERT INTO fundamentals (instrument_id, as_of, source)
            SELECT id, '2026-09-30', 'sec_edgar' FROM instruments WHERE NOT is_demo;
        INSERT INTO valuations_latest (instrument_id, as_of)
            SELECT id, '2026-12-18' FROM instruments WHERE NOT is_demo;
        INSERT INTO indicators_latest (instrument_id, as_of)
            SELECT id, '2026-12-18' FROM instruments WHERE NOT is_demo;
        INSERT INTO corporate_events (instrument_id, type, event_date, source)
            SELECT id, 'earnings', '2020-01-01', 'finnhub' FROM instruments WHERE NOT is_demo;
        INSERT INTO sentiment_daily (kind, date, score) VALUES ('qts_us', '2026-12-18', 1);
        INSERT INTO news_items (url, title, publisher, published_at, source)
            VALUES ('https://example.com/1', 't', 'p', now(), 'finnhub');
        INSERT INTO ingest_runs (job, provider, status) VALUES ('demo_build', 'x', 'running');
        """,
    )


def without_dm60(seed: int) -> DemoData:
    """A later version of the demo that has one company less."""
    data = build_demo_data(seed)
    tables = {
        field.name: getattr(data, field.name)
        for field in fields(data)
        if "symbol" in getattr(data, field.name)
    }
    return replace(data, **{name: t[t["symbol"] != "DM60"] for name, t in tables.items()})


def test_complete_and_recorded(demo_database: Engine) -> None:
    rows = {name: len(values) for name, values in content(demo_database).items()}
    assert rows == sizes(build_demo_data(42))
    (run,) = runs(demo_database)
    assert (run.is_demo, run.job, run.status) == (True, "demo_build", "succeeded")
    assert run.provider == demo.provider(42)
    assert run.expected == run.received == sum(rows.values())
    assert run.data_through.isoformat() == "2026-12-18"
    assert run.finished_at >= run.started_at


def test_the_columns_of_reports(demo_database: Engine) -> None:
    """One class and nothing preferred, so they follow from the other columns."""
    command = """
        SELECT count(*) FILTER (WHERE class_shares = shares_outstanding
                   AND common_equity = equity AND common_income_ttm = eps_ttm * shares_outstanding),
               count(*), count(accession), count(*) FILTER (WHERE class_market_cap = market_cap)
        FROM fundamentals JOIN valuations_latest USING (instrument_id)
    """
    with demo_database.connect() as connection:
        same, rows, accessions, caps = connection.execute(text(command)).one()
    assert (same, accessions, caps) == (rows, 0, rows)
    assert rows > 0


def test_the_indicators_use_the_formulas_of_the_real_data(demo_database: Engine) -> None:
    prices = build_demo_data(42).prices_daily
    with demo_database.connect() as connection:
        query = "SELECT symbol, t.* FROM indicators_latest t JOIN instruments ON id = instrument_id"
        rows = connection.execute(text(query)).mappings().all()
    assert len(rows) == 65
    for row in rows:
        own = prices[prices["symbol"] == row["symbol"]].sort_values("date")
        days, closes = [day.date() for day in own["date"]], own["close"].tolist()
        assert row["as_of"] == days[-1]
        assert row["sources"] == ["synthetic"]
        expected = returns(days, closes, days[-2])  # no day is missing in the demo
        assert None not in expected.values()
        assert {name: row[name] for name in expected} == expected
        assert None not in (row["ema50"], row["ema100"], row["ema200"], row["rsi14"])
        # These two have no volume.
        assert (row["vol_ratio20"] is None) == (row["symbol"] in ("DMIDX", "DMBOND"))


def test_an_empty_ratio_has_its_reason(demo_database: Engine) -> None:
    query = "SELECT count(*) FROM valuations_latest WHERE pe_ttm IS NULL AND notes = :note"
    with demo_database.connect() as connection:
        note = '{"pe_ttm": {"empty": "EPS_NOT_POSITIVE"}}'
        assert connection.execute(text(query), {"note": note}).scalar_one() == 9


@pytest.mark.parametrize("changed", ["_load.py", "indicators.py"])
def test_a_changed_formula_builds_the_demo_again(
    demo_database: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """The returns are not in the folder of the loader, but they count too."""
    folder = tmp_path / "demo"
    shutil.copytree(Path(demo.__file__).parent, folder)
    formulas = [Path(shutil.copy(path, tmp_path)) for path in demo.FORMULAS]
    assert demo.loader_version(folder, formulas) == demo.LOADER_VERSION
    assert not build_demo(demo_database, 42, if_needed=True).built

    (place,) = tmp_path.rglob(changed)
    place.write_text(place.read_text() + "# another formula\n")
    monkeypatch.setattr(demo, "LOADER_VERSION", demo.loader_version(folder, formulas))
    assert build_demo(demo_database, 42, if_needed=True).built


def test_data_hash_is_the_one_in_memory(demo_database: Engine) -> None:
    prices = build_demo_data(42).prices_daily
    with demo_database.connect() as connection:
        ids = connection.execute(text("SELECT symbol, id FROM instruments")).all()
        assert len(ids) == 65
        for symbol, instrument_id in ids:
            memory = prices[prices["symbol"] == symbol].set_index("date")
            stored = read_market(connection, instrument_id).prices
            hashes = [data_hash({symbol: p}, 0.02, series="") for p in (memory, stored)]
            assert hashes[0] == hashes[1], symbol


def test_second_build(demo_database: Engine) -> None:
    before = content(demo_database)
    assert build_demo(demo_database, 42).built
    assert content(demo_database) == before
    skipped = build_demo(demo_database, 42, if_needed=True)
    assert (skipped.built, skipped.rows) == (False, sum(map(len, before.values())))
    assert content(demo_database) == before
    assert len(runs(demo_database)) == 2  # the skipped one is not a run


def test_seed_42_7_42(demo_database: Engine) -> None:
    add_real_data(demo_database)
    first = content(demo_database, ids=False)
    real = content(demo_database)
    assert build_demo(demo_database, 7, if_needed=True).built
    second = content(demo_database, ids=False)
    assert second["prices_daily"] != first["prices_daily"]
    assert second["instruments"] == first["instruments"]  # with the ids
    assert {n: len(v) - 1 for n, v in second.items()} == sizes(build_demo_data(7))

    assert build_demo(demo_database, 42, if_needed=True).built
    assert content(demo_database, ids=False) == first
    for name in TABLE_NAMES:  # the added row of each table, with its own id
        (row,) = {r for r in real[name] if is_real(name, r)}
        assert row in content(demo_database)[name]
    assert runs(demo_database)[1].status == "running"  # not a demo run, so not touched


def is_real(name: str, row: str) -> bool:
    marks = {
        "instruments": '"market": "US"',
        "universes": "SP500",
        "universe_members": "SP500",
        "prices_daily": "alpaca",
        "fundamentals": "sec_edgar",
        "valuations_latest": '"sources": []',
        "indicators_latest": '"sources": []',
        "corporate_events": "finnhub",
        "sentiment_daily": '"is_demo": false',
        "news_items": "finnhub",
    }
    return marks[name] in row


def test_instrument_leaves_and_returns(demo_database: Engine) -> None:
    before = content(demo_database, ids=False)
    query = text("SELECT id, is_active FROM instruments WHERE symbol = 'DM60'")
    with demo_database.connect() as connection:
        instrument_id, active = connection.execute(query).one()
        assert active

    build_demo(demo_database, 42, make=without_dm60)
    with demo_database.connect() as connection:
        assert connection.execute(query).one() == (instrument_id, False)
        for name in TABLE_NAMES[2:8]:
            left = f"SELECT count(*) FROM {name} WHERE instrument_id = {instrument_id}"
            assert connection.execute(text(left)).scalar_one() == 0, name
    assert not build_demo(demo_database, 42, if_needed=True).built  # and that one is complete

    build_demo(demo_database, 42)
    assert content(demo_database, ids=False) == before  # active again, with the same id


@pytest.mark.parametrize(
    "command",
    [
        "UPDATE ingest_runs SET provider = 'synthetic:other'",
        "UPDATE ingest_runs SET status = 'failed'",
        "DELETE FROM ingest_runs",
        "DELETE FROM prices_daily WHERE date = '2026-12-18'",
        "UPDATE instruments SET is_active = false WHERE symbol = 'DM01'",
        "UPDATE news_items SET is_demo = false WHERE id = (SELECT min(id) FROM news_items)",
    ],
)
def test_if_needed_builds_again(demo_database: Engine, command: str) -> None:
    before = content(demo_database, ids=False)
    execute(demo_database, command)
    if "news_items" in command:
        with pytest.raises(DemoError, match="news_items: a row that is not demo data"):
            build_demo(demo_database, 42, if_needed=True)
        return
    assert build_demo(demo_database, 42, if_needed=True).built
    assert content(demo_database, ids=False) == before


def broken(change: Callable[[DemoData], DemoData]) -> Callable[[int], DemoData]:
    return lambda seed: change(build_demo_data(seed))


def nan_price(data: DemoData) -> DemoData:
    prices = data.prices_daily.copy()
    prices.loc[prices.index[-1], "adj_close"] = float("nan")
    return replace(data, prices_daily=prices)


def bad_score(data: DemoData) -> DemoData:
    """Refused by Postgres near the end."""
    return replace(data, sentiment_daily=data.sentiment_daily.assign(score=101.5))


@pytest.mark.parametrize("start", ["database", "demo_database"])
@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        (nan_price, InvalidValueError, "prices_daily.adj_close: must be a finite number"),
        (bad_score, Exception, "CheckViolation: sentiment_daily: sentiment_daily_score_check"),
    ],
)
def test_failure_halfway_changes_nothing(
    request: pytest.FixtureRequest,
    start: str,
    change: Callable[[DemoData], DemoData],
    error: type[Exception],
    message: str,
) -> None:
    """In an empty database and in one with the demo of another seed."""
    engine = request.getfixturevalue(start)
    before = content(engine)
    with pytest.raises(error):
        build_demo(engine, 7, make=broken(change))
    assert content(engine) == before
    last = runs(engine)[-1]
    assert (last.status, last.error) == ("failed", message)
    assert last.finished_at is not None
    # The failure is not hidden by an older success, and does not hide it either.
    assert build_demo(engine, 7, if_needed=True).built


def test_failure_does_not_undo_an_older_success(demo_database: Engine) -> None:
    with pytest.raises(InvalidValueError):
        build_demo(demo_database, 7, make=broken(nan_price))
    assert not build_demo(demo_database, 42, if_needed=True).built


def test_ctrl_c_and_a_killed_run(database: Engine) -> None:
    def stop(seed: int) -> DemoData:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_demo(database, 42, make=stop)
    execute(
        database,
        "INSERT INTO ingest_runs (is_demo, job, provider, status) "
        "VALUES (true, 'demo_build', 'x', 'running')",
    )
    build_demo(database, 42)
    assert [(run.status, run.error) for run in runs(database)] == [
        ("failed", "KeyboardInterrupt"),
        ("failed", "interrupted"),
        ("succeeded", None),
    ]


def test_two_builds_at_once(database: Engine) -> None:
    """The second waits for the first and then has nothing to do."""
    started, results = threading.Event(), []

    def slow(seed: int) -> DemoData:
        started.set()
        deadline = time.monotonic() + 10
        while waiting() == 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        return build_demo_data(seed)

    def waiting() -> int:
        with database.connect() as connection:
            query = (
                "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND NOT granted "
                "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
            )
            count: int = connection.execute(text(query)).scalar_one()
            return count

    def second() -> None:
        started.wait()
        results.append(build_demo(database, 42, if_needed=True).built)

    thread = threading.Thread(target=second)
    thread.start()
    results.append(build_demo(database, 42, if_needed=True, make=slow).built)
    thread.join()
    assert sorted(results) == [False, True]


def test_real_row_with_a_demo_key_stops_the_build(database: Engine) -> None:
    execute(
        database,
        "INSERT INTO instruments (symbol, name_en, asset_class, market, currency, calendar) "
        "VALUES ('DM01', 'Not a demo', 'equity', 'DEMO', 'USD', '24/5')",
    )
    before = content(database)
    with pytest.raises(DemoError, match="instruments: a row that is not demo data"):
        build_demo(database, 42)
    assert content(database) == before


def test_loader_knows_every_table() -> None:
    names = {field.name for field in fields(DemoData)} - {"high_volatility"}
    assert names | {"indicators_latest"} == set(TABLE_NAMES)


def test_command(
    database: Engine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["demo", "build", "--seed", "42", "--if-needed"]
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert main(command) == 1
    assert "DATABASE_URL is not set" in capsys.readouterr().err

    def use(url: str) -> None:
        get_engine.cache_clear()
        monkeypatch.setenv("DATABASE_URL", url)

    use(database.url.render_as_string(hide_password=False))
    assert main(command) == 0
    assert "demo data built: 104,871 rows up to 2026-12-18" in capsys.readouterr().out
    assert main(command) == 0
    assert "already complete, skipped" in capsys.readouterr().out
    execute(database, "DROP TABLE valuations_latest")
    assert main(["demo", "build"]) == 1
    assert (
        "valuations_latest.instrument_id: there is no such table or column"
        in capsys.readouterr().err
    )
    get_engine().dispose()

    use("postgresql+psycopg://someone:not-shown@127.0.0.1:1/x")
    assert main(command) == 1
    shown = capsys.readouterr().err
    assert "no connection to the database" in shown
    assert "not-shown" not in shown
    get_engine.cache_clear()


def test_errors_do_not_repeat_data() -> None:
    assert demo.describe(TypeError("secret")) == "TypeError"
    wrapped = IntegrityError("SELECT 'secret'", {}, ValueError("secret"))
    assert demo.describe(wrapped) == "IntegrityError"


def test_a_new_table_needs_the_loader(database: Engine) -> None:
    names = ["another", *(field.name for field in fields(DemoData))]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("pipelines.demo._load.fields", lambda _: [pd.Series(name=n) for n in names])
        with pytest.raises(DemoError, match="does not know every table"):
            build_demo(database, 42)
