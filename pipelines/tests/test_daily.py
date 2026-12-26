"""`qts daily` and `qts weekly --scheduled`. Every value is made up, nothing uses the network."""

import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from app.db import sources
from sqlalchemy import Connection, Engine, text

from pipelines.cli import main
from pipelines.jobs import cli
from pipelines.jobs import prices as price_job
from pipelines.jobs._runs import INGEST_LOCK, Run, one_at_a_time, recorded
from pipelines.jobs._sequence import Step, run_steps
from pipelines.jobs.reference import ingest_assets, ingest_reference
from pipelines.providers import usdthb
from pipelines.providers._http import SourceError
from pipelines.schedule import due
from pipelines.tests.fake_alpaca import KEYS, Fake, Stock
from pipelines.tests.test_ingest import HEADER, members, query, runs, scalars
from pipelines.tests.test_official_sources import ecb, fed, treasury

NOW = datetime(2026, 12, 18, 1, 11, tzinfo=UTC)  # 08:11 on a Friday in Bangkok
START = date(2026, 6, 1)
TABLES = ("prices_daily", "rates_daily", "fx_daily", "valuations_latest", "indicators_latest")
EVERY = ["prices", "btc", "rates", "fx", "fx", "valuations", "indicators", "cleanup"]


class Net:
    """The public sources."""

    def __init__(self) -> None:
        self.broken: set[str] = set()

    def __call__(self, url: str) -> bytes:
        if url in self.broken:
            raise SourceError("status 500")
        if url == usdthb.ECB_URL:
            return ecb(("2026-12-17", "1.25", "40"))
        if url == usdthb.FED_URL:
            return fed(("11-DEC-26", "31"))
        return treasury(("2026-12-16", "4")) if "2026" in url else treasury(("2025-01-06", "4"))


@pytest.fixture
def fake() -> Fake:
    names = ("AA", "BB", "SPY", "TLT", "GLD", "SLV")
    stocks = {name: Stock(START, 50 + 10 * n) for n, name in enumerate(names)}
    stocks["BTC/USD"] = Stock(date(2026, 11, 1), 1000)
    return Fake(NOW, stocks)


@pytest.fixture
def net() -> Net:
    return Net()


@pytest.fixture
def ready(
    database: Engine, fake: Fake, net: Net, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Engine:
    file = members(tmp_path / "a.csv", "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,")
    with one_at_a_time(database) as connection:
        ingest_reference(connection, file)
        ingest_assets(connection, cli.REFERENCE / "assets.csv")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@example.invalid/x")
    monkeypatch.setenv("RUN_MODE", "local")
    for name, value in zip(cli.KEYS, KEYS, strict=True):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(cli, "get_engine", lambda: database)
    monkeypatch.setattr(cli, "Alpaca", lambda _: fake.source())
    monkeypatch.setattr(cli, "make_get", lambda: net)
    monkeypatch.setattr(cli, "_now", lambda: fake.now)
    monkeypatch.setattr(cli, "_today", lambda: fake.now.date())
    return database


def content(engine: Engine) -> dict[str, list[Any]]:
    return {table: query(engine, f"SELECT * FROM {table} ORDER BY 1, 2") for table in TABLES}


def last(engine: Engine, count: int = 8) -> list[tuple[Any, ...]]:
    return runs(engine)[-count:]


def test_every_step_in_order_and_again(
    ready: Engine, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["daily"]) == 0
    assert [run[0] for run in last(ready)] == EVERY
    assert {run[2] for run in last(ready)} == {"succeeded"}
    first = content(ready)
    assert all(first.values())
    # What the jobs write is what the timer looks for.
    with ready.begin() as connection:
        connection.exec_driver_sql(
            "UPDATE ingest_runs SET finished_at = %s WHERE job = 'cleanup'", (NOW,)
        )
    with ready.connect() as connection:
        facts = due.read_facts(connection)
    assert set(sources.DAILY) <= facts.keys()
    assert due.daily_done(facts, NOW)
    assert not due.daily_done(facts, NOW + timedelta(days=1))
    capsys.readouterr()

    fake.now += timedelta(hours=4)
    assert main(["daily"]) == 0
    assert content(ready) == first
    shown = capsys.readouterr().out
    assert "no trading day has ended after 2026-12-17" in shown


def test_the_output_has_no_symbol_and_no_price(
    ready: Engine, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.stocks["AA"].missing.add(date(2026, 12, 17))
    main(["daily", "--scheduled"])
    captured = capsys.readouterr()
    shown = captured.out + captured.err
    assert not re.search(r"\b(AA|BB|SPY|TLT|GLD|SLV|BTC/USD)\b|\d\.\d", shown)
    assert not any(key in shown for key in KEYS)


def test_after_three_days_without_a_run(ready: Engine, fake: Fake) -> None:
    fake.now = NOW - timedelta(days=4)
    main(["daily"])
    fake.now = NOW
    assert main(["daily"]) == 0
    late = content(ready)
    with ready.begin() as connection:
        connection.exec_driver_sql("TRUNCATE prices_daily, indicators_latest, valuations_latest")
    assert main(["daily"]) == 0
    assert content(ready) == late
    days = scalars(
        ready,
        "SELECT DISTINCT date::text FROM prices_daily JOIN instruments i ON i.id = instrument_id "
        "WHERE i.market = 'US' ORDER BY 1 DESC LIMIT 4",
    )
    assert days == ["2026-12-17", "2026-12-16", "2026-12-15", "2026-12-14"]


def test_a_day_without_trading_is_a_success(
    ready: Engine, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.now = datetime(2026, 12, 25, 1, 11, tzinfo=UTC)
    assert main(["daily"]) == 0
    fake.now = datetime(2026, 12, 26, 1, 11, tzinfo=UTC)  # after Christmas
    capsys.readouterr()
    assert main(["daily"]) == 0
    assert "no trading day has ended after 2026-12-24" in capsys.readouterr().out
    assert last(ready)[0][:3] == ("prices", "alpaca", "succeeded")


@pytest.mark.parametrize(
    ("broken", "failed"),
    [
        (usdthb.ECB_URL, ("fx", "ecb")),
        (usdthb.FED_URL, ("fx", "fed")),
        ("/v1beta3/crypto", ("btc", "alpaca")),
    ],
)
def test_one_source_fails(
    ready: Engine, fake: Fake, net: Net, broken: str, failed: tuple[str, str]
) -> None:
    net.broken.add(broken)
    fake.broken[broken] = 500
    assert main(["daily"]) == 1
    assert {run[:2] for run in last(ready) if run[2] == "failed"} == {failed}
    assert len(last(ready)) == 8


def test_a_part_of_the_symbols_is_exit_code_3(ready: Engine, fake: Fake) -> None:
    assert main(["daily"]) == 0
    fake.now += timedelta(days=3)
    fake.stocks["AA"].last = fake.stocks["BB"].last = date(2026, 12, 17)
    assert main(["daily"]) == 3
    assert last(ready)[0][2] == "partial"


def test_a_mistake_in_one_step(ready: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    def wrong(*_: Any) -> Run:
        raise ZeroDivisionError("secret 1.23")

    monkeypatch.setattr(cli, "ingest_btc", wrong)
    assert main(["daily"]) == 1
    assert [run[0] for run in last(ready, 5)] == EVERY[3:]


def test_the_lock(ready: Engine, capsys: pytest.CaptureFixture[str]) -> None:
    before = runs(ready)
    with one_at_a_time(ready):
        assert main(["daily"]) == 1
    assert "another ingest is running" in capsys.readouterr().err
    assert runs(ready) == before


# --- keys


def test_without_keys(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in cli.KEYS:
        monkeypatch.delenv(name)
    assert main(["daily"]) == 0  # the owner started it and has no key
    assert capsys.readouterr().out.count("SKIPPED") == 4
    assert [run[0] for run in last(ready, 4)] == ["rates", "fx", "fx", "cleanup"]

    assert main(["daily", "--scheduled"]) == 1
    problem = "ALPACA_API_KEY_ID or ALPACA_API_SECRET_KEY is empty"
    first, second, *_ = last(ready)
    assert first == ("prices", "alpaca", "failed", None, 0, problem)
    assert second == ("btc", "alpaca", "failed", None, 0, problem)

    monkeypatch.setenv(cli.KEYS[0], "only-one")
    assert main(["daily"]) == 1


def test_only_on_the_computer_of_the_owner(ready: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    before = runs(ready)
    monkeypatch.setenv("RUN_MODE", "hosted")
    assert main(["daily"]) == 1
    assert runs(ready) == before


# --- time limits


def _write(connection: Connection, code: str) -> None:
    connection.execute(text("INSERT INTO universes VALUES (:code, 'x', 'x')"), {"code": code})


def _in_the_server(connection: Connection) -> None:
    connection.execute(text("SELECT pg_sleep(30)"))


def _in_python(_: Connection) -> None:
    time.sleep(30)


@pytest.mark.parametrize("hang", [_in_the_server, _in_python])
def test_a_step_that_takes_too_long(database: Engine, hang: Callable[[Connection], None]) -> None:
    """It is rolled back, the lock is given back, and the next step works."""
    lines: list[str] = []
    sessions = []

    def session(connection: Connection) -> None:
        sessions.append(connection.execute(text("SELECT pg_backend_pid()")).scalar_one())
        held = connection.execute(
            text("SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND objid = :key"),
            {"key": INGEST_LOCK},
        ).scalars()
        assert list(held) == [sessions[-1]]  # one lock, and it is ours

    def slow(connection: Connection) -> int:
        session(connection)

        def work() -> Run:
            with recorded(connection, "slow", "x") as run:
                _write(connection, "SLOW")
                hang(connection)
            return run

        return cli._step("slow", work)

    def good(connection: Connection) -> int:
        session(connection)
        with recorded(connection, "good", "x"):
            _write(connection, "GOOD")
        return 0

    begin = time.monotonic()
    steps = [Step("slow", slow, 0.3 / 60, ". Do it yourself"), Step("good", good, 1)]
    assert run_steps(database, steps, lines.append) == [1, 0]
    assert time.monotonic() - begin < 10
    assert sessions[0] != sessions[1]
    assert scalars(database, "SELECT code FROM universes") == ["GOOD"]
    slow_run, good_run = runs(database)
    assert slow_run[2] == "failed"
    assert slow_run[5].startswith("timeout after")
    assert slow_run[5].endswith(". Do it yourself")
    assert good_run[2] == "succeeded"
    with one_at_a_time(database):  # nobody has the lock now
        pass


def test_the_advice_after_a_timeout_of_the_prices(
    ready: Engine, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["daily"])
    before = content(ready)
    limited = Step

    def quick(name: str, work: Any, minutes: float, advice: str = "") -> Step:
        return limited(name, work, 0.3 / 60 if name == "prices" else minutes, advice)

    monkeypatch.setattr(cli, "Step", quick)
    monkeypatch.setattr(price_job._Prices, "work", lambda _: time.sleep(30))
    capsys.readouterr()
    assert main(["daily"]) == 1
    assert "Run `qts ingest prices` yourself" in capsys.readouterr().out
    assert content(ready) == before
    assert [run[2] for run in last(ready)] == ["failed", *["succeeded"] * 7]


def test_the_limits_are_those_of_the_spec(monkeypatch: pytest.MonkeyPatch) -> None:
    found = {}

    def keep(name: str, steps: list[Step]) -> int:
        found[name] = sum(step.minutes for step in steps)
        return 0

    monkeypatch.setattr(cli, "_run_all", keep)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    main(["daily"])
    main(["weekly"])
    assert found == {"daily": 30, "weekly": 90}


def test_the_old_prices_can_be_read_during_a_run(
    ready: Engine, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    main(["daily"])
    before = content(ready)
    seen = []
    finish = price_job._Prices._finish

    def look(self: Any, targets: Any) -> None:
        finish(self, targets)  # everything is written, and not saved yet
        with ready.connect() as reader:
            reader.exec_driver_sql("SET statement_timeout = '2s'")
            seen.append(list(reader.exec_driver_sql("SELECT * FROM prices_daily ORDER BY 1, 2")))

    monkeypatch.setattr(price_job._Prices, "_finish", look)
    fake.now += timedelta(days=4)
    assert main(["daily"]) == 0
    assert seen == [before["prices_daily"]]
    assert len(content(ready)["prices_daily"]) > len(seen[0])


# --- weekly


def test_the_timer_shows_no_symbol_of_the_files(
    ready: Engine,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cli, "REFERENCE", tmp_path)
    monkeypatch.delenv("SEC_CONTACT_EMAIL", raising=False)
    for name in ("reference", "approvals"):  # the names of the jobs that the timer looks for
        assert any(source.job == name and source.provider == "manual" for source in sources.WEEKLY)
    (tmp_path / "sp500.csv").write_text(f"{HEADER}\nZZZ,,Energy,2020-01-01,,x,2026-12-22\n")
    assert main(["weekly"]) == 1
    assert "ZZZ" in capsys.readouterr().out
    assert main(["weekly", "--scheduled"]) == 1
    shown = capsys.readouterr().out
    assert "ZZZ" not in shown
    assert "reference: FAILED: a file in data/reference is not correct" in shown
    assert shown.splitlines()[-1] == "share counts that wait for your approval: 0"
