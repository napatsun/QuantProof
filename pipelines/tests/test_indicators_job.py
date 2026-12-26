"""`indicators_latest` on a real Postgres. Every price is made up."""

from datetime import UTC, date, datetime, timedelta
from itertools import pairwise

import pytest
from app.db.days import sessions_until
from app.db.indicators import base_days, returns, values
from sqlalchemy import Engine

from pipelines.jobs._runs import one_at_a_time
from pipelines.jobs.cleanup import delete_expired
from pipelines.jobs.indicators import calculate_indicators
from pipelines.tests.test_ingest import query, runs, scalars

TODAY = date(2026, 12, 25)


def test_the_example_of_the_spec() -> None:
    """Spec 06, section 2.1."""
    prices = {
        date(2025, 12, 31): 80.0,
        date(2026, 2, 27): 96.0,
        date(2026, 3, 24): 98.0,
        date(2026, 3, 30): 99.0,
        date(2026, 3, 31): 100.0,
    }
    found = returns(list(prices), list(prices.values()), date(2026, 3, 30))
    assert found == {
        "ret_1d": pytest.approx(0.0101010101),
        "ret_1w": pytest.approx(0.0204081633),
        "ret_1m": pytest.approx(0.0416666667),  # 28 February is a Saturday
        "ret_ytd": pytest.approx(0.25),
    }


@pytest.mark.parametrize(
    ("day", "month_before"),
    [
        (date(2026, 3, 31), date(2026, 2, 28)),
        (date(2028, 3, 30), date(2028, 2, 29)),
        (date(2026, 1, 15), date(2025, 12, 15)),
        (date(2026, 12, 31), date(2026, 11, 30)),
    ],
)
def test_the_same_day_of_the_month_before(day: date, month_before: date) -> None:
    assert base_days(day)["ret_1m"] == month_before


def test_a_base_price_that_is_too_old_is_not_used() -> None:
    day = date(2026, 6, 30)
    wanted = date(2026, 6, 23)
    for age, there in ((0, True), (7, True), (8, False)):
        found = returns([wanted - timedelta(days=age), day], [50, 55], date(2026, 6, 29))
        assert (found["ret_1w"] is not None) is there
        assert found["ret_1d"] is None  # the session before has no price
    new = returns([date(2026, 6, 29), day], [50, 55], date(2026, 6, 29))
    assert new == {"ret_1d": pytest.approx(0.1), "ret_1w": None, "ret_1m": None, "ret_ytd": None}


def test_an_average_needs_three_times_its_days() -> None:
    first = date(2020, 1, 1)
    for count, there in (
        (149, [False] * 3),
        (150, [True, False, False]),
        (300, [True, True, False]),
        (599, [True, True, False]),
        (600, [True] * 3),
    ):
        days = [first + timedelta(days=n) for n in range(count)]
        found = values(days, [100.0 + n % 7 for n in range(count)], [10] * count, None)
        assert [value is not None for value in found[:3]] == there
    assert values([first], [100.0], [None], None) == [None] * 9


def add(engine: Engine, symbol: str, days: list[date], *, kind: str = "equity") -> None:
    coin = kind == "crypto"
    with engine.begin() as connection:
        number = connection.exec_driver_sql(
            "INSERT INTO instruments (symbol, name_en, asset_class, market, currency, calendar, "
            "is_demo) VALUES (%s, 'x', %s, %s, 'USD', %s, %s) RETURNING id",
            (
                symbol,
                kind,
                "CRYPTO" if coin else "DEMO" if symbol == "DEMO" else "US",
                "24/7" if coin else "XNYS",
                symbol == "DEMO",
            ),
        ).scalar_one()
        if kind == "equity" and symbol != "DEMO":
            connection.exec_driver_sql(
                "INSERT INTO universes VALUES ('SP500', 'x', 'x') ON CONFLICT DO NOTHING"
            )
            connection.exec_driver_sql(
                "INSERT INTO universe_members VALUES ('SP500', %s, '2020-01-01')", (number,)
            )
        for place, day in enumerate(days):
            price = 100 + place % 5
            connection.exec_driver_sql(
                "INSERT INTO prices_daily VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'alpaca')",
                (number, day, price, price, price, price, price, None if coin else 1000),
            )
        if symbol == "DEMO":
            connection.exec_driver_sql(
                "INSERT INTO indicators_latest (instrument_id, as_of) VALUES (%s, '2020-01-01')",
                (number,),
            )


SHOWN = "SELECT i.symbol, l.* FROM indicators_latest l JOIN instruments i ON i.id = instrument_id "


def test_who_has_a_row(database: Engine) -> None:
    sessions = [day for day in sessions_until(TODAY) if day >= date(2025, 11, 3)]
    add(database, "ONE", sessions)
    add(database, "GONE", sessions)
    add(database, "SPY", sessions, kind="etf")
    add(database, "DEMO", sessions[-3:])
    add(database, "BTC/USD", [TODAY - timedelta(days=n) for n in range(40, 0, -1)], kind="crypto")
    for _ in range(2):  # a second run changes nothing
        with one_at_a_time(database) as connection:
            report = calculate_indicators(connection, TODAY)
        rows = query(database, SHOWN + "ORDER BY 1")
        assert [row.symbol for row in rows] == ["BTC/USD", "DEMO", "GONE", "ONE", "SPY"]
    assert report.facts[-1] == "rows added, changed or deleted: 0"
    coin, demo, _, one, _ = rows
    assert demo.as_of == date(2020, 1, 1)
    assert demo.ret_1d is None
    assert coin.vol_ratio20 is None  # its volume is not stored
    assert coin.as_of == TODAY - timedelta(days=1)
    assert coin.ret_1d is not None
    assert (one.as_of, one.sources, one.vol_ratio20) == (date(2026, 12, 24), ["alpaca"], 1)
    assert None not in (one.ema50, one.rsi14, one.ret_1d, one.ret_1w, one.ret_1m, one.ret_ytd)
    assert one.ema100 is None
    # The coin must not hide that the market is behind.
    assert report.run.data_through == date(2026, 12, 24)

    with database.begin() as connection:
        connection.exec_driver_sql(
            "UPDATE universe_members SET valid_to = '2026-12-01' WHERE instrument_id = "
            "(SELECT id FROM instruments WHERE symbol = 'GONE')"
        )
    add(database, "NEW", [])
    with one_at_a_time(database) as connection:
        calculate_indicators(connection, TODAY)
    assert "GONE" not in [row.symbol for row in query(database, SHOWN)]
    assert runs(database)[-1] == ("indicators", "calculated", "partial", 4, 3, "NO_PRICE 1")


def test_only_jobs_of_the_demo_that_are_over_are_deleted(database: Engine) -> None:
    now = datetime(2026, 12, 25, 1, 11, tzinfo=UTC)
    rows = {
        "over": ("demo", now),
        "later": ("demo", now + timedelta(seconds=1)),
        "example": ("demo", None),
        "mine": ("owner", now - timedelta(days=99)),
    }
    with database.begin() as connection:
        for name, (scope, end) in rows.items():
            connection.exec_driver_sql(
                "INSERT INTO jobs (kind, scope, status, request, expires_at) "
                "VALUES (%s, %s, 'succeeded', '{}', %s)",
                (name, scope, end),
            )
    for count in (1, 0):
        with one_at_a_time(database) as connection:
            assert delete_expired(connection, now).received == count
    assert scalars(database, "SELECT kind FROM jobs ORDER BY 1") == ["example", "later", "mine"]
    assert runs(database)[-1][:3] == ("cleanup", "local", "succeeded")


def test_sessions_are_in_order() -> None:
    found = sessions_until(TODAY)
    assert found[-1] == date(2026, 12, 24)
    assert all(one < two for one, two in pairwise(found))
