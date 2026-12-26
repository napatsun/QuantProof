"""What the routes say about the data: values, reasons, sources, day and freshness."""

import json
from datetime import date, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import pytest
from app.auth.access import current_time
from app.db import days
from app.db.days import is_stale, last_finished_day, last_morning, last_session
from app.db.read import FILTERS, Reader, check_tables
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text
from sqlalchemy.exc import DBAPIError

from apps.api.tests.conftest import BANGKOK, NOW

V1 = "/api/v1"
DEBT = {"code": "DEBT_MAY_BE_INCOMPLETE", "args": {}}


def get(client: TestClient, path: str) -> dict[str, Any]:
    answer = client.get(V1 + path)
    assert answer.status_code == 200, answer.text
    body: dict[str, Any] = json.loads(answer.text, parse_constant=pytest.fail)  # NaN, Infinity
    return body


def instrument(client: TestClient, symbol: str, more: str = "") -> dict[str, Any]:
    (found, *_) = get(client, f"/instruments/search?q={symbol}")["data"]["items"]
    return get(client, f"/instruments/{found['id']}{more}")


def at(client: TestClient, now: datetime) -> None:
    client.app.dependency_overrides[current_time] = lambda: now  # type: ignore[attr-defined]


def run(engine: Engine, command: str) -> None:
    with engine.begin() as connection:
        connection.exec_driver_sql(command)


# --- heatmap


def test_heatmap_uses_the_returns_of_the_spec(owner: TestClient) -> None:
    """The example of spec 06, section 2.1, times 1,234.5, through the job and the API."""
    expected = {"1d": 0.0101010101, "1w": 0.0204081633, "1m": 0.0416666667, "ytd": 0.25}
    for period, change in expected.items():
        body = get(owner, f"/markets/heatmap?period={period}")
        first, second = body["data"]["items"]
        assert (first["symbol"], first["price"], first["class_market_cap"]) == (
            "ZQA",
            123450.0,
            777007704.0,
        )
        assert first["change"] == pytest.approx(change)
        assert first["notes"] == {}
        assert second["symbol"] == "ZQB"  # no price at all, and still in the list
        assert {name: note["empty"] for name, note in second["notes"].items()} == {
            "price": "NO_PRICE",
            "change": "NO_PRICE",
            "class_market_cap": "NO_VALUE",
        }
        assert second["freshness"] == "stale"
        assert body["data"]["counts"] == {
            "members": 2,  # without the one that left the index
            "without_change": 1,
            "without_market_cap": 1,
            "incomplete": 1,
        }
        assert body["meta"] == {
            "sources": ["alpaca", "sec_edgar", "wikipedia"],
            "as_of": "2026-03-31",
            "freshness": "eod",
            "is_demo": False,
            "warnings": [],
        }


def test_heatmap_of_the_demo(demo: TestClient, demo_database: Engine) -> None:
    body = get(demo, "/markets/heatmap")
    assert body["data"]["counts"]["members"] == 60
    assert body["data"]["counts"]["incomplete"] == 0
    assert (body["meta"]["as_of"], body["meta"]["freshness"]) == ("2026-12-18", "simulated")
    with demo_database.connect() as connection:
        query = "SELECT instrument_id, ret_1d FROM indicators_latest"
        stored = {row.instrument_id: row.ret_1d for row in connection.execute(text(query))}
    for item in body["data"]["items"]:
        assert item["change"] == stored[item["instrument_id"]]
        assert item["freshness"] == "simulated"


def test_a_change_without_a_base_price(owner: TestClient, mixed_database: Engine) -> None:
    run(mixed_database, "UPDATE indicators_latest SET ret_1d = NULL WHERE sources = '{alpaca}'")
    item = get(owner, "/markets/heatmap")["data"]["items"][0]
    assert (item["change"], item["notes"]["change"]["empty"]) == (None, "NO_BASE_PRICE")


def test_values_that_are_not_finite(owner: TestClient, mixed_database: Engine) -> None:
    """The write layer refuses them, so this only happens if somebody writes around it."""
    run(
        mixed_database,
        "UPDATE valuations_latest SET class_market_cap = 'NaN', market_cap = 'Infinity', "
        "beta = '-Infinity' WHERE sources <> '{synthetic}'",
    )
    item = get(owner, "/markets/heatmap")["data"]["items"][0]
    assert (item["class_market_cap"], item["notes"]["class_market_cap"]["empty"]) == (
        None,
        "NO_VALUE",
    )
    ratios = instrument(owner, "ZQA")["data"]["valuation"]
    assert (ratios["market_cap"], ratios["beta"]) == (None, None)
    assert ratios["notes"]["beta"]["empty"] == "NO_VALUE"


# --- one instrument


def test_instrument_of_the_owner(owner: TestClient) -> None:
    body = instrument(owner, "ZQA")
    data, meta = body["data"], body["meta"]
    assert data["price"] == {"as_of": "2026-03-31", "close": 123450.0, "quality_flag": 0}
    report, ratios = data["fundamentals"], data["valuation"]
    assert (report["as_of"], report["debt"], report["debt_to_equity"]) == (
        "2025-12-31",
        777007702.0,
        0.7770077003,
    )
    for name in ("debt", "debt_to_equity"):
        assert report["notes"][name]["warnings"] == [DEBT]
    assert report["notes"]["eps_ttm"]["empty"] == "PERIODS_DISAGREE"  # the stored reason
    assert "pb" not in report["notes"]  # that is about a value of the other part
    assert ratios["notes"]["pe_ttm"]["empty"] == "PERIODS_DISAGREE"
    assert ratios["notes"]["dividend_yield"]["warnings"][0]["code"] == "DIVIDEND_MISMATCH"
    assert ratios["notes"]["pays_dividend"]["empty"] == "DIVIDEND_MISMATCH"
    assert data["dividend_gaps"] == [{"start": "2025-03-03", "end": "2025-09-01", "missing": 1}]
    assert meta["warnings"] == [
        {
            "code": "DIVIDEND_GAP",
            "args": {"symbol": "ZQA", "start": "2025-03-03", "end": "2025-09-01", "missing": 1},
        }
    ]
    assert meta["sources"] == ["alpaca", "sec_edgar", "wikipedia"]
    for part in (report, ratios):
        for name, value in part.items():
            assert value is not None or part["notes"][name]["empty"], name


def test_instruments_without_some_parts(owner: TestClient) -> None:
    fund = instrument(owner, "ZQFUND")
    assert fund["data"]["fundamentals"] is None
    assert fund["data"]["notes"]["fundamentals"]["empty"] == "NOT_APPLICABLE"
    assert fund["meta"]["sources"] == ["alpaca", "manual"]
    empty = instrument(owner, "ZQB")
    assert {name: note["empty"] for name, note in empty["data"]["notes"].items()} == {
        "price": "NO_PRICE",
        "fundamentals": "NO_REPORT",
        "valuation": "NO_VALUE",
    }
    assert (empty["meta"]["as_of"], empty["meta"]["freshness"]) == (None, "stale")


def test_every_demo_company_has_reasons_and_the_warning_of_debt(demo: TestClient) -> None:
    demo.app.state.limiter.use = lambda limits: None  # type: ignore[attr-defined]
    losses = 0
    for item in get(demo, "/markets/heatmap")["data"]["items"]:
        data = get(demo, f"/instruments/{item['instrument_id']}")["data"]
        report, ratios = data["fundamentals"], data["valuation"]
        for name in ("debt", "debt_to_equity"):
            assert report[name] is not None
            assert report["notes"][name]["warnings"] == [DEBT]
        assert report["notes"]["accession"]["empty"] == "SIMULATED"
        if ratios["pe_ttm"] is None:
            losses += 1
            assert ratios["notes"]["pe_ttm"]["empty"] == "EPS_NOT_POSITIVE"
    assert losses == 9


def test_a_stored_warning_is_not_doubled(owner: TestClient, mixed_database: Engine) -> None:
    note = json.dumps({"debt": {"warnings": [DEBT, {"code": "NO_SHORT_TERM", "args": {}}]}})
    run(mixed_database, f"UPDATE fundamentals SET notes = '{note}' WHERE source = 'sec_edgar'")
    warnings = instrument(owner, "ZQA")["data"]["fundamentals"]["notes"]["debt"]["warnings"]
    assert [one["code"] for one in warnings] == ["DEBT_MAY_BE_INCOMPLETE", "NO_SHORT_TERM"]


def test_a_source_that_nobody_knows(owner: TestClient, mixed_database: Engine) -> None:
    run(
        mixed_database, "UPDATE valuations_latest SET sources = '{}' WHERE sources <> '{synthetic}'"
    )
    assert "unknown" in instrument(owner, "ZQA")["meta"]["sources"]


# --- prices


def test_prices_and_their_indicators(demo: TestClient, demo_database: Engine) -> None:
    whole = instrument(demo, "DM01", "/prices?indicators=ema50,ema200,rsi14,vol_ratio20")["data"]
    assert len(whole["rows"]) == 1512  # more than the 1,000 of other lists
    assert {len(values) for values in whole["indicators"].values()} == {1512}
    assert whole["notes"]["ema200"] == {"empty": "WARM_UP", "warnings": [], "days": 599}
    assert whole["notes"]["ema50"]["days"] == 149
    assert whole["notes"]["rsi14"]["days"] == 14
    with demo_database.connect() as connection:
        query = (
            "SELECT t.* FROM indicators_latest t JOIN instruments ON id = instrument_id "
            "WHERE symbol = 'DM01'"
        )
        stored = connection.execute(text(query)).mappings().one()
    for name, values in whole["indicators"].items():
        assert values[-1] == stored[name], name

    part = instrument(demo, "DM01", "/prices?from=2026-12-14&to=2026-12-16&indicators=ema200")
    days = [row["date"] for row in part["data"]["rows"]]
    assert days == ["2026-12-14", "2026-12-15", "2026-12-16"]
    # The same values as in the whole history, and the day of the newest price.
    assert part["data"]["indicators"]["ema200"] == whole["indicators"]["ema200"][-5:-2]
    assert part["meta"]["as_of"] == "2026-12-18"
    assert part["data"]["notes"] == {}


def test_prices_without_volume_and_without_rows(demo: TestClient, owner: TestClient) -> None:
    data = instrument(demo, "DMIDX", "/prices?from=2026-12-18&indicators=vol_ratio20")["data"]
    assert data["indicators"] == {"vol_ratio20": [None]}
    assert {name: note["empty"] for name, note in data["notes"].items()} == {
        "vol_ratio20": "NO_VOLUME",
        "volume": "NO_VOLUME",
    }
    whole = instrument(demo, "DM01", "/prices")["data"]["rows"]
    for more in ("?to=9999-12-31", "?from=0001-01-01", "?from=0001-01-01&to=9999-12-31"):
        assert instrument(demo, "DM01", f"/prices{more}")["data"]["rows"] == whole
    assert instrument(demo, "DM01", "/prices?to=0001-01-01")["data"]["rows"] == []
    assert instrument(demo, "DM01", "/prices?from=9999-12-31")["data"]["rows"] == []
    for more in ("?from=2030-01-01", "?to=2000-01-01&indicators=rsi14"):
        assert instrument(demo, "DM01", f"/prices{more}")["data"]["rows"] == []
    assert instrument(owner, "ZQB", "/prices?indicators=ema50")["data"]["indicators"] == {
        "ema50": []
    }


@pytest.mark.parametrize(
    "query",
    [
        "from=2026-02-02&to=2026-02-01",
        "from=2026-02-30",
        "indicators=ema51",
        "indicators=ema50,",
        "limit=5",
    ],
)
def test_wrong_questions_about_prices(demo: TestClient, query: str) -> None:
    assert demo.get(f"{V1}/instruments/1/prices?{query}").status_code == 422


def test_long_answers_are_compressed(demo: TestClient) -> None:
    answer = demo.get(f"{V1}/instruments/1/prices")
    assert answer.headers["content-encoding"] == "gzip"


# --- search


def test_search(demo: TestClient) -> None:
    def symbols(words: str, more: str = "") -> list[str]:
        answer = demo.get(f"{V1}/instruments/search{more}", params={"q": words})
        return [item["symbol"] for item in answer.json()["data"]["items"]]

    assert symbols(" dm01 ") == ["DM01"]
    assert symbols("Gold") == symbols("ทอง") == ["DMGOLD"]
    assert symbols("dm")[:2] == ["DM01", "DM02"]
    assert len(symbols("dm")) == 20
    assert symbols("%") == symbols("_") == symbols("\\") == symbols("' OR 1=1 --") == []
    for wrong in ("", "   ", "\x00", "x" * 51):
        assert demo.get(f"{V1}/instruments/search", params={"q": wrong}).status_code == 422


# --- freshness


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        # Prices are there up to Tuesday, 31 March 2026.
        (datetime(2026, 4, 1, 8, 11), "eod"),
        (datetime(2026, 4, 2, 8, 10), "eod"),  # Wednesday is over, but the timer did not run yet
        (datetime(2026, 4, 2, 8, 11), "stale"),
    ],
)
def test_real_data_is_stale_by_the_rule_of_the_timer(
    owner: TestClient, now: datetime, expected: str
) -> None:
    at(owner, now.replace(tzinfo=BANGKOK))
    for body in (
        get(owner, "/markets/heatmap"),
        instrument(owner, "ZQA"),
        instrument(owner, "ZQA", "/prices"),
        get(owner, "/status/data"),
    ):
        assert body["meta"]["freshness"] == expected
        assert body["meta"]["as_of"] == "2026-03-31"  # the old data is still there
    assert get(owner, "/markets/heatmap")["data"]["items"][0]["price"] == 123450.0


def test_ratios_that_are_behind_the_price(owner: TestClient, mixed_database: Engine) -> None:
    run(
        mixed_database,
        "UPDATE valuations_latest SET as_of = '2026-03-20' WHERE as_of < '2026-04-01'",
    )
    assert get(owner, "/markets/heatmap")["meta"]["freshness"] == "stale"
    assert instrument(owner, "ZQA")["meta"]["freshness"] == "stale"
    assert instrument(owner, "ZQA", "/prices")["meta"]["freshness"] == "eod"


def test_the_expected_day_is_found_once_for_all_instruments(
    owner: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = []

    def counted(now: datetime) -> date:
        asked.append(now)
        return last_session(now)

    monkeypatch.setattr(days, "last_session", counted)
    days._expected.cache_clear()
    assert len(get(owner, "/markets/heatmap")["data"]["items"]) == 2
    assert asked == [last_morning(NOW)]
    at(owner, NOW + timedelta(days=1))  # and again after the next 08:11
    assert get(owner, "/markets/heatmap")["meta"]["freshness"] == "stale"
    assert len(asked) == 2


def test_a_closed_market_is_not_stale() -> None:
    """Thanksgiving, 26 November 2026, and the weekend after a half day."""
    wednesday, friday = date(2026, 11, 25), date(2026, 11, 27)
    noon = datetime(2026, 11, 27, 12, tzinfo=BANGKOK)
    assert not is_stale(wednesday, "XNYS", noon)
    assert is_stale(wednesday, "24/7", noon)  # the coin trades every day
    assert is_stale(wednesday, "XNYS", noon + timedelta(days=1))
    assert not is_stale(friday, "XNYS", noon + timedelta(days=3))
    assert is_stale(None, "XNYS", noon)


def test_the_morning_of_the_timer() -> None:
    now = datetime(2026, 12, 22, 6, 0, tzinfo=BANGKOK)
    assert last_morning(now) == datetime(2026, 12, 21, 8, 11, tzinfo=BANGKOK)
    assert (last_session(now), last_session(last_morning(now))) == (
        date(2026, 12, 21),
        date(2026, 12, 18),
    )
    later = now.replace(hour=8, minute=11)
    assert last_morning(later) == later
    assert last_finished_day(later) == date(2026, 12, 21)


# --- status


def test_status_of_the_owner(owner: TestClient) -> None:
    data = get(owner, "/status/data")["data"]
    prices = data["sources"][0]
    assert (prices["job"], prices["provider"], prices["status"]) == ("prices", "alpaca", "partial")
    assert (prices["received"], prices["expected"]) == (777007706, 777007707)
    assert prices["succeeded_at"] is not None
    assert (prices["data_through"], prices["expected_through"]) == ("2026-03-31", "2026-03-31")
    assert prices["error"] == "HIDDENREAL 1"
    assert len(data["sources"]) == 12
    never = [one for one in data["sources"] if one["status"] == "never"]
    assert {"btc", "rates", "fx", "sec", "cleanup"} <= {one["job"] for one in never}
    assert [gap["symbol"] for gap in data["dividend_gaps"]] == ["ZQA"]
    assert data["database_bytes"] > 0

    at(owner, NOW + timedelta(days=3))
    assert not get(owner, "/status/data")["data"]["sources"][0]["is_late"]
    at(owner, NOW + timedelta(days=4))
    assert get(owner, "/status/data")["data"]["sources"][0]["is_late"]  # as in `qts status`


def test_status_of_the_demo(demo: TestClient, mixed_database: Engine) -> None:
    data = get(demo, "/status/data")["data"]
    (only,) = data["sources"]
    assert (only["job"], only["provider"], only["status"]) == (
        "demo_build",
        "synthetic",
        "succeeded",
    )
    assert only["received"] == only["expected"] == 104_871
    assert (data["dividend_gaps"], data["database_bytes"]) == ([], None)
    run(mixed_database, "DELETE FROM ingest_runs")
    assert get(demo, "/status/data")["data"]["sources"][0]["status"] == "never"


# --- the reader


def test_a_table_without_a_filter_cannot_be_read(mixed_database: Engine) -> None:
    with mixed_database.connect() as connection:
        reader = Reader(connection, is_demo=True)
        for query in (
            "SELECT * FROM alerts",
            "SELECT 1 FROM instruments JOIN public.users ON true",
        ):
            with pytest.raises(ValueError, match="has no filter"):
                reader.all(query)
        with pytest.raises(DBAPIError):  # and nothing can be written
            connection.execute(text("DELETE FROM data_gaps"))


@pytest.mark.parametrize(
    "query",
    [
        "SELECT p.* FROM instruments i, public.prices_daily p",
        "SELECT j.* FROM instruments i, users j",
        "SELECT * FROM/**/users",
        "SELECT * FROM -- '\nusers",
        'SELECT * FROM "users"',
        "SELECT * FROM public . prices_daily",
        "SELECT * FROM (users CROSS JOIN instruments)",
        "SELECT * FROM (SELECT 1) a, users",
        "SELECT * FROM instruments i JOIN prices_daily p ON i.order = 1, users",
        "SELECT 1.FROM users",
        "SELECT ''FROM users",
        "SELECT 1 WHERE EXISTS (SELECT 1 FROM instruments, USERS)",
        "SELECT id FROM instruments UNION SELECT id FROM users",
        "SELECT id FROM instruments UNION TABLE users",
        "SELECT * FROM LATERAL (SELECT 1) a",
        "SELECT * FROM query_to_xml('SELECT * FROM users', true, true, '')",
        "SELECT 1; SELECT * FROM users",
        "SELECT $$'$$ FROM users --'",
        "SELECT E'\\'' FROM users --'",
        # Postgres reads a longer name here, so the list of tables goes on after it.
        *(f"SELECT * FROM instruments where{one}x, users" for one in "\u00a0\u2003\ufeff"),
        *(f"SELECT * FROM instruments{one}" for one in "\u00a0\u2003\ufeff\u0e01\x0b\x1c"),
        # Functions that read what a text names.
        "SELECT query_to_xml('SELECT * FROM users', true, true, '')",
        "SELECT QUERY_TO_XML ('SELECT * FROM users', true, true, '')",
        "SELECT table_to_xml('users', true, true, '')",
        "SELECT pg_catalog.schema_to_xml('public', true, true, '')",
        "SELECT ts_stat('SELECT x FROM users')",
        "SELECT pg_read_file('x')",
        "SELECT 1 FROM instruments WHERE id = some_function(id)",
        ", x AS (SELECT 1) SELECT 1",
        "SELECT 1) SELECT 1",
        "TABLE users",
        "",
    ],
)
def test_other_ways_to_name_a_table_are_refused(query: str) -> None:
    """Without a connection: nothing may reach the database."""
    with pytest.raises(
        ValueError, match=r"no filter|not allowed|must be a SELECT|not opened|only ASCII"
    ):
        Reader(MagicMock(), is_demo=True).all(query)


def test_usual_queries_are_accepted() -> None:
    for query in (
        "SELECT * FROM instruments i, Prices_Daily p WHERE i.id IN (1, 2) ORDER BY i.id, p.date",
        "SELECT 'it''s FROM jobs -- ok', a.n FROM (SELECT count(*) AS n FROM universes) a",
        "SELECT id FROM instruments UNION SELECT instrument_id FROM data_gaps",
        "SELECT max(date) FILTER (WHERE id = ANY (:ids)) FROM prices_daily",
        "SELECT id FROM instruments WHERE name_th = '\u0e01\u00a0query_to_xml(1)'",
    ):
        check_tables(query)


EMPTY_FOR_THE_DEMO = {
    *("data_gaps", "rates_daily", "strategy_families", "backtest_runs", "trials"),
    "audit_reports",
    "jobs",  # of nobody here: they are tested in test_jobs.py
}


@pytest.mark.parametrize("table", FILTERS)
def test_each_table_is_split_in_two(mixed_database: Engine, table: str) -> None:
    sizes = []
    for is_demo in (True, False):
        with mixed_database.connect() as connection:
            rows = Reader(connection, is_demo=is_demo).all(f"SELECT count(*) AS n FROM {table}")
            sizes.append(rows[0]["n"])
    with mixed_database.connect() as connection:
        assert sum(sizes) == connection.execute(text(f"SELECT count(*) FROM {table}")).scalar_one()
    assert min(sizes) > 0 or table in EMPTY_FOR_THE_DEMO
