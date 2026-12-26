"""Families, the preview and finished runs (spec 04, section 5; 05, sections 3 to 5; 12)."""

from datetime import date
from typing import Any

import pytest
from app.db.jobs import DemoWriter
from fastapi.testclient import TestClient
from quanttouchstone.backtest.trials import n_trials as count_of
from sqlalchemy import Engine, text

from apps.api.tests.lab import (
    OF_OWNER,
    OTHER,
    ask,
    change,
    codes,
    days_before,
    drain,
    error,
    family,
    n_trials,
    number,
    request,
    run,
    sizes,
)
from pipelines.jobs.purge import EMPTIED

GRID = {"fast": [18, 20, 22], "slow": [90, 100, 110]}


@pytest.fixture(params=["demo", "owner"])
def anyone(request: pytest.FixtureRequest, long_market: Engine) -> TestClient:
    """The rules are the same for both."""
    client: TestClient = request.getfixturevalue("visitor" if request.param == "demo" else "owner")
    return client


def item(client: TestClient) -> int:
    return number(client, "DM01" if "X-Demo-Session" in client.headers else "ZQLONG")


def price_days(engine: Engine, symbol: str = "DM01") -> list[str]:
    with engine.connect() as connection:
        found = connection.execute(
            text(
                "SELECT date FROM prices_daily WHERE instrument_id = "
                "(SELECT id FROM instruments WHERE symbol = :symbol) ORDER BY date"
            ),
            {"symbol": symbol},
        ).scalars()
        return [day.isoformat() for day in found]


# --- families


def test_a_family(anyone: TestClient) -> None:
    body = {"name": "  Trend  ", "hypothesis": "ราคามีแนวโน้ม", "external_trials": 4}
    made = ask(anyone, "POST", "/families", 201, body)
    assert (
        made["data"].items()
        >= {
            "name": "Trend",
            "hypothesis": "ราคามีแนวโน้ม",
            "external_trials": 4,
            "n_trials": 4,
            "n_runs": 0,
            "is_hidden": False,
        }.items()
    )
    assert (made["meta"]["as_of"], made["meta"]["freshness"]) == (None, None)
    path = f"/families/{made['data']['id']}/external-trials"
    for total in (4, 9, 9):  # the same again is no mistake
        assert (
            ask(anyone, "PUT", path, 200, {"external_trials": total})["data"]["n_trials"] == total
        )
    problem = {"fields": [{"field": "body.external_trials", "problem": "below_current"}]}
    assert error(anyone, "PUT", path, 422, {"external_trials": 8}) == ("VALIDATION", problem)
    assert ask(anyone, "GET", "/families")["data"]["items"][0]["external_trials"] == 9


@pytest.mark.parametrize(
    "change",
    [
        {"name": ""},
        {"name": "   "},
        {"name": "x" * 101},
        {"name": "a\0b"},
        {"hypothesis": "x" * 1001},
        {"external_trials": -1},
        {"external_trials": True},
        {"external_trials": 1_000_001},
        {"external_trials": 10**30},
        {"unknown": 1},
    ],
)
def test_a_wrong_family(anyone: TestClient, change: dict[str, Any]) -> None:
    code, _ = error(anyone, "POST", "/families", 422, {"name": "f", "hypothesis": "h", **change})
    assert code == "VALIDATION"


def test_half_a_character_cannot_be_stored(visitor: TestClient) -> None:
    answer = visitor.post("/api/v1/families", content=b'{"name": "\\ud800", "hypothesis": "h"}')
    assert answer.status_code == 422


def test_pages(anyone: TestClient) -> None:
    made = [family(anyone) for _ in range(5)][::-1]
    seen, cursor = [], ""
    while True:
        data = ask(anyone, "GET", f"/families?limit=2{cursor}")["data"]
        seen += [one["id"] for one in data["items"]]
        if data["next_cursor"] is None:
            break
        cursor = f"&cursor={data['next_cursor']}"
    assert seen == made
    for wrong in ("x", "W10=", "WzEsMl0=", "bnVsbA=="):
        assert error(anyone, "GET", f"/families?cursor={wrong}", 422)[0] == "VALIDATION"


def test_a_hidden_family(owner: TestClient, long_market: Engine) -> None:
    one = family(owner)
    body = request(one, item(owner))
    first = run(owner, body)
    assert ask(owner, "POST", f"/families/{one}/hide")["data"]["is_hidden"] is True
    assert ask(owner, "GET", "/families")["data"]["items"] == []
    assert ask(owner, "GET", f"/backtests/{first['data']['id']}")
    for path in ("/backtests", "/backtests/preview"):
        assert error(owner, "POST", path, 409, body) == (
            "CONFLICT",
            {"reason": "family_is_hidden"},
        )
    # What was tried there is still known to the next family.
    again = ask(owner, "POST", "/backtests/preview", 200, request(family(owner), item(owner)))
    assert {
        "code": "TRIED_IN_OTHER_FAMILY",
        "args": {"trials": 1, "families": 1, "external_trials": 0},
    } in again["meta"]["warnings"]


# --- a run


def test_a_run_from_the_family_to_the_result(anyone: TestClient, long_market: Engine) -> None:
    one, instrument = family(anyone, external=2), item(anyone)
    is_demo = "X-Demo-Session" in anyone.headers
    answer = run(anyone, request(one, instrument, grid=GRID))
    data, days = answer["data"], price_days(long_market)
    assert (data["start"], data["end"]) == (days[-1260], days[-1])
    assert data["costs"] == {"commission_bps": 0, "slippage_bps": 5}
    assert data["rf"] == ({"annual": 0.02} if is_demo else {"series": "UST13W"})
    assert (data["seed"], data["family_id"], data["notes"]) == (42, one, {})
    assert (data["metrics"]["n_obs"], data["metrics"]["warm_up_days"]) == (1259, 252)
    assert len(data["configs"]) == 9
    assert data["configs"][0] == {
        "params": {"fast": 20, "slow": 100},
        "sharpe": pytest.approx(data["metrics"]["sharpe"]),
    }
    equity = data["equity"]
    assert len(equity["dates"]) == len(equity["strategy"]) == len(equity["buy_hold"]) == 600
    assert (equity["dates"][0], equity["dates"][-1]) == (days[-1260], days[-1])
    assert equity["strategy"][-1] == pytest.approx(1 + data["metrics"]["total_return"])
    meta = answer["meta"]
    assert meta["sources"] == (["synthetic"] if is_demo else ["alpaca", "us_treasury", "wikipedia"])
    assert (meta["as_of"], meta["freshness"], meta["warnings"]) == (
        days[-1],
        "simulated" if is_demo else "eod",
        [],
    )
    listed = ask(anyone, "GET", f"/backtests?family_id={one}")["data"]["items"]
    assert [(row["id"], row["configs"]) for row in listed] == [(data["id"], 9)]
    assert "equity" not in listed[0]
    assert n_trials(anyone, one) == 11


def test_the_list_counts_like_the_core(owner: TestClient, long_market: Engine) -> None:
    from app.db.trials import DatabaseLedger

    one = family(owner, external=3)
    run(owner, request(one, item(owner), grid=GRID))
    change(long_market, "UPDATE prices_daily SET adj_close = adj_close * 0.99")
    run(owner, request(one, item(owner), grid=GRID))
    with long_market.connect() as connection:
        assert connection.execute(text("SELECT count(*) FROM trials")).scalar_one() == 18
        assert count_of(DatabaseLedger(connection, one)) == n_trials(owner, one) == 12  # type: ignore[arg-type]


def test_daily_values_are_only_in_equity(owner: TestClient, long_market: Engine) -> None:
    """`qts purge` empties `equity` and keeps the rest of the row."""
    run(owner, request(family(owner), item(owner), grid=GRID))
    with long_market.connect() as connection:
        metrics, result = connection.execute(
            text("SELECT r.metrics, j.result FROM backtest_runs r JOIN jobs j ON j.id = r.id")
        ).one()
    assert result is None

    def longest(value: Any) -> int:
        parts = value.values() if isinstance(value, dict) else value
        if not isinstance(value, dict | list):
            return 0
        own = len(value) if isinstance(value, list) else 0
        return max([own, *(longest(part) for part in parts)])

    assert longest(metrics) == 9  # one for each config, and nothing for each day
    assert "holding" not in str(metrics) and "buy_hold" not in str(metrics)


def test_a_run_after_a_purge(owner: TestClient, long_market: Engine) -> None:
    done = run(owner, request(family(owner), item(owner)))["data"]
    change(long_market, f"UPDATE backtest_runs SET {EMPTIED['backtest_runs'][2]}")
    change(long_market, f"UPDATE jobs SET {EMPTIED['jobs'][2]}")
    change(long_market, "DELETE FROM prices_daily WHERE source = 'alpaca'")
    answer = ask(owner, "GET", f"/backtests/{done['id']}")
    assert answer["data"]["equity"] is None
    assert answer["data"]["notes"] == {"equity": {"empty": "PURGED", "warnings": []}}
    assert answer["data"]["metrics"] == done["metrics"]
    assert codes(answer) == ["DATA_NOT_COMPARED"]
    assert ask(owner, "GET", f"/jobs/{done['id']}")["data"]["resource_id"] == done["id"]
    # A few prices are back, but not on the days of the run.
    change(
        long_market,
        "INSERT INTO prices_daily SELECT id, '2030-01-02', 1, 1, 1, 1, 1, 1, 'alpaca' "
        "FROM instruments WHERE symbol = 'ZQLONG'",
    )
    assert codes(ask(owner, "GET", f"/backtests/{done['id']}")) == ["DATA_NOT_COMPARED"]


def test_changed_data(owner: TestClient, long_market: Engine) -> None:
    one = family(owner)
    body = request(one, item(owner))
    old = run(owner, body)
    change(long_market, "UPDATE prices_daily SET volume = 5")
    assert codes(ask(owner, "GET", f"/backtests/{old['data']['id']}")) == []
    change(long_market, "UPDATE prices_daily SET adj_close = adj_close * 0.99")
    new = run(owner, body)
    assert codes(new) == []
    assert codes(ask(owner, "GET", f"/backtests/{old['data']['id']}")) == ["DATA_CHANGED"]
    assert n_trials(owner, one) == 1


def test_a_dividend_that_may_be_missing(owner: TestClient, long_market: Engine) -> None:
    days = price_days(long_market)
    change(
        long_market,
        "INSERT INTO data_gaps (instrument_id, kind, gap_start, gap_end, missing_count, source) "
        "SELECT id, 'dividend', :start, :end, 2, 'alpaca' FROM instruments WHERE symbol = 'ZQLONG'",
        start=days[-1500],
        end=days[-1400],  # in the warm-up
    )
    answer = run(owner, request(family(owner), item(owner)))
    args = {"symbol": "ZQLONG", "start": days[-1500], "end": days[-1400], "missing": 2}
    assert answer["meta"]["warnings"] == [{"code": "DIVIDEND_GAP", "args": args}]
    with long_market.connect() as connection:  # `qts purge` keeps the request of a job
        stored = connection.execute(text("SELECT request::text FROM jobs")).scalar_one()
    assert days[-1500] not in stored and "DIVIDEND_GAP" not in stored
    short = request(family(owner), item(owner), start=days[-1000], end=days[-1])
    assert "DIVIDEND_GAP" not in codes(run(owner, short))


def test_empty_metrics_have_a_reason(visitor: TestClient, mixed_database: Engine) -> None:
    days = price_days(mixed_database)
    one, instrument = family(visitor), item(visitor)
    short = run(visitor, request(one, instrument, start=days[-30], end=days[-1]))["data"]
    assert short["metrics"]["sharpe"] is None
    assert short["notes"]["sharpe"]["empty"] == "TOO_FEW_DAYS"
    assert short["notes"]["configs.sharpe"] == {
        "empty": "TOO_FEW_DAYS",
        "configs": 1,
        "warnings": [],
    }
    # Never bought: no variation, so nothing to divide by.
    body = request(one, instrument, strategy="bollinger", params={"n": 50, "k": 3})
    body |= {"start": days[-100], "end": days[-1]}
    flat = run(visitor, body)["data"]
    assert flat["metrics"]["entries"] == 0
    assert flat["notes"]["sharpe"]["empty"] == "NOT_DEFINED"
    (row, _) = ask(visitor, "GET", f"/backtests?family_id={one}")["data"]["items"]
    assert row["notes"]["sharpe"]["empty"] == "NOT_DEFINED"


# --- the days


def test_the_days_are_real_days(anyone: TestClient, long_market: Engine) -> None:
    """The same prices are the same trial, however the days were written."""
    one, instrument, days = family(anyone), item(anyone), price_days(long_market)
    monday = next(day for day in days[-900:] if date.fromisoformat(day).weekday() == 0)
    exact = request(one, instrument, start=monday, end=days[-1])
    assert codes(ask(anyone, "POST", "/backtests/preview", 200, exact)) == []
    run(anyone, exact)
    for start, end in (
        (days_before(monday, 1), "2999-12-31"),
        (days_before(monday, 2), days[-1]),
    ):
        body = exact | {"start": start, "end": end}
        answer = ask(anyone, "POST", "/backtests/preview", 200, body)
        used = {"start": monday, "end": days[-1]}
        assert answer["data"].items() >= {**used, "trials_to_add": 0}.items()
        # The adjusted days are those of the last run, so there is no mismatch.
        assert answer["meta"]["warnings"] == [
            {"code": "WINDOW_ADJUSTED", "args": {"asked_start": start, "asked_end": end, **used}}
        ]
        run(anyone, body)
    assert n_trials(anyone, one) == 1
    whole = request(family(anyone), instrument, start="0001-01-01", end="9999-12-31")
    assert run(anyone, whole)["data"]["start"] == days[0]


def test_the_days_of_the_last_run_are_kept(anyone: TestClient, long_market: Engine) -> None:
    one, instrument, days = family(anyone), item(anyone), price_days(long_market)
    body = request(one, instrument)
    change(
        long_market,
        "CREATE TABLE later AS SELECT * FROM prices_daily WHERE date = :day",
        day=days[-1],
    )
    change(long_market, "DELETE FROM prices_daily WHERE date = :day", day=days[-1])
    first = run(anyone, body)["data"]
    assert first["end"] == days[-2]
    change(long_market, "INSERT INTO prices_daily SELECT * FROM later")  # the next day
    second = run(anyone, body)
    assert (second["data"]["start"], second["data"]["end"]) == (first["start"], first["end"])
    assert (codes(second), n_trials(anyone, one)) == ([], 1)
    other = body | {"start": days[-1000], "end": days[-1]}
    answer = ask(anyone, "POST", "/backtests/preview", 200, other)
    assert answer["meta"]["warnings"] == [
        {
            "code": "WINDOW_MISMATCH",
            "args": {
                "start": days[-1000],
                "end": days[-1],
                "last_start": first["start"],
                "last_end": first["end"],
            },
        }
    ]


def test_wrong_days(visitor: TestClient, mixed_database: Engine) -> None:
    one, instrument, days = family(visitor), item(visitor), price_days(mixed_database)
    saturday = next(
        days_before(day, 2) for day in days[500:] if date.fromisoformat(day).weekday() == 0
    )

    def refused(start: str | None, end: str | None) -> Any:
        body = request(one, instrument, start=start, end=end)
        answers = [error(visitor, "POST", f"/backtests{x}", 422, body) for x in ("", "/preview")]
        assert answers[0] == answers[1]
        return answers[0]

    assert refused(days[0], None)[0] == refused(None, days[0])[0] == "VALIDATION"
    assert refused(days[9], days[8])[0] == "VALIDATION"
    for start, end, found in (
        (saturday, saturday, 0),
        ("1990-01-01", "1991-01-01", 0),
        ("2999-01-01", "2999-02-01", 0),
        (days[500], days[500], 1),
    ):
        assert refused(start, end) == ("INSUFFICIENT_DATA", {"days": found, "days_required": 2})


def test_the_limits(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is cut off in silence. A preview needs no ticket, so `hosted` can be tested."""
    one, instrument, days = family(visitor), item(visitor), price_days(mixed_database)
    grid = {"fast": list(range(5, 50)), "slow": list(range(60, 120))}
    body = request(one, instrument, grid=grid)
    code, details = error(visitor, "POST", "/backtests", 422, body)
    assert (code, details.pop("command")[-7:]) == ("LIMIT_EXCEEDED", " --demo")
    assert details == {"max_configs": 2000}
    monkeypatch.setenv("RUN_MODE", "hosted")
    body = request(one, instrument, grid={"fast": list(range(5, 16)), "slow": list(range(60, 70))})
    path = "/backtests/preview"
    assert error(visitor, "POST", path, 422, body)[1]["max_configs"] == 100
    # The limit is about the days with a price, after the adjustment.
    body = request(one, instrument, start=days[-1260], end="2999-01-01")
    assert ask(visitor, "POST", path, 200, body)
    body = request(one, instrument, start=days[-1261], end=days[-1])
    code, details = error(visitor, "POST", path, 422, body)
    assert "qts backtest run" in details.pop("command")
    assert (code, details) == ("LIMIT_EXCEEDED", {"days": 1261, "max_days": 1260})


# --- the other fields


def test_costs_of_the_market(owner: TestClient, visitor: TestClient, long_market: Engine) -> None:
    for client, symbol, costs in (
        (owner, "ZQLONG", (0, 5)),
        (owner, "ZQBIT", (10, 5)),
        (owner, "ZQTHAI", (17, 10)),
        (visitor, "DMGOLD", (0, 5)),
        (visitor, "DMCOIN", (10, 5)),
    ):
        body = request(family(client), number(client, symbol))
        data = ask(client, "POST", "/backtests/preview", 200, body)["data"]
        assert tuple(data["costs"].values()) == costs, symbol


def test_the_rate(
    owner: TestClient, visitor: TestClient, long_market: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    def rate(client: TestClient, symbol: str, sent: Any = None) -> Any:
        body = request(family(client), number(client, symbol), rf=sent)
        data = ask(client, "POST", "/backtests/preview", 200, body)["data"]
        return data["rf"], data["rf_source"]

    series, yearly = {"series": "UST13W"}, {"annual": 0.05}
    monkeypatch.delenv("RF_THB_ANNUAL", raising=False)
    assert rate(owner, "ZQLONG") == rate(owner, "ZQLONG", series) == (series, "series")
    assert rate(owner, "ZQLONG", yearly) == rate(visitor, "DM01", yearly) == (yearly, "request")
    assert rate(visitor, "DM01") == ({"annual": 0.02}, "demo")
    for client, symbol in ((owner, "ZQTHAI"), (visitor, "DM01")):
        body = request(family(client), number(client, symbol), rf=series)
        assert error(client, "POST", "/backtests", 422, body)[0] == "VALIDATION"

    # Nobody guesses a rate for THB: the preview says what is missing, and a run is refused.
    body = request(family(owner), number(owner, "ZQTHAI"), grid=GRID)
    data = ask(owner, "POST", "/backtests/preview", 200, body)["data"]
    assert (
        data.items()
        >= {
            "rf": None,
            "rf_source": None,
            "configs": 9,
            "n_trials_now": 0,
            "trials_to_add": None,
            "trials_from_sensitivity": None,
            "blocking": ["RF_REQUIRED"],
        }.items()
    )
    assert error(owner, "POST", "/backtests", 422, body) == ("RF_REQUIRED", {"currency": "THB"})
    monkeypatch.setenv("RF_THB_ANNUAL", " 0.015 ")
    assert rate(owner, "ZQTHAI") == ({"annual": 0.015}, "env")
    run(owner, body)

    change(long_market, "DELETE FROM rates_daily WHERE date > '2026-06-01'")
    body = request(family(owner), number(owner, "ZQLONG"))
    assert error(owner, "POST", "/backtests/preview", 422, body) == (
        "INSUFFICIENT_DATA",
        {"series": "UST13W"},
    )


@pytest.mark.parametrize(
    ("change", "field", "problem"),
    [
        ({"params": {"fast": 20}}, "body.params.slow", "missing"),
        ({"params": {"fast": 4, "slow": 100}}, "body.params.fast", "outside_of_limits"),
        ({"params": {"fast": 20.5, "slow": 100}}, "body.params.fast", "outside_of_limits"),
        ({"params": {"fast": 50, "slow": 50}}, "body.params.fast", "not_less_than_slow"),
        ({"params": {"fast": 20, "slow": 100, "secret": 1}}, "body.params", "unknown_parameter"),
        ({"grid": {"secret": [1]}}, "body.grid", "unknown_parameter"),
        ({"grid": {"fast": [10, 999]}}, "body.grid.fast.1", "outside_of_limits"),
        ({"grid": {"fast": []}}, "body.grid.fast", "too_short"),
        ({"strategy": "secret"}, "body.strategy", "string_pattern_mismatch"),
        ({"allow_short": True}, "body.allow_short", "extra_forbidden"),
        ({"seed": -1}, "body.seed", "greater_than_equal"),
        ({"costs": {"commission_bps": 0, "slippage_bps": 501}}, "body.costs.slippage_bps", None),
        ({"costs": {"slippage_bps": 5}}, "body.costs.commission_bps", "missing"),
        ({"rf": {"annual": 0.26}}, "body.rf.YearlyRate.annual", "less_than_equal"),
        ({"params": {"fast": "20", "slow": 100}}, "body.params.fast.int", "int_type"),
        ({"params": {"fast": True, "slow": 100}}, "body.params.fast.int", "int_type"),
    ],
)
def test_what_is_wrong_is_named(
    visitor: TestClient, change: dict[str, Any], field: str, problem: str | None
) -> None:
    body = {**request(family(visitor), item(visitor)), **change}
    for path in ("/backtests", "/backtests/preview"):
        code, details = error(visitor, "POST", path, 422, body)
        found = {one["field"]: one["problem"] for one in details["fields"]}
        assert code == "VALIDATION" and field in found, found
        assert problem in (None, found[field])
        assert "secret" not in str(details)


def test_a_series_without_an_open_price(visitor: TestClient, mixed_database: Engine) -> None:
    with mixed_database.connect() as connection:
        ids = connection.execute(
            text("SELECT id FROM instruments WHERE is_demo AND asset_class = 'index'")
        ).scalars()
        for one in list(ids):
            body = request(family(visitor), one)
            assert error(visitor, "POST", "/backtests", 422, body)[1] == {
                "fields": [{"field": "body.instrument_id", "problem": "has_no_open_price"}]
            }


# --- counting


def test_the_preview_is_what_happens(anyone: TestClient, long_market: Engine) -> None:
    one, instrument = family(anyone, external=5), item(anyone)
    for changes, configs, dropped, new in (
        ({}, 1, 0, 1),
        ({"grid": GRID}, 9, 0, 8),
        ({"grid": GRID}, 9, 0, 0),
        ({"grid": {"fast": [20, 30, 20.0], "slow": [25, 100]}}, 3, 1, 2),
        ({"costs": {"commission_bps": 1, "slippage_bps": 5}}, 1, 0, 1),
        ({"strategy": "random", "params": {"hold": 10}}, 1, 0, 1),
        ({"strategy": "random", "params": {"hold": 10}, "seed": 7}, 1, 0, 1),
        ({"seed": 7}, 1, 0, 0),  # this strategy draws nothing
    ):
        body = request(one, instrument, **changes)
        rows, before = sizes(long_market), n_trials(anyone, one)
        answer = ask(anyone, "POST", "/backtests/preview", 200, body)
        assert sizes(long_market) == rows
        assert (
            answer["data"].items()
            >= {
                "configs": configs,
                "configs_dropped": dropped,
                "n_trials_now": before,
                "trials_to_add": new,
                "trials_from_sensitivity": 0,  # none was looked at
                "blocking": [],
            }.items()
        )
        expected = [{"code": "CONFIGS_DROPPED", "args": {"configs": 1}}] if dropped else []
        sent = ask(anyone, "POST", "/backtests", 202, body)
        assert answer["meta"] == sent["meta"]
        assert sent["meta"]["warnings"] == expected
        drain(anyone)
        assert n_trials(anyone, one) == before + new
        job = ask(anyone, "GET", f"/jobs/{sent['data']['job_id']}")
        assert job["meta"]["warnings"] == expected


def test_the_same_was_tried_in_another_family(anyone: TestClient, long_market: Engine) -> None:
    instrument = item(anyone)
    first, second, third = (family(anyone) for _ in range(3))
    run(anyone, request(first, instrument, grid=GRID))
    run(anyone, request(second, instrument))  # one of the nine
    other = request(third, instrument, strategy="ema_trend", params={"n": 50})
    assert codes(ask(anyone, "POST", "/backtests/preview", 200, other)) == []
    body = request(third, instrument)
    args = {"trials": 9, "families": 2, "external_trials": 0}
    warned = [{"code": "TRIED_IN_OTHER_FAMILY", "args": args}]
    for path, status in (("/backtests/preview", 200), ("/backtests", 202)):
        assert ask(anyone, "POST", path, status, body)["meta"]["warnings"] == warned
    drain(anyone)
    # What this family has now is in its own N, so it is not told again.
    answer = ask(anyone, "POST", "/backtests/preview", 200, body)
    args |= {"trials": 8, "families": 1}
    assert answer["meta"]["warnings"] == warned
    ask(anyone, "PUT", f"/families/{third}/external-trials", 200, {"external_trials": 8})
    answer = ask(anyone, "POST", "/backtests/preview", 200, body)
    args["external_trials"] = 8  # the user added them, and sees that
    assert answer["meta"]["warnings"] == warned


def test_a_job_that_waits_is_not_counted_yet(anyone: TestClient, long_market: Engine) -> None:
    one, instrument = family(anyone), item(anyone)
    ask(anyone, "POST", "/backtests", 202, request(one, instrument))
    answer = ask(anyone, "POST", "/backtests/preview", 200, request(one, instrument))
    assert answer["data"]["n_trials_now"] == 0
    assert answer["meta"]["warnings"] == [{"code": "JOBS_PENDING", "args": {"jobs": 1}}]


# --- the demo


def test_the_demo_writes_only_jobs(visitor: TestClient, long_market: Engine) -> None:
    before = sizes(long_market)
    one = family(visitor)
    ask(visitor, "PUT", f"/families/{one}/external-trials", 200, {"external_trials": 1})
    run(visitor, request(one, item(visitor), grid=GRID))
    after = sizes(long_market)
    assert {name for name in after if after[name] != before[name]} == {"jobs"}
    assert after["jobs"] == before["jobs"] + 2
    assert {name: after[name] for name in OF_OWNER} == dict.fromkeys(OF_OWNER, 0)
    assert not hasattr(DemoWriter, "hide")


def test_another_visitor(visitor: TestClient, mixed_database: Engine) -> None:
    one = family(visitor)
    body = request(one, item(visitor))
    done = run(visitor, body)["data"]["id"]
    waits = ask(visitor, "POST", "/backtests", 202, body)["data"]["job_id"]
    visitor.headers["X-Demo-Session"] = OTHER
    assert ask(visitor, "GET", "/families")["data"]["items"] == []
    for method, path, sent in (
        ("GET", f"/backtests?family_id={one}", None),
        ("GET", f"/backtests/{done}", None),
        ("GET", f"/jobs/{done}", None),
        ("DELETE", f"/jobs/{waits}", None),
        ("PUT", f"/families/{one}/external-trials", {"external_trials": 1}),
        ("POST", "/backtests", body),
        ("POST", "/backtests/preview", body),
    ):
        assert error(visitor, method, path, 404, sent) == ("NOT_FOUND", {})
    # What the first one tried is not told to the second one.
    mine = request(family(visitor), item(visitor))
    assert codes(ask(visitor, "POST", "/backtests/preview", 200, mine)) == []

    del visitor.headers["X-Demo-Session"]
    assert ask(visitor, "GET", "/families")["data"]["items"] == []
    assert error(visitor, "GET", f"/jobs/{done}", 404)
    needed = ("BAD_REQUEST", {"header": "X-Demo-Session", "expected": "uuid"})
    assert error(visitor, "POST", "/families", 400, {"name": "f", "hypothesis": "h"}) == needed
    assert error(visitor, "POST", "/backtests", 400, body) == needed
    assert error(visitor, "POST", "/backtests/preview", 400, body) == needed


def test_a_job_over_its_time_is_gone_at_once(visitor: TestClient, mixed_database: Engine) -> None:
    """Without `qts daily`, which only deletes the rows."""
    one, instrument = family(visitor), item(visitor)
    body = request(one, instrument)
    done = run(visitor, body)["data"]["id"]
    waits = ask(visitor, "POST", "/backtests", 202, body)["data"]["job_id"]
    ends = {ask(visitor, "GET", f"/jobs/{job}")["data"]["expires_at"] for job in (one, done, waits)}
    assert len(ends) == 1  # everything of a family ends together
    # A run whose own time is over is not counted, although its family is still there.
    change(mixed_database, "UPDATE jobs SET expires_at = now() WHERE id = :id", id=done)
    assert n_trials(visitor, one) == 0
    change(mixed_database, "UPDATE jobs SET expires_at = now()")
    drain(visitor)
    with mixed_database.connect() as connection:
        rows = connection.execute(text("SELECT id::text, status FROM jobs")).all()
        assert dict(rows) == {one: "succeeded", done: "succeeded", waits: "queued"}  # type: ignore[arg-type]
    assert ask(visitor, "GET", "/families")["data"]["items"] == []
    for method, path, sent in (
        ("GET", f"/backtests?family_id={one}", None),
        ("GET", f"/backtests/{done}", None),
        ("GET", f"/jobs/{waits}", None),
        ("DELETE", f"/jobs/{waits}", None),
        ("PUT", f"/families/{one}/external-trials", {"external_trials": 1}),
        ("POST", "/backtests", body),
    ):
        assert error(visitor, method, path, 404, sent) == ("NOT_FOUND", {})
    # They take no place in the queue either.
    fresh = request(family(visitor), instrument)
    for _ in range(5):
        ask(visitor, "POST", "/backtests", 202, fresh)


def test_a_shared_example(visitor: TestClient, mixed_database: Engine) -> None:
    """Without a session and without an end: everybody reads it by its id, and it counts nowhere."""
    done = run(visitor, request(family(visitor), item(visitor)))["data"]["id"]
    change(mixed_database, "UPDATE jobs SET session_id = NULL, expires_at = NULL")
    for session in (None, OTHER):
        visitor.headers.pop("X-Demo-Session", None)
        if session:
            visitor.headers["X-Demo-Session"] = session
        assert ask(visitor, "GET", f"/backtests/{done}")["data"]["id"] == done
        assert ask(visitor, "GET", "/families")["data"]["items"] == []
    assert (
        codes(
            ask(visitor, "POST", "/backtests/preview", 200, request(family(visitor), item(visitor)))
        )
        == []
    )
    assert error(visitor, "DELETE", f"/jobs/{done}", 409)[0] == "CONFLICT"
    change(
        mixed_database,
        "UPDATE jobs SET expires_at = now() + interval '1 day' WHERE id = :id",
        id=done,
    )
    assert error(visitor, "GET", f"/backtests/{done}", 404)


def test_visitors_write_nothing_in_hosted(
    visitor: TestClient, mixed_database: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Until there are tickets for visitors (phase D)."""
    one = family(visitor)
    monkeypatch.setenv("RUN_MODE", "hosted")
    before = sizes(mixed_database)
    for method, path, sent in (
        ("POST", "/families", {"name": "f", "hypothesis": "h"}),
        ("PUT", f"/families/{one}/external-trials", {"external_trials": 1}),
        ("POST", "/backtests", request(one, item(visitor))),
        ("DELETE", f"/jobs/{one}", None),
    ):
        assert error(visitor, method, path, 401, sent) == ("UNAUTHENTICATED", {})
    assert sizes(mixed_database) == before
