"""All prices are made up. Nothing here uses the network."""

from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx2 as httpx
import pytest
from spikes import alpaca_check as check

KEYS = ("made-up-id", "made-up-secret")
SESSION = date(2026, 12, 21)
NOW = datetime(2026, 12, 22, 12, tzinfo=UTC)


@pytest.fixture(autouse=True)
def results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(check, "RESULTS", tmp_path)
    return tmp_path


def make_client(
    handler: Callable[[httpx.Request], httpx.Response],
) -> tuple[check.Client, list[float]]:
    now, slept = [1000.0], []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    transport = httpx.MockTransport(handler)
    return check.Client(KEYS, transport, clock=lambda: now[0], sleep=sleep), slept


def bar(day: str, close: float = 10.0, **changes: Any) -> dict[str, Any]:
    prices = {"o": close, "h": close + 1, "l": close - 1, "c": close, "v": 100}
    return {"t": day if "T" in day else f"{day}T05:00:00Z"} | prices | changes


# --- Requests ---


def test_keys_are_sent_as_headers_to_the_data_host_only() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"bars": {}})

    client, _ = make_client(handler)
    client.get(check.STOCK_BARS, {"symbols": "AAA"})
    assert seen[0].method == "GET"
    assert seen[0].url.host == "data.alpaca.markets"
    assert seen[0].headers["APCA-API-KEY-ID"] == KEYS[0]
    assert not any(key in str(seen[0].url) for key in KEYS)


def test_a_trading_path_is_refused_before_it_is_sent() -> None:
    client, _ = make_client(lambda _: pytest.fail("a request was sent"))
    with pytest.raises(ValueError, match="not a market data path"):
        client.get("/v2/orders", {})


@pytest.mark.parametrize("status", [401, 403, 302, 500])
def test_a_refusal_stops_at_once_and_shows_no_body(status: int) -> None:
    client, _ = make_client(lambda _: httpx.Response(status, text=f"bad key {KEYS[1]}"))
    with pytest.raises(check.StopRunError) as error:
        client.get(check.STOCK_BARS, {})
    assert str(status) in str(error.value)
    assert KEYS[1] not in str(error.value)
    assert client.requests == 1


def test_a_rate_limit_waits_as_long_as_the_header_says() -> None:
    replies = [
        httpx.Response(429, headers={"X-RateLimit-Reset": "1030"}),
        httpx.Response(200, json={"ok": True}),
    ]
    client, slept = make_client(lambda _: replies.pop(0))
    assert client.get(check.STOCK_BARS, {}) == {"ok": True}
    assert 31 in slept


def test_repeated_rate_limits_end_the_run() -> None:
    client, _ = make_client(lambda _: httpx.Response(429, headers={"Retry-After": "5"}))
    with pytest.raises(check.StopRunError, match="rate limited"):
        client.get(check.STOCK_BARS, {})
    assert client.requests == check.MAX_LIMITED + 1


def test_no_more_than_100_requests_a_minute() -> None:
    client, slept = make_client(lambda _: httpx.Response(200, json={}))
    for _ in range(3):
        client.get(check.STOCK_BARS, {})
    assert slept[1:] == [pytest.approx(check.SECONDS_BETWEEN)] * 2
    assert 60 / check.SECONDS_BETWEEN < 100


def test_every_page_is_read() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "page_token" in request.url.params:
            return httpx.Response(200, json={"bars": {"BBB": [bar("2026-12-21")]}})
        first = {"bars": {"AAA": [bar("2026-12-21")]}, "next_page_token": "more"}
        return httpx.Response(200, json=first)

    client, _ = make_client(handler)
    found = check.fetch_bars(client, ["AAA", "BBB", "CCC"], SESSION, NOW)
    assert {symbol: len(bars) for symbol, bars in found.items()} == {"AAA": 1, "BBB": 1, "CCC": 0}


def test_keys_are_never_printed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / ".env"
    path.write_text(f"ALPACA_API_KEY_ID={KEYS[0]}\nALPACA_API_SECRET_KEY=\n")
    assert check.load_keys(path) is None
    output = capsys.readouterr().out
    assert "ALPACA_API_KEY_ID: set" in output
    assert "ALPACA_API_SECRET_KEY: empty" in output
    assert KEYS[0] not in output


# --- Checks ---


@pytest.mark.parametrize(
    ("bars", "problem"),
    [
        ([bar("2026-12-21")], None),
        ([], "no bar"),
        ([bar("2026-12-18")], "no bar"),
        ([bar("2026-12-21", c=None)], "missing"),
        ([bar("2026-12-21", l=0)], "zero"),
        ([bar("2026-12-21", h=1)], "high is below low"),
    ],
)
def test_bar_problem(bars: list[dict[str, Any]], problem: str | None) -> None:
    found = check.bar_problem(bars, SESSION)
    assert found is None if problem is None else problem in str(found)


def test_coverage_counts_only_missing_sessions() -> None:
    # 19 and 20 December are a weekend, 21 December is a session without a bar
    found = check.coverage([bar("2026-12-17"), bar("2026-12-18")], SESSION)
    assert found["missing_days"] == ["2026-12-21"]
    assert found["not_a_session"] == 0
    assert check.coverage([], SESSION) == {"bars": 0}


def test_a_split_changes_only_the_split_adjusted_price() -> None:
    raw = [bar("2026-12-18", 40.0), bar("2026-12-21", 10.0)]
    split = [bar("2026-12-18", 10.0), bar("2026-12-21", 10.0)]
    assert check.factor_change(split, raw, SESSION) == 4
    assert check.factor_change(raw, raw, SESSION) == 1
    assert check.factor_change(split[1:], raw, SESSION) is None


def test_summer_time_shows_as_two_starts_of_the_day() -> None:
    bars = [bar("2026-01-01T06:00:00Z"), bar("2026-07-01T05:00:00Z"), bar("2026-07-03T05:00:00Z")]
    assert check.day_starts(bars) == {"06:00": 1, "05:00": 2}
    assert check.calendar_gaps(bars[1:]) == 1


def test_the_end_stays_outside_the_last_15_minutes() -> None:
    evening = datetime(2026, 12, 21, 21, 40, tzinfo=UTC)
    assert (evening - check.newest_allowed(SESSION, evening)).total_seconds() == 20 * 60
    assert check.newest_allowed(SESSION, NOW) == check.end_of(SESSION)


def test_sp500_reports_missing_symbols_without_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = tmp_path / "list.csv"
    reference.write_text("symbol,valid_from,valid_to\nAAA,2000-01-01,\nBBB,2000-01-01,2026-12-20\n")
    monkeypatch.setattr(check, "REFERENCE", reference)
    client, _ = make_client(lambda _: httpx.Response(200, json={"bars": {}}))
    found = check.sp500(client, "iex", NOW)
    assert (found["total"], found["complete"], found["requests"]) == (1, 0, 1)
    assert list(found["missing"]) == ["AAA"]


def test_actions_count_dividends_and_upcoming_ex_dates() -> None:
    rows = [
        {"symbol": "KO", "ex_date": "2026-11-30", "rate": 1.0},
        {"symbol": "KO", "ex_date": "2027-01-15", "rate": 1.0},
    ]
    reply = {"corporate_actions": {"cash_dividends": rows}, "next_page_token": None}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == check.CORPORATE_ACTIONS:
            return httpx.Response(200, json=reply)
        # The price is adjusted on 21 December, a day without a dividend
        before = 9.0 if request.url.params["adjustment"] == "dividend" else 10.0
        bars = {"KO": [bar("2026-12-18", before), bar("2026-12-21")]}
        return httpx.Response(200, json={"bars": bars})

    client, _ = make_client(handler)
    found = check.actions(client, "sip", NOW)
    assert found["KO"]["adjusted_without_a_dividend"] == ["2026-12-21"]
    assert found["KO"]["dividend_without_adjustment"] == ["2026-11-30"]
    assert (found["KO"]["dividends"], found["KO"]["upcoming"]) == (2, 1)
    assert found["AAPL"]["dividends"] == 0


def test_results_are_kept_out_of_git() -> None:
    root = Path(check.__file__).resolve().parents[2]
    assert "/data/raw/" in (root / ".gitignore").read_text().splitlines()


def test_every_stock_request_names_its_feed() -> None:
    feeds: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        feeds.append(request.url.params.get("feed"))
        bars = {symbol: [bar("2026-12-21")] for symbol in request.url.params["symbols"].split(",")}
        return httpx.Response(200, json={"bars": bars})

    client, _ = make_client(handler)
    check.history(client, "sip", NOW)
    check.adjust(client, "sip", NOW)
    assert set(feeds) == {"sip"}
    feeds.clear()
    assert check.feed_share(client, "sip", NOW) == dict.fromkeys(check.COMPARED, "100.0%")
    assert feeds == ["sip", "iex"]
