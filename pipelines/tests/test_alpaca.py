"""The requests to Alpaca and what is read from the answers. Every value is made up."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

import httpx2 as httpx
import pytest

from pipelines.providers._http import SourceError
from pipelines.providers.alpaca import ALL, SPLIT, Alpaca, Event, StoppedError
from pipelines.tests.fake_alpaca import KEYS, Fake, Stock

NOW = datetime(2026, 12, 16, 23, tzinfo=UTC)
START = date(2026, 12, 1)


@pytest.fixture
def fake() -> Fake:
    return Fake(NOW, {name: Stock(START) for name in ("AA", "BB", "BTC/USD")}, page_size=7)


def answering(*answers: httpx.Response | Exception) -> tuple[Alpaca, list[float]]:
    left = list(answers)
    slept: list[float] = []

    def answer(_: httpx.Request) -> httpx.Response:
        found = left.pop(0)
        if isinstance(found, Exception):
            raise found
        return found

    source = Alpaca(KEYS, httpx.MockTransport(answer), clock=lambda: NOW, sleep=slept.append)
    return source, slept


def test_every_request_for_stocks_follows_the_rules(fake: Fake) -> None:
    source = fake.source()
    for adjustment in (SPLIT, ALL):
        source.stock_bars(["AA", "BB"], START, NOW.date(), adjustment)
    source.events(["AA"])
    source.crypto_bars("BTC/USD", START, NOW.date())
    for request in fake.asked:
        params = request.url.params
        assert request.method == "GET"
        assert request.url.host == "data.alpaca.markets"
        assert "asof" not in params
        assert not any(key in str(request.url) for key in KEYS)
        assert request.headers["APCA-API-KEY-ID"] == KEYS[0]
        if "/stocks/" in request.url.path:
            assert params["feed"] == "sip"
            assert params["adjustment"] in ("split", "all")
        else:
            assert "feed" not in params
        if "/bars" in request.url.path:
            assert datetime.fromisoformat(params["end"]) <= NOW - timedelta(minutes=20)
    with pytest.raises(ValueError, match="adjustment"):
        source.stock_bars(["AA"], START, NOW.date(), "raw")


def test_all_pages_are_read(fake: Fake) -> None:
    bars = fake.source().stock_bars(["AA", "BB"], START, NOW.date(), SPLIT)
    assert len(fake.asked) == 4  # 24 bars, 7 on a page
    assert {name: len(days) for name, days in bars.items()} == {"AA": 12, "BB": 12}
    assert min(bars["AA"]) == START


def test_one_bad_page_makes_the_set_fail(fake: Fake) -> None:
    fake.broken_after = 2
    with pytest.raises(SourceError, match="status 500"):
        fake.source().stock_bars(["AA", "BB"], START, NOW.date(), SPLIT)


def test_pages_without_an_end() -> None:
    page = {"bars": {}, "next_page_token": "x"}
    source, _ = answering(httpx.Response(200, json=page), httpx.Response(200, json=page))
    with pytest.raises(SourceError, match="do not end"):
        source.stock_bars(["AA"], START, NOW.date(), SPLIT)


def test_when_limited_it_waits_and_then_stops() -> None:
    good = httpx.Response(200, json={"bars": {}, "next_page_token": None})
    source, slept = answering(httpx.Response(429), httpx.Response(429), good)
    assert source.stock_bars(["AA"], START, NOW.date(), SPLIT) == {"AA": {}}
    assert [seconds for seconds in slept if seconds > 1] == [30, 120]
    source, slept = answering(*[httpx.Response(429)] * 4)
    with pytest.raises(StoppedError, match="status 429"):
        source.stock_bars(["AA"], START, NOW.date(), SPLIT)
    assert [seconds for seconds in slept if seconds > 1] == [30, 120, 600]


@pytest.mark.parametrize(
    ("answer", "words"),
    [
        (httpx.Response(401, text="secret"), "status 401"),
        (httpx.Response(302, headers={"location": "https://example.invalid"}), "status 302"),
        (httpx.Response(200, text="secret"), "not the expected content"),
        (httpx.Response(200, json=["secret"]), "not the expected content"),
        (httpx.Response(200, json={"bars": {"AA": [{"t": "secret"}]}}), "not the expected content"),
        (httpx.Response(200, json={"bars": {"ZZ": [{}]}}), "not the expected content"),
        (httpx.ReadTimeout("secret"), "timeout"),
        (httpx.ConnectError("secret"), "no connection"),
    ],
)
def test_an_error_has_nothing_of_the_answer(answer: httpx.Response | Exception, words: str) -> None:
    source, _ = answering(answer)
    with pytest.raises(SourceError, match=words) as error:
        source.stock_bars(["AA"], START, NOW.date(), SPLIT)
    assert "secret" not in str(error.value)


def actions(**parts: list[dict[str, Any]]) -> Alpaca:
    page = {"corporate_actions": parts, "next_page_token": None}
    return answering(httpx.Response(200, json=page))[0]


def test_events() -> None:
    day = {"ex_date": "2026-03-02"}
    source = actions(
        cash_dividends=[
            {"symbol": "AA", **day, "rate": 0.25, "payable_date": "2026-03-20"},
            {"symbol": "AA", **day, "rate": 0.5, "special": True},
            {"symbol": "AA", "ex_date": "2026-04-02", "rate": 1, "special": True},
        ],
        forward_splits=[{"symbol": "AA", **day, "new_rate": 4, "old_rate": 1}],
        reverse_splits=[
            {"symbol": "OLD", "new_symbol": "BB", **day, "new_rate": 1, "old_rate": 10}
        ],
        spin_offs=[
            {"source_symbol": "AA", "new_symbol": "BB", **day, "source_rate": 4, "new_rate": 1}
        ],
        stock_dividends=[{"symbol": "BB", **day, "rate": 1.05}],
    )
    march, april = date(2026, 3, 2), date(2026, 4, 2)
    assert source.events(["AA", "BB", "CC"]) == {
        "AA": [
            Event("dividend_pay", date(2026, 3, 20), 0.25, "USD"),
            Event("ex_dividend", march, 0.75, "USD"),  # both of the day
            Event("ex_dividend", april, 1, "USD", regular=False),
            Event("spin_off", march, 0.25, None),
            Event("split", march, 4, None),
        ],
        "BB": [Event("split", march, 0.1, None), Event("stock_dividend", march, 1.05, None)],
        "CC": [],
    }


@pytest.mark.parametrize(
    "row",
    [
        {"rate": 1},
        {"rate": 0, "ex_date": "2026-03-02"},
        {"rate": None, "ex_date": "2026-03-02"},
        {"rate": "nan", "ex_date": "2026-03-02"},
    ],
)
def test_an_event_that_cannot_be_read_is_not_left_out_in_silence(row: dict[str, Any]) -> None:
    good = {"symbol": "BB", "rate": 1, "ex_date": "2026-03-02"}
    found = actions(cash_dividends=[{"symbol": "AA", **row}, good]).events(["AA", "BB"])
    assert found["AA"] is None
    assert found["BB"] == [Event("ex_dividend", date(2026, 3, 2), 1, "USD")]


def test_dividends_of_a_day_in_two_currencies_are_not_added() -> None:
    day = {"symbol": "AA", "ex_date": "2026-03-02", "rate": 1}
    assert actions(cash_dividends=[day, {**day, "currency": "CAD"}]).events(["AA"]) == {"AA": None}


def test_an_unknown_part_of_the_answer_is_an_error() -> None:
    with pytest.raises(SourceError, match="not the expected content"):
        actions(new_things=[{"symbol": "AA"}]).events(["AA"])


# --- a company that changed its symbol

CHANGE = {
    "old_symbol": "OLD",
    "new_symbol": "AA",
    "old_cusip": "C-OLD",
    "new_cusip": "C-NEW",
    "process_date": "2026-06-01",
}


def paid(symbol: str, day: str, cusip: str | None, rate: float = 1, **more: Any) -> dict[str, Any]:
    return {"symbol": symbol, "ex_date": day, "cusip": cusip, "rate": rate, **more}


def renamed(
    old: list[dict[str, Any]],
    new: list[dict[str, Any]] | None = None,
    changes: list[dict[str, Any]] | None = None,
) -> tuple[Alpaca, list[Any]]:
    asked: list[Any] = []

    def answer(request: httpx.Request) -> httpx.Response:
        params = request.url.params
        asked.append((params["symbols"], "name_change" in params["types"]))
        parts: dict[str, Any] = {"cash_dividends": old}
        if "name_change" in params["types"]:
            names = [CHANGE] if changes is None else changes
            parts = {"cash_dividends": new or [], "name_changes": names}
        return httpx.Response(200, json={"corporate_actions": parts, "next_page_token": None})

    source = Alpaca(KEYS, httpx.MockTransport(answer), clock=lambda: NOW, sleep=lambda _: None)
    return source, asked


def amounts(source: Alpaca, symbol: str = "AA") -> dict[str, float] | None:
    events = source.events(["AA", "BB"])[symbol]
    return None if events is None else {str(event.day): event.amount for event in events}


def test_dividends_with_the_old_symbol_are_used() -> None:
    source, asked = renamed(
        [paid("OLD", "2026-02-02", "C-OLD"), paid("OLD", "2026-05-29", "C-OLD", 2)],
        [paid("AA", "2026-08-03", "C-NEW", 3)],
    )
    assert amounts(source) == {"2026-02-02": 1, "2026-05-29": 2, "2026-08-03": 3}
    assert asked == [("AA,BB", True), ("OLD", False)]
    assert source.from_old_symbols == 2


@pytest.mark.parametrize(
    "row",
    [
        paid("OLD", "2026-02-02", "C-OTHER"),  # another company with that symbol
        paid("OLD", "2026-02-02", None),
        paid("OLD", "2026-06-01", "C-OLD"),  # not before the change
        paid("OLD", "2026-07-01", "C-OLD"),
        paid("ELSE", "2026-02-02", "C-OLD"),
    ],
)
def test_other_items_of_the_old_symbol_are_not_used(row: dict[str, Any]) -> None:
    source, _ = renamed([row])
    assert (amounts(source), source.from_old_symbols) == ({}, 0)


@pytest.mark.parametrize("cusip", ["C-OLD", None])
def test_a_dividend_in_both_answers_counts_once(cusip: str | None) -> None:
    source, _ = renamed([paid("OLD", "2026-02-02", "C-OLD")], [paid("AA", "2026-02-02", cusip)])
    assert amounts(source) == {"2026-02-02": 1}


def test_two_dividends_of_a_day_with_the_old_symbol_are_added() -> None:
    row = paid("OLD", "2026-02-02", "C-OLD")
    source, _ = renamed([row, {**row, "special": True}], changes=[CHANGE, CHANGE])
    assert amounts(source) == {"2026-02-02": 2}


def test_a_symbol_of_ours_can_be_an_old_one() -> None:
    """BB was the symbol of AA before."""
    source, _ = renamed(
        [paid("BB", "2026-02-02", "C-OLD"), paid("BB", "2026-08-03", "C-BB")],
        [paid("BB", "2026-08-03", "C-BB")],
        [{**CHANGE, "old_symbol": "BB"}],
    )
    assert amounts(source) == {"2026-02-02": 1}
    assert amounts(source, "BB") == {"2026-08-03": 1}


@pytest.mark.parametrize("change", [{"process_date": None}, {"process_date": "x"}])
def test_a_change_that_cannot_be_read_keeps_the_symbol_as_it_was(change: dict[str, Any]) -> None:
    source, _ = renamed([], changes=[{**CHANGE, **change}])
    assert amounts(source) is None
    assert amounts(source, "BB") == {}


def test_an_old_item_that_cannot_be_read_is_not_left_out_in_silence() -> None:
    source, _ = renamed([paid("OLD", "2026-02-02", "C-OLD", 0)])
    assert amounts(source) is None


@pytest.mark.parametrize("change", [{"old_cusip": None}, {"new_symbol": "ZZ"}])
def test_without_a_usable_change_nothing_more_is_asked(change: dict[str, Any]) -> None:
    source, asked = renamed([], changes=[{**CHANGE, **change}])
    assert amounts(source) == {}
    assert len(asked) == 1
