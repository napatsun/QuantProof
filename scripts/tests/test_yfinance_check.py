"""All prices are made up. Nothing here uses the network or needs yfinance."""

from datetime import UTC, date, datetime

import pandas as pd
import pytest
from spikes import yfinance_check as check

SESSION = date(2026, 12, 21)


def utc(text: str) -> datetime:
    return datetime.fromisoformat(text).replace(tzinfo=UTC)


@pytest.mark.parametrize(
    ("exchange", "now", "expected"),
    [
        pytest.param("XNYS", "2026-12-22T20:59", "2026-12-21", id="before the US close"),
        pytest.param("XNYS", "2026-12-22T21:10", "2026-12-21", id="closed but not settled"),
        pytest.param("XNYS", "2026-12-22T21:30", "2026-12-22", id="after the US close"),
        pytest.param("XNYS", "2026-07-01T20:30", "2026-07-01", id="summer time"),
        pytest.param("XNYS", "2026-12-20T12:00", "2026-12-18", id="weekend"),
        pytest.param("XNYS", "2026-12-24T18:29", "2026-12-23", id="before the early close"),
        pytest.param("XNYS", "2026-12-24T18:30", "2026-12-24", id="after the early close"),
        pytest.param("XNYS", "2026-12-25T22:00", "2026-12-24", id="US holiday"),
        pytest.param("XBKK", "2026-12-22T09:29", "2026-12-21", id="before the Thai close"),
        pytest.param("XBKK", "2026-12-22T10:00", "2026-12-22", id="after the Thai close"),
        pytest.param("XBKK", "2026-12-25T10:00", "2026-12-25", id="Thailand is open on 25 Dec"),
        pytest.param("XBKK", "2026-12-31T12:00", "2026-12-30", id="Thai holiday"),
    ],
)
def test_last_completed_session(exchange: str, now: str, expected: str) -> None:
    assert str(check.last_completed_session(exchange, utc(now))) == expected


def test_other_symbols_have_their_own_last_finished_day() -> None:
    now = utc("2026-12-22T21:45")  # 16:45 in New York
    assert str(check.expected_extra_date("SPY", now)) == "2026-12-22"
    assert str(check.expected_extra_date("GC=F", now)) == "2026-12-21"
    assert str(check.expected_extra_date("BTC-USD", now)) == "2026-12-21"


def bars(**changes: float) -> pd.DataFrame:
    """Two sessions with made-up prices. The changes apply to the last one."""
    good = {"Open": 10.0, "High": 12.0, "Low": 9.0, "Close": 11.0, "Adj Close": 11.0}
    index = pd.DatetimeIndex(["2026-12-18", SESSION], tz="America/New_York")
    return pd.DataFrame(
        [good, good | {name.replace("_", " "): changes[name] for name in changes}], index
    )


def test_a_valid_bar_is_complete() -> None:
    assert check.bar_problem(bars(), SESSION) is None


@pytest.mark.parametrize(
    ("frame", "reason"),
    [
        pytest.param(None, "no data returned", id="nothing"),
        pytest.param(bars().iloc[:0], "no data returned", id="empty"),
        pytest.param(bars().iloc[:1], "last bar 2026-12-18", id="stale bar"),
        pytest.param(bars(Close=float("nan")), "missing", id="missing price"),
        pytest.param(bars(Low=0), "zero or negative", id="zero price"),
        pytest.param(bars(High=8), "high is below low", id="high below low"),
    ],
)
def test_an_invalid_bar_is_not_complete(frame: pd.DataFrame | None, reason: str) -> None:
    assert reason in str(check.bar_problem(frame, SESSION))


def test_an_unfinished_later_bar_does_not_count() -> None:
    assert "last bar 2026-12-18" in str(
        check.bar_problem(bars().set_index(pd.DatetimeIndex(["2026-12-18", "2026-12-22"])), SESSION)
    )


def test_an_interest_rate_may_be_zero() -> None:
    zero = bars(Open=0, High=0, Low=0, Close=0, Adj_Close=0)
    assert check.bar_problem(zero, SESSION, is_rate=True) is None
    assert check.bar_problem(zero, SESSION) is not None


def test_suspicious_bars_are_flagged() -> None:
    assert not check.is_suspicious(bars(), SESSION)
    assert check.is_suspicious(bars(Close=13), SESSION)  # outside high and low
    assert check.is_suspicious(bars(Open=30, High=30, Low=30, Close=30), SESSION)  # a jump


@pytest.mark.parametrize(("part", "expected"), [(492, False), (493, True), (0, False)])
def test_target_is_98_percent_without_rounding_up(part: int, expected: bool) -> None:
    assert check.reaches_target(part, 503) is expected
    assert not check.reaches_target(0, 0)
    assert check.percent(97_999, 100_000) == 97.99


# ---------- Counting days ----------


def result(session: str, complete: int = 100, status: str = "complete") -> check.Record:
    return {"session": session, "status": status, "us": {"total": 100, "complete": complete}}


def count(runs: list[check.Record], latest: str) -> tuple[list[str], tuple[int, int]]:
    days = check.day_results(runs, date.fromisoformat(latest))
    return [state for _, state in days], check.streaks(days)


FIVE = ["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-28"]


def test_five_in_a_row_across_the_holiday() -> None:
    assert count([result(day) for day in FIVE], "2026-12-28") == (["pass"] * 5, (5, 5))


def test_a_repeated_session_adds_no_day() -> None:
    runs = [result("2026-12-21"), result("2026-12-21"), result("2026-12-21")]
    assert count(runs, "2026-12-21") == (["pass"], (1, 1))


def test_the_first_result_counts_even_if_a_later_run_is_better() -> None:
    assert count([result("2026-12-21", 97), result("2026-12-21")], "2026-12-21")[0] == ["fail"]


def test_a_failed_day_stays_visible_and_starts_the_count_again() -> None:
    runs = [result(day, 97 if day == "2026-12-23" else 100) for day in FIVE]
    assert count(runs, "2026-12-28") == (["pass", "pass", "fail", "pass", "pass"], (2, 2))


def test_a_missed_session_breaks_the_row_but_the_latest_can_still_be_done() -> None:
    runs = [result("2026-12-21"), result("2026-12-23")]
    assert count(runs, "2026-12-24") == (["pass", "missed", "pass", "to do"], (1, 1))


def test_an_interrupted_run_is_not_a_result() -> None:
    assert count([result("2026-12-21", status="interrupted")], "2026-12-21") == ([], (0, 0))


# ---------- Rate limits ----------


def test_backs_off_and_then_stops_asking() -> None:
    slept: list[float] = []
    asked: list[str] = []

    def always_limited(symbol: str) -> None:
        asked.append(symbol)
        raise check.RateLimitedError

    fetcher = check.Fetcher(sleep=slept.append, workers=1)
    symbols = [f"S{number}" for number in range(120)]
    found, failed = fetcher.fetch(symbols, always_limited)
    assert slept == [30, 120, 600]
    assert asked == ["S0"] * 4  # the first try and one after each wait
    assert fetcher.gave_up
    assert not found
    assert failed == dict.fromkeys(symbols, "rate limited")


def test_only_the_limited_symbols_are_asked_again() -> None:
    slept: list[float] = []
    asked: list[str] = []

    def limited_once(symbol: str) -> str:
        asked.append(symbol)
        if symbol == "S1" and asked.count("S1") == 1:
            raise check.RateLimitedError
        if symbol == "S2":
            raise ValueError("a message that must not be shown")
        return symbol

    fetcher = check.Fetcher(sleep=slept.append, workers=1)
    found, failed = fetcher.fetch([f"S{number}" for number in range(60)], limited_once)
    assert slept == [30, 2]  # one back-off, then the pause between two batches
    assert asked.count("S0") == 1
    assert len(found) == 59
    assert failed == {"S2": "error: ValueError"}
    assert not fetcher.gave_up


# ---------- SET50 and reference lists ----------


def test_a_loss_is_not_missing_data() -> None:
    assert check.pe_state({"trailingPE": 5.0, "trailingEps": 2.0}) == "data"
    assert check.pe_state({"trailingEps": -1.0}) == "not applicable"
    assert check.pe_state({"trailingEps": 2.0}) == "no data"
    assert check.pe_state({}) == "no data"


def test_an_unknown_dividend_is_not_zero() -> None:
    assert check.dividend_state({}, [date(2026, 5, 1)], SESSION) == "data"
    assert check.dividend_state({"dividendRate": 0}, [], SESSION) == "not applicable"
    assert check.dividend_state({}, [], SESSION) == "no data"
    assert check.dividend_state({"dividendRate": 1.0}, [date(2024, 5, 1)], SESSION) == "no data"


def test_ex_dividend_date() -> None:
    recent, old = utc("2026-05-01T00:00").timestamp(), utc("2024-05-01T00:00").timestamp()
    assert check.ex_date_state({"exDividendDate": recent}, "data", SESSION) == "data"
    assert check.ex_date_state({"exDividendDate": old}, "data", SESSION) == "no data"
    assert check.ex_date_state({}, "data", SESSION) == "no data"
    assert check.ex_date_state({}, "not applicable", SESSION) == "not applicable"


def test_reference_lists() -> None:
    before = check.read_list(check.REFERENCE / "sp500.csv", date(2026, 12, 18))
    after = check.read_list(check.REFERENCE / "sp500.csv", SESSION)
    assert set(after) - set(before) == {"LNG", "ROIV"}
    assert set(before) - set(after) == {"ARE", "MOS"}
    assert len(after) == len(set(after)) == 503  # 500 companies, some with two share classes
    assert len(check.read_list(check.REFERENCE / "set50.csv", SESSION)) == 50
    assert not check.read_list(check.REFERENCE / "set50.csv", date(2027, 1, 4))
    assert check.yahoo_us("BRK.B") == "BRK-B"
    assert check.yahoo_th("PTT") == "PTT.BK"
