"""The price jobs on a real Postgres with a made-up Alpaca. No value in here is real."""

import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import Engine, create_engine, make_url, text

from pipelines.cli import main
from pipelines.jobs import cli, prices, trial
from pipelines.jobs._days import finished_sessions, last_finished_day
from pipelines.jobs._report import WARNING, Report
from pipelines.jobs._runs import JobError, one_at_a_time
from pipelines.jobs.prices import ingest_btc, ingest_prices
from pipelines.jobs.reference import ingest_assets, ingest_reference
from pipelines.jobs.valuations import calculate
from pipelines.tests.fake_alpaca import Fake, Stock
from pipelines.tests.test_ingest import members, query, runs, scalars

EVENING = datetime(2026, 12, 16, 23, tzinfo=UTC)  # a Wednesday, after the close
TODAY = EVENING.date()
START = date(2025, 6, 2)
COIN_START = date(2026, 11, 1)
FUNDS = ("SPY", "TLT", "GLD", "SLV")
BARS = (
    "SELECT symbol, date::text, open, high, low, close, adj_close, volume, p.source, quality_flag "
    "FROM prices_daily p JOIN instruments i ON i.id = instrument_id ORDER BY 1, 2"
)
EVENTS = (
    "SELECT symbol, type, event_date::text, amount FROM corporate_events "
    "JOIN instruments i ON i.id = instrument_id ORDER BY 1, 2, 3"
)

type Ingest = Callable[..., Report]


@pytest.fixture
def fake() -> Fake:
    names = ("AA", "BB", *FUNDS)
    stocks = {name: Stock(START, 50 + 10 * n) for n, name in enumerate(names)}
    stocks["BTC/USD"] = Stock(COIN_START, 1000)
    return Fake(EVENING, stocks)


@pytest.fixture
def ready(database: Engine, tmp_path: Path) -> Engine:
    """Two companies, the four funds and the coin."""
    file = members(tmp_path / "a.csv", "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,")
    with one_at_a_time(database) as connection:
        ingest_reference(connection, file)
        ingest_assets(connection, cli.REFERENCE / "assets.csv")
    return database


@pytest.fixture
def ingest(ready: Engine, fake: Fake) -> Ingest:
    def run(job: Callable[..., Report] = ingest_prices) -> Report:
        with one_at_a_time(ready) as connection:
            if job is calculate:
                return calculate(connection, fake.now.date())
            return job(connection, fake.source(), fake.now)

    return run


def bars(engine: Engine, symbol: str) -> dict[str, Any]:
    return {row.date: row for row in query(engine, BARS) if row.symbol == symbol}


def closes(engine: Engine, symbol: str, column: str = "close") -> dict[str, float]:
    return {day: getattr(row, column) for day, row in bars(engine, symbol).items()}


def after(days: int) -> datetime:
    return EVENING + timedelta(days=days)


# --- days that are over


def test_days_that_are_over() -> None:
    def last(*moment: int) -> str:
        return str(finished_sessions(datetime(*moment, tzinfo=UTC))[-1])  # type: ignore[arg-type, misc]

    assert last(2026, 12, 16, 20, 59) == "2026-12-15"  # open
    assert last(2026, 12, 16, 21, 59) == "2026-12-15"  # closed for less than an hour
    assert last(2026, 12, 16, 22, 0) == "2026-12-16"
    assert last(2026, 7, 15, 21, 0) == "2026-07-15"  # summer time
    assert last(2026, 11, 26, 23, 0) == "2026-11-25"  # Thanksgiving
    assert last(2026, 11, 27, 18, 59) == "2026-11-25"  # a half day closes at 18:00 UTC
    assert last(2026, 11, 27, 19, 0) == "2026-11-27"
    assert last_finished_day(datetime(2026, 12, 16, 23, 59, tzinfo=UTC)) == date(2026, 12, 15)
    assert last_finished_day(datetime(2026, 12, 17, 0, 19, tzinfo=UTC)) == date(2026, 12, 15)
    assert last_finished_day(datetime(2026, 12, 17, 0, 20, tzinfo=UTC)) == date(2026, 12, 16)


@pytest.mark.parametrize(
    ("during", "later", "day"),
    [
        (datetime(2026, 12, 16, 16, tzinfo=UTC), EVENING, "2026-12-16"),
        (datetime(2026, 12, 16, 21, 30, tzinfo=UTC), EVENING, "2026-12-16"),
        (
            datetime(2026, 11, 27, 17, tzinfo=UTC),  # a half day
            datetime(2026, 11, 27, 19, 30, tzinfo=UTC),
            "2026-11-27",
        ),
    ],
)
@pytest.mark.parametrize("first_run", [True, False])
def test_a_run_while_the_market_is_open(
    ready: Engine,
    fake: Fake,
    ingest: Ingest,
    during: datetime,
    later: datetime,
    day: str,
    first_run: bool,
) -> None:
    """The source sends a bar of today that is not final. The next run gets the real close."""
    if not first_run:
        fake.now = during - timedelta(days=5)
        ingest()
    fake.now = during
    report = ingest()
    assert report.run.status == "succeeded"
    assert day not in bars(ready, "AA")
    assert day not in bars(ready, "SPY")
    fake.now = later
    ingest()
    stock = fake.stocks["AA"]
    assert closes(ready, "AA")[day] == fake.close("AA", stock, date.fromisoformat(day))
    sessions = [str(d) for d in finished_sessions(later) if d >= START]
    assert list(bars(ready, "AA")) == sessions


# --- runs again


def test_a_second_run_changes_nothing(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["AA"].dividends = {date(2026, 3, 2): 0.5}
    report = ingest()
    sessions = [d for d in finished_sessions(EVENING) if d >= START]
    assert (report.run.status, report.run.expected, report.run.received) == ("succeeded", 6, 6)
    assert report.run.data_through == TODAY
    before = query(ready, BARS), query(ready, EVENTS)
    assert len(before[0]) == 6 * len(sessions)
    asked = len(fake.asked)
    report = ingest()
    assert (query(ready, BARS), query(ready, EVENTS)) == before
    assert "rows added, changed or deleted: 0" in " ".join(report.facts)
    assert len(fake.asked) - asked == 3  # events and two kinds of prices of a few days
    assert runs(ready)[-1] == ("prices", "alpaca", "succeeded", 6, 6, None)


def test_three_days_later_nothing_is_missing(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    ingest()
    fake.now = after(5)  # three sessions
    asked = len(fake.asked)
    ingest()
    assert len(fake.asked) - asked == 3
    expected = [str(d) for d in finished_sessions(fake.now) if d >= START]
    assert list(bars(ready, "AA")) == list(bars(ready, "SPY")) == expected


@pytest.mark.parametrize("what", ["split", "dividend", "spin_off"])
def test_a_new_event_replaces_the_whole_history(
    ready: Engine, fake: Fake, ingest: Ingest, what: str
) -> None:
    ingest()
    before, others = closes(ready, "AA", "adj_close"), closes(ready, "BB", "adj_close")
    fake.now = after(2)
    day, stock = fake.now.date(), fake.stocks["AA"]
    if what == "split":
        stock.splits[day] = 4
        stock.level /= 4
    elif what == "dividend":
        stock.dividends[day] = 2
    else:
        stock.spin_offs[day] = 0.1
    report = ingest()
    assert "whole histories: 1," in " ".join(report.facts)
    now = closes(ready, "AA", "adj_close")
    assert len(now) == len(before) + 2
    ratios = {round(now[d] / price, 6) for d, price in before.items()}
    assert len(ratios) == 1  # every day changed in the same way
    assert ratios != {1.0}
    assert closes(ready, "BB", "adj_close").items() >= others.items()
    assert not any(row.quality_flag for row in query(ready, BARS))


def test_an_event_that_the_source_adds_later(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    """Its ex-date is weeks ago, so the prices of the last days did not change."""
    ingest()
    before = closes(ready, "AA", "adj_close")
    fake.stocks["AA"].dividends[date(2026, 9, 1)] = 2
    ingest()
    now = closes(ready, "AA", "adj_close")
    assert now["2026-08-31"] < before["2026-08-31"]
    assert now["2026-09-01"] == before["2026-09-01"]


# --- failures keep what was there


def test_a_failure_in_the_middle_keeps_everything(
    ready: Engine, fake: Fake, ingest: Ingest
) -> None:
    ingest()
    before = query(ready, BARS), query(ready, EVENTS)
    fake.now = after(2)
    fake.stocks["AA"].dividends[TODAY] = 2
    for good in range(1, 5):  # events, two for the last days, two for the history
        fake.broken_after = len(fake.asked) + good
        assert ingest().run.status in ("failed", "partial")
        rows = [row for row in query(ready, BARS) if row.symbol == "AA"]
        assert rows == [row for row in before[0] if row.symbol == "AA"]
        assert query(ready, EVENTS) == before[1]
    fake.broken_after = None
    assert ingest().run.status == "succeeded"
    assert len(query(ready, EVENTS)) == 2


def test_the_other_symbols_are_saved(
    ready: Engine, fake: Fake, ingest: Ingest, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prices, "FEW", 1)
    fake.broken = {"'symbols': 'BB'": 500}
    report = ingest()
    assert (report.run.status, report.run.received) == ("partial", 5)
    assert report.codes["NOT_READ"] == ["BB status 500"]
    assert len(bars(ready, "AA")) > 300
    assert bars(ready, "BB") == {}
    assert "BB" not in runs(ready)[-1][5]
    fake.broken = {}
    assert ingest().run.status == "succeeded"


def test_a_refused_key_stops_at_once(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.broken = {"alpaca": 403}
    report = ingest()
    assert len(fake.asked) == 1
    assert report.run.status == "failed"
    assert "stopped: status 403" in str(report.run.error)
    assert report.count("NOT_ASKED") == 6
    assert query(ready, BARS) == []


BAD = [{"c": 0}, {"o": -1.0}, {"h": 1.0}, {"l": None}, {"c": "x"}]


@pytest.mark.parametrize("bad", BAD)
def test_a_rejected_row_keeps_the_good_one(
    ready: Engine, fake: Fake, ingest: Ingest, bad: dict[str, Any]
) -> None:
    ingest()
    before = bars(ready, "AA")
    fake.now = after(1)
    fake.stocks["AA"].changes[TODAY] = bad
    report = ingest()
    assert report.count("BAD_PRICE") + report.count("HIGH_BELOW_LOW") == 1
    now = bars(ready, "AA")
    assert now.items() >= before.items()
    assert len(now) == len(before) + 1


def test_a_day_that_disappears_stays(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    ingest()
    before = bars(ready, "AA")
    fake.now = after(1)
    fake.stocks["AA"].missing.add(TODAY)
    assert ingest().run.status == "succeeded"
    assert bars(ready, "AA").items() >= before.items()


@pytest.mark.parametrize("bad", [True, False])
def test_a_shorter_history_changes_nothing(
    ready: Engine, fake: Fake, ingest: Ingest, bad: bool
) -> None:
    """After a dividend the whole history is read, and one good day of ours is not in it."""
    ingest()
    before = bars(ready, "AA"), query(ready, EVENTS)
    fake.now = after(1)
    stock = fake.stocks["AA"]
    stock.dividends[fake.now.date()] = 2
    if bad:
        stock.changes[date(2026, 3, 2)] = {"c": 0}
    else:
        stock.missing.add(date(2026, 3, 2))
    report = ingest()
    assert (report.run.status, report.count("HISTORY_SHORTER")) == ("partial", 1)
    assert (bars(ready, "AA"), query(ready, EVENTS)) == before
    stock.changes, stock.missing = {}, set()
    assert ingest().run.status == "succeeded"
    assert len(bars(ready, "AA")) == len(before[0]) + 1


def test_a_split_that_is_not_in_the_events(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    """The price would be after the split and the number of shares before it."""
    ingest()
    before = bars(ready, "AA")
    fake.now = after(1)
    day, stock = fake.now.date(), fake.stocks["AA"]
    stock.splits[day], stock.unlisted = 4, {day}
    stock.level /= 4
    report = ingest()
    assert (report.run.status, report.count("SPLIT_NOT_LISTED")) == ("partial", 1)
    assert bars(ready, "AA") == before
    stock.unlisted = set()
    assert ingest().run.status == "succeeded"
    assert len(bars(ready, "AA")) == len(before) + 1


def test_a_split_that_was_announced_before(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    stock, day = fake.stocks["AA"], after(1).date()
    stock.splits[day] = 4
    ingest()
    assert [tuple(row) for row in query(ready, EVENTS)] == [("AA", "split", str(day), 4)]
    before = closes(ready, "AA")
    fake.now = after(1)
    assert ingest().run.status == "succeeded"
    now = closes(ready, "AA")
    assert len(now) == len(before) + 1
    assert now[str(TODAY)] == pytest.approx(before[str(TODAY)] / 4)


def test_events_that_disappear_stay(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    stock = fake.stocks["AA"]
    stock.dividends = {date(2026, 3, 2): 1.0, date(2026, 6, 1): 1.0, date(2027, 1, 4): 1.0}
    ingest()
    before = query(ready, EVENTS)
    stock.unlisted = {date(2026, 3, 2), date(2027, 1, 4)}
    report = ingest()
    assert report.count("EVENTS_FEWER") == 1
    assert query(ready, EVENTS) == before
    stock.unlisted = {date(2027, 1, 4)}  # not paid yet, so it can be taken back
    assert ingest().count("EVENTS_FEWER") == 0
    assert len(query(ready, EVENTS)) == len(before) - 2


# --- quality


def test_flags_and_missing_days(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    stock = fake.stocks["AA"]
    level = stock.level
    stock.changes = {
        date(2026, 3, 2): {"o": level * 1.2},
        date(2026, 4, 1): {"h": level * 2, "o": level * 2, "c": level * 2, "l": level * 1.9},
        date(2026, 12, 15): {"o": level * 2, "h": level * 2, "c": level * 2, "l": level * 2.1},
        date(2026, 12, 14): {"h": level * 2, "c": level * 1.8, "l": level * 2},
    }
    stock.missing = {date(2026, 5, 1)}
    for _ in range(2):  # the flags stay
        report = ingest()
        assert report.run.status == "succeeded"
        flags = {day: row.quality_flag for day, row in bars(ready, "AA").items()}
        assert {day: flag for day, flag in flags.items() if flag} == {
            "2026-03-02": 1,
            "2026-04-01": 2,
            "2026-04-02": 2,  # and back
            "2026-12-14": 3,
        }
        assert report.codes["MISSING_DAY"] == ["AA 2026-05-01", "AA 2026-12-15"]
    assert report.codes["QUALITY_FLAG_1"] == ["AA 2026-03-02"]


GONE = date(2026, 5, 1)
GAPS = "SELECT gap_start, attempts FROM data_gaps WHERE kind = 'price' ORDER BY gap_start"


def gap_rows(engine: Engine) -> list[tuple[date, int]]:
    return [(row.gap_start, row.attempts) for row in query(engine, GAPS)]


def windows(fake: Fake) -> list[tuple[str, str, str]]:
    """The requests for old days in the last run: not the newest week, not a whole history."""
    found = []
    for request in fake.asked:
        start = request.url.params.get("start", "")[:10]
        if request.url.path.endswith("/bars") and "2026-02-01" < start < "2026-11-01":
            found.append((request.url.params["symbols"], start, request.url.params["end"][:10]))
    fake.asked.clear()
    return found


def test_a_missing_day_is_asked_again_for_a_month(
    ready: Engine, fake: Fake, ingest: Ingest
) -> None:
    fake.stocks["AA"].missing = {GONE}
    ingest()
    assert gap_rows(ready) == [(GONE, 0)]
    fake.asked.clear()
    asked = []
    for days in range(45):
        fake.now = after(days)
        report = ingest()
        assert report.run.status == "succeeded"
        assert report.codes["MISSING_DAY"] == ["AA 2026-05-01"]  # also after it was given up
        if found := windows(fake):
            assert found == [("AA", "2026-04-24", "2026-05-09")] * 2  # both kinds of prices
            asked.append(days)
    assert asked == [1, 3, 7, 14, 30]
    assert gap_rows(ready) == [(GONE, 5)]
    assert "not asked again any more: 1" in "\n".join(report.facts)


def test_a_run_that_comes_late_asks_once(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["AA"].missing = {GONE}
    ingest()
    fake.asked.clear()
    for days, count in ((10, 2), (11, 0), (14, 2), (60, 2), (61, 0)):
        fake.now = after(days)
        ingest()
        assert len(windows(fake)) == count


def test_a_missing_day_that_is_there_later(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    """The result is the same as if the day had never been missing."""
    stock = fake.stocks["AA"]
    level = stock.level
    prices = {"o": level * 2, "h": level * 2, "l": level * 2, "c": level * 2}
    stock.changes = {day: prices for day in (GONE, date(2026, 5, 4), date(2026, 5, 5))}
    ingest()
    good = bars(ready, "AA")
    assert (good["2026-05-01"].quality_flag, good["2026-05-04"].quality_flag) == (2, 0)
    with ready.begin() as connection:
        connection.exec_driver_sql("DELETE FROM prices_daily")
    stock.missing = {GONE}
    ingest()
    assert bars(ready, "AA")["2026-05-04"].quality_flag == 2  # the jump is seen a day late
    stock.missing = set()
    fake.now = after(1)
    fake.asked.clear()
    report = ingest()
    assert "missing days asked again: 1, filled: 1" in "\n".join(report.facts)
    assert len(windows(fake)) == 2
    found = bars(ready, "AA")
    del found["2026-12-17"]
    assert found == good
    assert (gap_rows(ready), report.count("MISSING_DAY")) == ([], 0)


def test_a_missing_day_on_another_basis_needs_the_whole_history(
    ready: Engine, fake: Fake, ingest: Ingest
) -> None:
    stock = fake.stocks["AA"]
    stock.missing = {GONE}
    ingest()
    with ready.begin() as connection:  # what was stored is not what the source says now
        connection.exec_driver_sql(
            "UPDATE prices_daily SET adj_close = adj_close * 0.9 WHERE date < '2026-06-01'"
        )
    stock.missing = set()
    fake.now = after(1)
    ingest()
    found = bars(ready, "AA")
    assert "2026-05-01" in found
    assert all(row.adj_close == pytest.approx(row.close) for row in found.values())
    # A symbol without a missing day is not read again.
    assert bars(ready, "BB")["2026-05-01"].adj_close != bars(ready, "BB")["2026-05-01"].close


def test_a_missing_day_that_cannot_be_read_now(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["AA"].missing = {GONE}
    ingest()
    fake.now = after(1)
    fake.broken = {"2026-04-24": 400}
    report = ingest()
    assert (report.run.status, report.count("MISSING_DAY_NOT_READ")) == ("succeeded", 1)
    assert gap_rows(ready) == [(GONE, 0)]
    fake.broken = {}
    ingest()
    assert gap_rows(ready) == [(GONE, 1)]


def test_the_owner_can_ask_for_all_missing_days(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["AA"].missing = {GONE}
    ingest()
    fake.asked.clear()
    ingest(partial(ingest_prices, retry_missing=True))
    assert len(windows(fake)) == 2
    assert gap_rows(ready) == [(GONE, 0)]  # the times that are planned stay


def test_missing_days_near_each_other_are_one_request(
    ready: Engine, fake: Fake, ingest: Ingest
) -> None:
    days = {date(2026, 5, day) for day in range(1, 23)}
    fake.stocks["AA"].missing = fake.stocks["BB"].missing = days
    ingest()
    assert ingest().count("DIVIDEND_GAP") == 0
    fake.now = after(1)
    fake.asked.clear()
    fake.stocks["AA"].missing = {date(2026, 5, 6)}
    ingest()
    assert windows(fake) == [("AA,BB", "2026-04-24", "2026-05-30")] * 2
    assert "2026-05-22" in bars(ready, "AA")
    assert {row.gap_start for row in query(ready, GAPS)} >= {date(2026, 5, 6)}


def test_a_split_that_the_prices_do_not_have_yet(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    ingest()
    fake.now = after(1)
    day, stock = fake.now.date(), fake.stocks["AA"]
    stock.changes[day] = {name: stock.level / 4 for name in ("o", "h", "l", "c")}
    ingest()
    assert bars(ready, "AA")[str(day)].quality_flag == 2


def test_fewer_than_nine_of_ten_is_partial(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    ingest()
    fake.now = after(1)
    fake.stocks["TLT"].missing.add(fake.now.date())
    report = ingest()
    assert (report.run.status, report.run.received) == ("partial", 5)
    assert report.codes["NO_LATEST_BAR"] == ["TLT"]


def test_a_stock_that_left_the_index(
    ready: Engine, fake: Fake, ingest: Ingest, tmp_path: Path
) -> None:
    ingest()
    ingest(calculate)
    assert scalars(ready, "SELECT count(*) FROM valuations_latest") == [2]
    rows = "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,2026-12-16"
    with one_at_a_time(ready) as connection:
        ingest_reference(connection, members(tmp_path / "a.csv", *rows))
    fake.now = after(1)
    assert ingest().run.expected == 5
    assert str(fake.now.date()) in bars(ready, "BB")  # it still trades
    ingest(calculate)
    assert scalars(ready, "SELECT count(*) FROM valuations_latest") == [1]
    fake.stocks["BB"].last = fake.now.date()
    fake.now = after(9)
    report = ingest()  # and now it does not
    assert (report.run.status, report.codes) == ("succeeded", {})


def test_dividends_that_may_be_missing(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    first = START + timedelta(days=30)
    days = [first + timedelta(days=91 * n) for n in range(6)]
    fake.stocks["AA"].dividends = dict.fromkeys(days, 0.5)
    fake.stocks["AA"].unlisted = {days[3]}
    ingest()
    found = query(ready, "SELECT gap_start, gap_end, missing_count, source FROM data_gaps")
    assert [tuple(row) for row in found] == [(days[2], days[4], 1, "alpaca")]
    before = closes(ready, "AA", "adj_close")
    fake.stocks["AA"].unlisted = set()
    ingest()
    assert query(ready, "SELECT 1 FROM data_gaps") == []
    assert closes(ready, "AA", "adj_close") == before


def test_special_dividends_are_not_in_the_rhythm(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    days = [date(2025, 7, 1) + timedelta(days=30 * n) for n in range(5)]
    fake.stocks["AA"].dividends = dict.fromkeys(days, 0.5)
    fake.stocks["AA"].special = {days[2]}
    ingest()
    starts = scalars(ready, "SELECT gap_start FROM data_gaps")
    assert starts == [days[1]]


# --- the coin


def test_btc_has_no_day_that_is_not_over(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    for _ in range(2):
        report = ingest(ingest_btc)
        assert (report.run.status, report.run.data_through) == ("succeeded", date(2026, 12, 15))
        assert len(bars(ready, "BTC/USD")) == 45
    fake.now = datetime(2026, 12, 17, 0, 10, tzinfo=UTC)  # over, but too new to ask for
    ingest(ingest_btc)
    assert "2026-12-16" not in bars(ready, "BTC/USD")
    fake.now = datetime(2026, 12, 19, 1, tzinfo=UTC)  # a Saturday
    ingest(ingest_btc)
    found = bars(ready, "BTC/USD")
    assert len(found) == 48
    day = date(2026, 12, 16)
    assert found[str(day)].close == fake.close("BTC/USD", fake.stocks["BTC/USD"], day)
    assert {(row.volume, row.close == row.adj_close) for row in found.values()} == {(None, True)}


def test_btc_keeps_a_good_day(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["BTC/USD"].missing = {date(2026, 11, 20)}
    assert ingest(ingest_btc).count("MISSING_DAY") == 1
    before = bars(ready, "BTC/USD")
    fake.now = after(1)
    fake.stocks["BTC/USD"].changes = {
        date(2026, 12, 15): {"c": 0},
        date(2026, 12, 16): {"c": 0},
    }
    report = ingest(ingest_btc)
    assert (report.run.status, report.count("BAD_PRICE")) == ("partial", 2)
    assert bars(ready, "BTC/USD") == before


def test_btc_fills_a_missing_day(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    ingest(ingest_btc)
    good = bars(ready, "BTC/USD")
    with ready.begin() as connection:
        connection.exec_driver_sql("DELETE FROM prices_daily")
    coin = fake.stocks["BTC/USD"]
    coin.missing = {date(2026, 11, 20)}
    ingest(ingest_btc)
    ingest()  # the job of the stocks does not touch the days of the coin
    assert gap_rows(ready) == [(date(2026, 11, 20), 0)]
    fake.now = after(1)
    assert ingest(ingest_btc).codes["MISSING_DAY"] == ["BTC/USD 2026-11-20"]
    assert gap_rows(ready) == [(date(2026, 11, 20), 1)]
    coin.missing = set()
    fake.now = after(2)
    assert ingest(ingest_btc).count("MISSING_DAY") == 1  # not due
    fake.now = after(3)
    assert ingest(ingest_btc).count("MISSING_DAY") == 0
    assert bars(ready, "BTC/USD").items() >= good.items()
    assert gap_rows(ready) == []


# --- valuations


def test_valuations(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    with pytest.raises(JobError, match="ingest prices"):
        ingest(calculate)
    split_day = date(2026, 11, 16)
    paid = [START + timedelta(days=30 + 30 * n) for n in range(18)]
    stock = fake.stocks["AA"]
    stock.splits, stock.dividends = {split_day: 4}, dict.fromkeys(paid, 4.0)
    ingest()
    with ready.begin() as connection:
        connection.exec_driver_sql(
            """
            INSERT INTO fundamentals (instrument_id, as_of, shares_outstanding, class_shares,
                eps_ttm, common_equity, source, filed_at, shares_as_of)
            SELECT id, '2026-09-30', 100, 100, 6, 1000, 'sec_edgar', '2026-10-30', '2026-10-20'
            FROM instruments WHERE symbol = 'AA'
            """
        )
    for _ in range(2):
        report = ingest(calculate)
        assert (report.run.status, report.run.received) == ("succeeded", 2)
    assert "rows added, changed or deleted: 0" in " ".join(report.facts)
    assert "the source writes them: AS_PAID" in report.facts
    ours, theirs = query(
        ready,
        "SELECT v.*, symbol FROM valuations_latest v JOIN instruments i ON i.id = instrument_id "
        "ORDER BY symbol",
    )
    close = fake.close("AA", stock, TODAY)
    assert ours.as_of == TODAY
    assert ours.market_cap == ours.class_market_cap == pytest.approx(400 * close)
    assert ours.pe_ttm == pytest.approx(close / 1.5)
    assert ours.pb == pytest.approx(0.4 * close)
    year = [day for day in paid if TODAY - timedelta(days=365) < day <= TODAY]
    total = sum(1 if day < split_day else 4 for day in year)
    assert ours.dividend_yield == pytest.approx(total / close)
    assert ours.beta is not None
    assert (ours.pays_dividend, ours.sources) == (True, ["alpaca", "sec_edgar"])
    assert (theirs.pays_dividend, theirs.dividend_yield, theirs.sources) == (False, 0, ["alpaca"])
    assert theirs.market_cap is None
    assert theirs.notes["market_cap"] == {"empty": "NO_REPORT"}
    fundamentals = scalars(ready, "SELECT shares_outstanding FROM fundamentals")
    assert fundamentals == [100]  # as in the report


def test_the_basis_of_the_dividends(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.pays_adjusted = True
    paid = [START + timedelta(days=30 + 30 * n) for n in range(17)]
    stock = fake.stocks["AA"]
    stock.splits, stock.dividends = {date(2026, 11, 16): 4}, dict.fromkeys(paid[:5], 4.0)
    ingest()
    report = ingest(calculate)
    assert "the source writes them: NOT CLEAR" in report.facts  # fewer than ten
    assert report.codes["dividend_yield empty SPLIT_DIVIDEND_UNCLEAR"] == ["AA"]
    stock.dividends = dict.fromkeys(paid, 4.0)
    ingest()
    assert "the source writes them: ADJUSTED" in ingest(calculate).facts


def test_no_dividend_and_a_gap(ready: Engine, fake: Fake, ingest: Ingest) -> None:
    fake.stocks["AA"].dividends = {date(2025, 6, 9) + timedelta(days=60 * n): 1 for n in range(4)}
    fake.now = datetime(2026, 5, 1, 23, tzinfo=UTC)
    ingest()
    ingest(calculate)
    command = "SELECT dividend_yield, pays_dividend, notes FROM valuations_latest"
    row = query(ready, f"{command} JOIN instruments i ON i.id = instrument_id ORDER BY symbol")[0]
    assert row.dividend_yield > 0
    assert row.pays_dividend is True
    fake.now = datetime(2026, 5, 29, 23, tzinfo=UTC)
    ready_gap = "INSERT INTO data_gaps SELECT id, 'dividend', '2025-12-06', '2026-12-16', 1, 'x' "
    with ready.begin() as connection:
        connection.exec_driver_sql(ready_gap + "FROM instruments WHERE symbol = 'BB'")
    ingest(calculate)
    row = query(ready, f"{command} JOIN instruments i ON i.id = instrument_id ORDER BY symbol")[1]
    assert (row.dividend_yield, row.pays_dividend) == (0, None)
    ((warning,),) = [row.notes["dividend_yield"]["warnings"]]
    assert (warning["code"], warning["args"]["missing"]) == ("DIVIDEND_GAP", 1)


QUARTERS = [date(2025, 7, 1) + timedelta(days=91 * n) for n in range(6)]
SOME = dict.fromkeys(QUARTERS, 0.5)


@pytest.mark.parametrize(
    ("stock", "expected", "pays"),
    [
        (Stock(START, 50, SOME), None, True),
        # Under another symbol: too long ago for DIVIDEND_GAP.
        (Stock(START, 50, SOME, unlisted=set(QUARTERS[:4])), "DIVIDEND_MISMATCH", True),
        (Stock(START, 50, SOME, unlisted=set(QUARTERS)), "DIVIDEND_MISMATCH", None),
        (Stock(START, 50, SOME, splits={date(2026, 8, 3): 4}), None, True),
        (
            Stock(
                *(START, 50, SOME),
                splits={date(2026, 8, 3): 4},
                unlisted=set(QUARTERS[:4]),
            ),
            "DIVIDEND_MISMATCH",
            True,
        ),
        (
            Stock(
                *(START, 50, SOME | {date(2026, 5, 4): 5.0}),
                special={date(2026, 5, 4)},
            ),
            None,
            True,
        ),
        (
            Stock(
                *(START, 50, SOME | {date(2026, 5, 4): 5.0}),
                unlisted={date(2026, 5, 4)},
            ),
            "DIVIDEND_MISMATCH",
            True,
        ),
        (Stock(START, 50, SOME, spin_offs={date(2026, 5, 4): 0.3}), None, True),
        (
            Stock(
                *(START, 50, SOME),
                spin_offs={date(2026, 5, 4): 0.3},
                unlisted=set(QUARTERS[:4]),
            ),
            "DIVIDEND_MISMATCH",
            True,
        ),
        (Stock(START, 3, dict.fromkeys(QUARTERS, 0.03), cents=True), None, True),
        (
            Stock(START, 1, dict.fromkeys(QUARTERS, 0.001), cents=True),
            "DIVIDEND_CHECK_NOT_POSSIBLE",
            True,
        ),
    ],
)
def test_the_prices_say_other_dividends(
    ready: Engine, fake: Fake, ingest: Ingest, stock: Stock, expected: str | None, pays: bool | None
) -> None:
    fake.stocks["AA"] = stock
    ingest()
    command = (
        "SELECT dividend_yield, pays_dividend, notes FROM valuations_latest v "
        "JOIN instruments i ON i.id = v.instrument_id WHERE symbol = 'AA'"
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("pipelines.jobs._dividend_basis.FEWEST", 0 if stock.splits else 10)
        report = ingest(calculate)
    ((value, pays_dividend, notes),) = query(ready, command)
    warnings = notes.get("dividend_yield", {}).get("warnings", [])
    warned = "dividend_yield warning DIVIDEND_MISMATCH"
    if expected == "DIVIDEND_MISMATCH":
        assert {"code": expected, "args": {}} in warnings  # and not the value of the prices
        assert report.codes[warned] == ["AA"]
    else:
        assert "DIVIDEND_MISMATCH" not in str(notes)
        assert warned not in report.codes
    assert report.codes.get("DIVIDEND_CHECK_NOT_POSSIBLE", []) == (
        ["AA"] if expected == "DIVIDEND_CHECK_NOT_POSSIBLE" else []
    )
    assert "DIVIDEND_CHECK_NOT_POSSIBLE" not in str(notes)
    assert value is not None
    assert pays_dividend is pays


# --- commands


@pytest.fixture
def commands(ready: Engine, fake: Fake, monkeypatch: pytest.MonkeyPatch) -> Fake:
    monkeypatch.setenv("DATABASE_URL", ready.url.render_as_string(hide_password=False))
    monkeypatch.setenv("ALPACA_API_KEY_ID", "id")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", "secret")
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "")
    monkeypatch.delenv("RUN_MODE", raising=False)
    monkeypatch.setattr(cli, "get_engine", lambda: ready)
    monkeypatch.setattr(cli, "Alpaca", lambda _: fake.source())
    monkeypatch.setattr(cli, "_now", lambda: fake.now)
    return fake


COMMANDS = (["ingest", "prices"], ["ingest", "btc"], ["valuations"])


def test_symbols_are_only_shown_with_details(
    ready: Engine, commands: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    stock = commands.stocks["AA"]
    stock.changes = {TODAY: {"o": stock.level * 1.2}}
    stock.missing = {date(2026, 5, 1)}
    commands.stocks["BB"].missing = {TODAY}
    commands.stocks["BTC/USD"].missing = {date(2026, 11, 20)}
    for command in COMMANDS:
        main(command)
    shown = capsys.readouterr().out
    assert not re.search(r"\b(AA|BB|SPY|TLT|GLD|SLV|BTC/USD)\b", shown)
    assert "2026-05-01" not in shown
    assert not re.search(r"\d\.\d", shown)  # nothing that could be a price
    for line in ("QUALITY_FLAG_1: 1", "NO_LATEST_BAR: 1", "pb empty NO_REPORT: 2"):
        assert line in shown
    assert "market_cap warning" not in shown  # it has no value here
    assert WARNING not in shown
    for command in COMMANDS:
        main([*command, "--details"])
    shown = capsys.readouterr().out
    assert shown.count(WARNING) == 3
    assert "MISSING_DAY: AA 2026-05-01" in shown
    assert "NO_LATEST_BAR: BB" in shown
    errors = " ".join(filter(None, scalars(ready, "SELECT error FROM ingest_runs")))
    assert not re.search(r"\b(AA|BB|BTC/USD)\b", errors)


@pytest.mark.parametrize("command", [*COMMANDS[:2], ["trial", "run"]])
def test_without_keys_or_on_a_server(
    ready: Engine,
    commands: Fake,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    monkeypatch.setenv("RUN_MODE", "hosted")
    assert main(command) == 1
    assert "only for RUN_MODE=local" in "".join(capsys.readouterr())
    monkeypatch.setenv("RUN_MODE", "local")
    monkeypatch.setenv("ALPACA_API_SECRET_KEY", " ")
    assert main(command) == 1
    assert "is empty" in "".join(capsys.readouterr())
    assert commands.asked == []


def test_reference_keeps_other_sources(
    ready: Engine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, commands: Fake
) -> None:
    sources = "SELECT symbol, sources FROM instruments ORDER BY symbol"
    assert dict(query(ready, sources))["SPY"] == ["manual"]
    with ready.begin() as connection:
        connection.exec_driver_sql("UPDATE instruments SET sources = '{x}' WHERE symbol = 'AA'")
        connection.exec_driver_sql("UPDATE instruments SET sources = '{x}' WHERE symbol = 'SPY'")
    rows = "AA,A,Energy,2020-01-01,", "BB,B,Energy,2020-01-01,"
    members(tmp_path / "sp500.csv", *rows)
    for name in ("assets.csv", "sec_share_approvals.csv"):
        (tmp_path / name).write_text((cli.REFERENCE / name).read_text())
    monkeypatch.setattr(cli, "REFERENCE", tmp_path)
    for _ in range(2):
        assert main(["ingest", "reference"]) == 0
    found = dict(query(ready, sources))
    assert found["AA"] == ["x", "wikipedia"]
    assert found["BB"] == ["wikipedia"]
    assert found["SPY"] == ["x", "manual"]
    (tmp_path / "assets.csv").write_text("market,symbol\nUS,SPY\n")
    assert main(["ingest", "reference"]) == 1
    (tmp_path / "sec_share_approvals.csv").unlink()
    assert main(["ingest", "reference"]) == 1


# --- the trial


@pytest.fixture
def small(commands: Fake) -> Fake:
    names = dict.fromkeys(trial.SYMBOLS)
    for name in names:
        commands.stocks[name] = Stock(START)
    stock = commands.stocks["NVDA"]
    stock.splits = {date(2026, 11, 16): 4}
    stock.dividends = {START + timedelta(days=30 + 30 * n): 4.0 for n in range(17)}
    return commands


def databases(engine: Engine) -> list[Any]:
    name = make_url(engine.url).database
    return scalars(engine, f"SELECT datname FROM pg_database WHERE datname LIKE '{name}%'")


def test_the_trial_uses_a_database_of_its_own(
    ready: Engine, small: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    before = runs(ready)
    assert main(["trial", "drop"]) == 0
    assert "there is no trial database" in capsys.readouterr().out
    for _ in range(2):  # the second one starts again
        assert main(["trial", "run"]) == 0
        shown = capsys.readouterr().out
        assert "trial: PASSED" in shown
        assert "NOT OK" not in shown
        assert not re.search(r"\b(NVDA|AAPL|GOOG|SPY)\b", shown)
        assert len(databases(ready)) == 2
    assert runs(ready) == before
    assert query(ready, BARS) == []
    assert main(["trial", "drop"]) == 0
    assert len(databases(ready)) == 1


def test_a_trial_that_is_not_good(
    ready: Engine, small: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    small.stocks["NVDA"].dividends = {}
    small.broken = {"/crypto/": 500}
    assert main(["trial", "run"]) == 1
    shown = capsys.readouterr().out
    assert "NOT OK: it is clear how dividends" in shown
    assert "NOT OK: every step is complete" in shown
    assert "trial: FAILED" in shown
    assert main(["trial", "drop"]) == 0


def test_another_database_with_the_name_is_never_deleted(
    ready: Engine, small: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    server = create_engine(ready.url, isolation_level="AUTOCOMMIT")
    name = f"{ready.url.database}_trial"
    try:
        with server.connect() as connection:
            connection.execute(text(f'CREATE DATABASE "{name}" TEMPLATE template0'))
        assert main(["trial", "run"]) == main(["trial", "drop"]) == 1
        assert "is not from a trial" in capsys.readouterr().err
        assert name in databases(ready)
    finally:
        with server.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}"'))
        server.dispose()
