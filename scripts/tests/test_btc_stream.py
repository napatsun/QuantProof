from datetime import UTC, datetime
from typing import Any

import pytest
from spikes import btc_stream
from spikes.btc_stream import DAY_MS, Stats

STARTED = datetime(2030, 1, 10, tzinfo=UTC)


def test_uninterrupted_run() -> None:
    stats = Stats()
    stats.connected(0.5)
    for second in range(1, 11):
        stats.message(second, ["b", "a"])
    stats.finished(10)
    result = btc_stream.summarize(stats, 10, STARTED)
    assert result["uninterrupted"]
    assert (result["messages"], result["reconnects"], result["longest_gap"]) == (10, 0, 1)
    assert result["longest_connection"] == 9.5


def test_reconnect_counts_the_gap_across_connections() -> None:
    stats = Stats()
    stats.connected(0)
    stats.message(1, ["a"])
    stats.disconnected(2, "closed")
    stats.disconnected(4, "refused")
    stats.connected(8)
    stats.message(9, ["a"])
    stats.finished(10)
    result = btc_stream.summarize(stats, 10, STARTED)
    assert not result["uninterrupted"]
    assert (result["reconnects"], result["failed_connections"], result["longest_gap"]) == (1, 1, 8)
    assert result["long_gaps"] == 1
    assert [item["at"] for item in result["disconnects"]] == [2, 4]


def test_silence_at_the_end_is_a_gap() -> None:
    stats = Stats()
    stats.connected(0)
    stats.message(1, ["a"])
    stats.finished(20)
    assert stats.longest_gap == 19


def test_never_connected_is_not_uninterrupted() -> None:
    stats = Stats()
    stats.disconnected(5, "blocked")
    stats.finished(5)
    result = btc_stream.summarize(stats, 5, STARTED)
    assert not result["uninterrupted"]
    assert (result["reconnects"], result["failed_connections"]) == (0, 1)


def test_reconnect_wait_grows_to_a_limit() -> None:
    waits = [btc_stream.reconnect_wait(failures) for failures in range(1, 9)]
    assert waits == sorted(waits)
    assert (waits[0], waits[-1]) == (1, 30)


def test_error_text_from_the_server_is_not_shown() -> None:
    assert btc_stream.describe(ValueError("server text")) == "ValueError"


def candle(day: int) -> list[Any]:
    return [day * DAY_MS, "1", "1", "1", "1", "1", (day + 1) * DAY_MS - 1, "1", 1, "1", "1", "0"]


@pytest.mark.parametrize(("now_ms", "unfinished"), [(3 * DAY_MS + 5, True), (4 * DAY_MS, False)])
def test_klines_summary(now_ms: int, unfinished: bool) -> None:
    result = btc_stream.summarize_klines([candle(0), candle(1), candle(3)], now_ms)
    assert result["candles"] == 3
    assert result["missing_days"] == 1
    assert result["values_per_candle"] == [12]
    assert result["all_open_at_midnight_utc"]
    assert (result["first_day"], result["last_day"]) == ("1970-01-01", "1970-01-04")
    assert result["last_candle_is_unfinished"] is unfinished


def test_no_klines() -> None:
    result = btc_stream.summarize_klines([], 0)
    assert result["candles"] == 0
    assert not result["last_candle_is_unfinished"]
