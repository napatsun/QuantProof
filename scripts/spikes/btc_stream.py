"""Throwaway check for issue #6: does the Binance BTC stream stay open from this machine?

    stream  keep one WebSocket open and count messages, gaps, disconnects and reconnects
    klines  make one REST call for daily candles

Output has counts, field names and times only, never a price. No API key and no proxy is used.
Run it with its own packages, and keep the Mac awake:

    caffeinate -i uv run --group binance-spike python scripts/spikes/btc_stream.py stream
"""

import argparse
import json
import socket
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from typing import Any

import httpx2

SYMBOL = "BTCUSDT"
STREAM_URL = "wss://data-stream.binance.vision/ws/btcusdt@miniTicker"  # one message per second
KLINES_URL = "https://data-api.binance.vision/api/v3/klines"

RECEIVE_TIMEOUT = 30.0  # silent for this long: count it as a disconnect
LONG_GAP = 5.0
RECONNECT_WAITS = (1.0, 2.0, 5.0, 10.0, 30.0)
DAY_MS = 86_400_000
OTHER_SERVER = ("1.1.1.1", 443)  # reached without DNS, to tell a local outage from a blocked host


@dataclass
class Stats:
    """Times are seconds since the start of the run."""

    connections: int = 0  # successful ones, the first included
    failed_connections: int = 0
    messages: int = 0
    long_gaps: int = 0
    longest_gap: float = 0.0
    longest_connection: float = 0.0
    disconnects: list[dict[str, Any]] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    last_event: float = 0.0  # the start, or the last message
    connected_at: float | None = None

    @property
    def reconnects(self) -> int:
        return max(0, self.connections - 1)

    def connected(self, at: float) -> None:
        self.connections += 1
        self.connected_at = at

    def message(self, at: float, names: list[str]) -> None:
        self._gap(at)
        self.messages += 1
        self.fields = self.fields or names

    def disconnected(self, at: float, reason: str, internet: bool | None = None) -> None:
        if self.connected_at is None:
            self.failed_connections += 1
        else:
            self.longest_connection = max(self.longest_connection, at - self.connected_at)
        self.connected_at = None
        self.disconnects.append({"at": round(at, 1), "reason": reason, "internet": internet})

    def finished(self, at: float) -> None:
        """A silence that is still going on at the end counts as a gap too."""
        self._gap(at)
        if self.connected_at is not None:
            self.longest_connection = max(self.longest_connection, at - self.connected_at)

    def _gap(self, at: float) -> None:
        gap = at - self.last_event
        self.longest_gap = max(self.longest_gap, gap)
        self.long_gaps += gap > LONG_GAP
        self.last_event = at


def reconnect_wait(failures_in_a_row: int) -> float:
    return RECONNECT_WAITS[min(failures_in_a_row, len(RECONNECT_WAITS)) - 1]


def describe(error: Exception) -> str:
    """The kind of error and its code, without text from the server."""
    code = getattr(error, "code", None)
    status = getattr(getattr(error, "response", None), "status_code", None)
    return " ".join(str(part) for part in (type(error).__name__, code, status) if part is not None)


def internet_works() -> bool:
    try:
        with socket.create_connection(OTHER_SERVER, timeout=3):
            return True
    except OSError:
        return False


def watch(
    seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    progress_every: float = 60.0,
) -> Stats:
    from httpx2.websockets import HTTPXWSException  # needs the binance-spike group

    stats = Stats()
    start = clock()
    next_progress = progress_every
    failures = 0
    while clock() - start < seconds:
        try:
            with httpx2.websocket(STREAM_URL, trust_env=False) as session:
                stats.connected(clock() - start)
                while (now := clock() - start) < seconds:
                    text = session.receive_text(timeout=min(RECEIVE_TIMEOUT, seconds - now))
                    now = clock() - start
                    stats.message(now, sorted(json.loads(text)))
                    failures = 0
                    if now >= next_progress:
                        print(
                            f"{now:.0f}s: {stats.messages} messages, "
                            f"{len(stats.disconnects)} disconnects",
                            flush=True,
                        )
                        next_progress += progress_every
        except (HTTPXWSException, httpx2.HTTPError, OSError, ValueError) as error:
            now = clock() - start
            if now >= seconds:
                break  # the time ran out while waiting for a message
            stats.disconnected(now, describe(error), internet_works())
            failures += 1
            sleep(min(reconnect_wait(failures), max(0.0, seconds - (clock() - start))))
    stats.finished(clock() - start)
    return stats


def summarize(stats: Stats, seconds: float, started: datetime) -> dict[str, Any]:
    result = asdict(stats)
    for name in ("last_event", "connected_at"):
        del result[name]
    for name in ("longest_gap", "longest_connection"):
        result[name] = round(result[name], 2)
    return {
        "started": started.isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        **result,
        "reconnects": stats.reconnects,
        "uninterrupted": stats.connections == 1 and not stats.disconnects,
    }


def summarize_klines(rows: list[list[Any]], now_ms: int) -> dict[str, Any]:
    """Shape of the daily candles. Index 0 is the open time and index 6 the close time, in ms."""
    opens = [row[0] for row in rows]
    return {
        "candles": len(rows),
        "values_per_candle": sorted({len(row) for row in rows}),
        "first_day": day(opens[0]) if opens else None,
        "last_day": day(opens[-1]) if opens else None,
        "all_open_at_midnight_utc": all(open_ms % DAY_MS == 0 for open_ms in opens),
        "missing_days": sum((later - earlier) // DAY_MS - 1 for earlier, later in pairwise(opens)),
        "last_candle_is_unfinished": bool(rows) and rows[-1][6] > now_ms,
    }


def day(milliseconds: int) -> str:
    return datetime.fromtimestamp(milliseconds / 1000, UTC).date().isoformat()


def fetch_klines() -> dict[str, Any]:
    params: dict[str, str | int] = {"symbol": SYMBOL, "interval": "1d", "limit": 1000}
    with httpx2.Client(trust_env=False, timeout=15) as client:
        try:
            response = client.get(KLINES_URL, params=params)
        except httpx2.HTTPError as error:
            return {"works": False, "error": describe(error)}
    result: dict[str, Any] = {"works": response.is_success, "status": response.status_code}
    if response.is_success:
        result["used_weight"] = response.headers.get("x-mbx-used-weight-1m")
        result |= summarize_klines(response.json(), int(time.time() * 1000))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0] if __doc__ else None)
    commands = parser.add_subparsers(dest="command", required=True)
    stream = commands.add_parser("stream")
    stream.add_argument("--minutes", type=float, default=30)
    commands.add_parser("klines")
    arguments = parser.parse_args()

    if arguments.command == "klines":
        result = fetch_klines()
        print(json.dumps(result, indent=2))
        return 0 if result["works"] else 1

    started = datetime.now(UTC)
    stats = watch(arguments.minutes * 60)
    # Wall clock: the monotonic clock of macOS stops while the Mac sleeps, so sleep shows up here.
    result = summarize(stats, (datetime.now(UTC) - started).total_seconds(), started)
    print(json.dumps(result, indent=2))
    return 0 if result["uninterrupted"] else 1


if __name__ == "__main__":
    sys.exit(main())
