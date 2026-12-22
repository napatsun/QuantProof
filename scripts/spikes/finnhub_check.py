"""Throwaway check for issue #6: what does the free Finnhub plan really return?

    uv run python scripts/spikes/finnhub_check.py

Output has status codes, counts, field names and ages only, never a price or a headline.
FINNHUB_API_KEY is read from .env, sent in a header, and reported only as "set" or "empty".
"""

import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx2
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
BASE_URL = "https://finnhub.io/api/v1"
KEY_NAME = "FINNHUB_API_KEY"

SYMBOLS = ("AAPL", "MSFT", "JPM")
PAUSE = 2.0  # at most 30 calls a minute, half of the documented 60
LIMIT_HEADERS = ("x-ratelimit-limit", "x-ratelimit-remaining")

Result = dict[str, Any]


def api_key(root: Path = ROOT) -> str:
    return (os.environ.get(KEY_NAME) or dotenv_values(root / ".env").get(KEY_NAME) or "").strip()


# ---------- Summaries without values ----------


def field_names(rows: Iterable[Mapping[str, Any]]) -> dict[str, list[str]]:
    """Which fields always have a value, and which are sometimes null or an empty string."""
    rows = list(rows)
    names = {name for row in rows for name in row}
    always = {name for name in names if all(row.get(name) not in (None, "") for row in rows)}
    return {"always": sorted(always), "sometimes_empty": sorted(names - always)}


def describe_quote(body: Any, now: datetime) -> Result:
    result: Result = {"fields": field_names([body])}
    stamp = body.get("t")
    # An unknown symbol gives status 200 with zeros, not an error.
    result["has_data"] = bool(stamp) and bool(body.get("c"))
    if stamp:
        result["age_minutes"] = round((now.timestamp() - stamp) / 60, 1)
    return result


def describe_news(body: Any, now: datetime) -> Result:
    times = [row["datetime"] for row in body if row.get("datetime")]
    result: Result = {"items": len(body), "has_data": bool(body), "fields": field_names(body)}
    if times:
        result["oldest_day"] = datetime.fromtimestamp(min(times), UTC).date().isoformat()
        result["newest_age_hours"] = round((now.timestamp() - max(times)) / 3600, 1)
    return result


def describe_earnings(body: Any, now: datetime) -> Result:
    rows = body.get("earningsCalendar") or []
    days = sorted(row["date"] for row in rows if row.get("date"))
    today = now.date().isoformat()
    return {
        "items": len(rows),
        "has_data": bool(rows),
        "symbols": len({row.get("symbol") for row in rows}),
        "fields": field_names(rows),
        "first_day": days[0] if days else None,
        "last_day": days[-1] if days else None,
        "before_today": sum(day < today for day in days),
        "hours": sorted({str(row.get("hour") or "empty") for row in rows}),
    }


# ---------- Calls ----------


class Checker:
    def __init__(
        self,
        client: httpx2.Client,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self.client = client
        self.sleep = sleep
        self.now = now
        self.calls = 0
        self.stopped = False

    def check(
        self,
        path: str,
        params: Mapping[str, str],
        describe: Callable[[Any, datetime], Result] | None = None,
    ) -> Result:
        """One call. The result never has text from the server or from an exception."""
        if self.stopped:
            return {"works": False, "skipped": "stopped after status 401 or 429"}
        if self.calls:
            self.sleep(PAUSE)
        self.calls += 1
        try:
            response = self.client.get(path, params=dict(params))
        except httpx2.HTTPError as error:
            return {"works": False, "error": type(error).__name__}
        result: Result = {"status": response.status_code}
        result |= {
            name: response.headers[name] for name in LIMIT_HEADERS if name in response.headers
        }
        self.stopped = response.status_code in (401, 429)
        if not response.is_success:
            return {"works": False, **result}
        if describe is None:
            return {"works": True, **result}
        try:
            summary = describe(response.json(), self.now())
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            return {"works": False, **result, "error": f"unexpected body: {type(error).__name__}"}
        return {"works": summary["has_data"], **result, **summary}


def new_client(key: str, transport: httpx2.BaseTransport | None = None) -> httpx2.Client:
    return httpx2.Client(
        base_url=BASE_URL,
        headers={"X-Finnhub-Token": key},
        timeout=15,
        trust_env=False,
        transport=transport,
    )


def run_checks(checker: Checker, today: date) -> dict[str, Result]:
    def days(start: int, end: int) -> dict[str, str]:
        return {
            "from": (today + timedelta(days=start)).isoformat(),
            "to": (today + timedelta(days=end)).isoformat(),
        }

    results: dict[str, Result] = {}
    for symbol in SYMBOLS:
        results[f"quote {symbol}"] = checker.check("/quote", {"symbol": symbol}, describe_quote)
        results[f"company news {symbol}, last 7 days"] = checker.check(
            "/company-news", {"symbol": symbol, **days(-7, 0)}, describe_news
        )
        results[f"earnings {symbol}, 30 days back to 120 ahead"] = checker.check(
            "/calendar/earnings", {"symbol": symbol, **days(-30, 120)}, describe_earnings
        )
    first = SYMBOLS[0]
    news, earnings = "/company-news", "/calendar/earnings"
    results |= {
        "quote for an unknown symbol": checker.check(
            "/quote", {"symbol": "ZZZZZZZZ"}, describe_quote
        ),
        "quote PTT.BK (Thailand)": checker.check("/quote", {"symbol": "PTT.BK"}, describe_quote),
        "company news, 360 days ago": checker.check(
            news, {"symbol": first, **days(-363, -360)}, describe_news
        ),
        "company news, 400 days ago": checker.check(
            news, {"symbol": first, **days(-403, -400)}, describe_news
        ),
        "company news, 360 days in one call": checker.check(
            news, {"symbol": first, **days(-360, 0)}, describe_news
        ),
        "market news, general": checker.check("/news", {"category": "general"}, describe_news),
        "market news, crypto": checker.check("/news", {"category": "crypto"}, describe_news),
        "earnings, next 14 days, all symbols": checker.check(
            earnings, days(0, 14), describe_earnings
        ),
        "earnings, 25 to 20 days ago, all symbols": checker.check(
            earnings, days(-25, -20), describe_earnings
        ),
        "earnings, 65 to 60 days ago, all symbols": checker.check(
            earnings, days(-65, -60), describe_earnings
        ),
        "earnings, 60 to 90 days ahead, all symbols": checker.check(
            earnings, days(60, 90), describe_earnings
        ),
        "metric (second source for ratios)": checker.check(
            "/stock/metric", {"symbol": first, "metric": "all"}
        ),
    }
    return results


def main() -> int:
    key = api_key()
    print(f"{KEY_NAME}: {'set' if key else 'empty'}")
    if not key:
        return 1
    started = datetime.now(UTC)
    with new_client(key) as client:
        results = run_checks(Checker(client), started.date())
    print(json.dumps({"started": started.isoformat(timespec="seconds"), **results}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
