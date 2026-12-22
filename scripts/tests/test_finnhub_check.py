import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx2
import pytest
from spikes import finnhub_check
from spikes.finnhub_check import Checker

NOW = datetime(2030, 1, 10, 12, 0, tzinfo=UTC)
KEY = "made-up-key"
HEADLINE = "made-up headline"

QUOTE = {"c": 1.5, "h": 2, "l": 1, "o": 1, "pc": 1, "d": None, "t": int(NOW.timestamp()) - 600}
NEWS = [
    {"headline": HEADLINE, "image": "", "datetime": int(NOW.timestamp()) - 3600},
    {"headline": HEADLINE, "image": "x", "datetime": int(NOW.timestamp()) - 86400},
]
EARNINGS = {
    "earningsCalendar": [
        {"date": "2030-01-09", "symbol": "AAA", "hour": "bmo", "epsActual": 1},
        {"date": "2030-01-11", "symbol": "BBB", "hour": "", "epsActual": None},
    ]
}


def checker(
    respond: Callable[[httpx2.Request], httpx2.Response], pauses: list[float] | None = None
) -> Checker:
    client = finnhub_check.new_client(KEY, httpx2.MockTransport(respond))
    sleep = pauses.append if pauses is not None else lambda _: None
    return Checker(client, sleep=sleep, now=lambda: NOW)


def answer(request: httpx2.Request) -> httpx2.Response:
    body: Any = {"/quote": QUOTE, "/calendar/earnings": EARNINGS, "/stock/metric": {}}.get(
        request.url.path.removeprefix("/api/v1"), NEWS
    )
    return httpx2.Response(200, json=body, headers={"X-Ratelimit-Limit": "60"})


def test_quote_reports_age_and_fields() -> None:
    result = finnhub_check.describe_quote(QUOTE, NOW)
    assert result["has_data"]
    assert result["age_minutes"] == 10
    assert result["fields"]["sometimes_empty"] == ["d"]


def test_unknown_symbol_is_not_counted_as_working() -> None:
    zeros = {"c": 0, "d": None, "h": 0, "t": 0}
    result = checker(lambda _: httpx2.Response(200, json=zeros)).check(
        "/quote", {"symbol": "ZZZ"}, finnhub_check.describe_quote
    )
    assert result["status"] == 200
    assert not result["works"]


def test_news_reports_history_without_text() -> None:
    result = finnhub_check.describe_news(NEWS, NOW)
    assert (result["items"], result["oldest_day"], result["newest_age_hours"]) == (
        2,
        "2030-01-09",
        1,
    )
    assert result["fields"] == {"always": ["datetime", "headline"], "sometimes_empty": ["image"]}


def test_empty_news_has_no_data() -> None:
    assert not finnhub_check.describe_news([], NOW)["has_data"]


def test_earnings_counts_past_days() -> None:
    result = finnhub_check.describe_earnings(EARNINGS, NOW)
    assert (result["first_day"], result["last_day"], result["before_today"]) == (
        "2030-01-09",
        "2030-01-11",
        1,
    )
    assert result["hours"] == ["bmo", "empty"]


def test_all_checks_stay_below_the_limit_and_keep_the_key_in_a_header() -> None:
    pauses: list[float] = []
    requests: list[httpx2.Request] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return answer(request)

    results = finnhub_check.run_checks(checker(respond, pauses), date(2030, 1, 10))
    assert len(requests) == len(results)
    assert len(pauses) == len(requests) - 1
    assert min(pauses) >= 60 / 50  # spec 03, section 3.3: at most 50 calls a minute
    assert all(request.headers["X-Finnhub-Token"] == KEY for request in requests)
    assert all(KEY not in str(request.url) for request in requests)
    output = json.dumps(results)
    assert KEY not in output
    assert HEADLINE not in output


@pytest.mark.parametrize("status", [401, 429])
def test_stops_calling_when_refused(status: int) -> None:
    calls: list[str] = []

    def respond(request: httpx2.Request) -> httpx2.Response:
        calls.append(request.url.path)
        return httpx2.Response(status, text=f"refused {KEY}")

    results = finnhub_check.run_checks(checker(respond), date(2030, 1, 10))
    assert len(calls) == 1
    assert not any(result["works"] for result in results.values())
    assert KEY not in json.dumps(results)


def test_an_error_shows_only_its_type() -> None:
    def fail(_: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError(f"failed with {KEY}")

    assert checker(fail).check("/quote", {}) == {"works": False, "error": "ConnectError"}


def test_reads_the_key_from_env_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(finnhub_check.KEY_NAME, raising=False)
    assert finnhub_check.api_key(tmp_path) == ""
    (tmp_path / ".env").write_text(f"{finnhub_check.KEY_NAME}= {KEY} \n")
    assert finnhub_check.api_key(tmp_path) == KEY


@pytest.mark.parametrize(("key", "code"), [("", 1), (KEY, 0)])
def test_prints_only_whether_the_key_is_set(
    key: str, code: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(finnhub_check, "api_key", lambda: key)
    monkeypatch.setattr(finnhub_check, "run_checks", lambda *_: {})
    assert finnhub_check.main() == code
    output = capsys.readouterr().out
    assert f"FINNHUB_API_KEY: {'set' if key else 'empty'}" in output
    assert KEY not in output
