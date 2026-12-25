"""Requests to the SEC and the cache. All values are made up. Nothing here uses the network."""

import gzip
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2 as httpx
import pytest

from pipelines.providers.sec_edgar import _client as client

EMAIL = "tester@example.invalid"
type Handler = Callable[[httpx.Request], httpx.Response]


def fetch_with(handler: Handler) -> client.Fetch:
    return client.make_fetch(EMAIL, httpx.MockTransport(handler))


@pytest.mark.parametrize("status", [403, 429])
def test_after_a_refusal_nothing_is_asked_again(status: int) -> None:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        return httpx.Response(status, text=EMAIL)

    fetch = fetch_with(handler)
    for _ in range(3):
        with pytest.raises(
            client.RefusedError, match=rf"status {status} .*wait 10|Wait 10"
        ) as stop:
            fetch(client.TICKERS)
        assert EMAIL not in str(stop.value)
    assert len(asked) == 1


def test_a_failure_is_tried_once_more() -> None:
    answers = [httpx.Response(503), httpx.Response(200, content=b"x")]
    assert fetch_with(lambda _: answers.pop(0))(client.TICKERS) == b"x"
    with pytest.raises(client.FetchError, match="status 500"):
        fetch_with(lambda _: httpx.Response(500))(client.TICKERS)


def test_a_missing_file_is_not_a_failure() -> None:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(404)

    fetch = fetch_with(handler)
    for _ in range(20):
        with pytest.raises(client.NotFoundError):
            fetch(client.TICKERS)
    assert len(asked) == 20  # not twice each, and never "in a row"


@pytest.mark.parametrize("error", [httpx.ConnectTimeout, httpx.ConnectError])
def test_ten_failures_in_a_row_stop(error: type[httpx.TransportError]) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise error(f"no answer for {EMAIL}")

    fetch = fetch_with(handler)
    for _ in range(4):
        with pytest.raises(client.FetchError) as problem:
            fetch(client.TICKERS)
        assert str(problem.value) in {"timeout", "no connection"}
    with pytest.raises(client.RefusedError, match="10 requests in a row") as stop:
        fetch(client.TICKERS)
    assert EMAIL not in str(stop.value)


def test_the_email_goes_to_the_sec_only() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.host, request.headers["User-Agent"]))
        return httpx.Response(302, headers={"Location": "https://example.invalid/"})

    fetch = fetch_with(handler)
    with pytest.raises(client.FetchError, match="status 302"):
        fetch(client.TICKERS)
    for url in (
        "https://example.invalid/",
        "https://www.sec.gov.example.invalid/",
        "http://www.sec.gov/",
    ):
        with pytest.raises(client.FetchError, match=r"not a sec\.gov address"):
            fetch(url)
    assert {host for host, _ in seen} == {"www.sec.gov"}
    assert all(EMAIL in agent for _, agent in seen)


@pytest.mark.parametrize("email", ["", "nobody", "t\u00e9ster@example.invalid", "a@b\r\nX: y"])
def test_a_wrong_email_is_refused_and_not_repeated(email: str) -> None:
    with pytest.raises(ValueError, match="SEC_CONTACT_EMAIL") as problem:
        client.make_fetch(email)
    assert not email or email not in str(problem.value)


def test_threads_share_one_pace() -> None:
    pace, starts = client.Pace(0.02), []

    def work(_: int) -> None:
        pace.wait()
        starts.append(time.monotonic())

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, range(8)))
    assert max(starts) - min(starts) >= 7 * 0.02 * 0.9


def test_the_cache_keeps_a_report_forever_and_the_rest_for_a_day(tmp_path: Path) -> None:
    asked: list[str] = []

    def fetch(url: str) -> bytes:
        asked.append(url)
        return b"<x contextRef='1'/>" if url.endswith(".xml") else b"{}"

    filing = {"cik": 7, "accn": "0-26-1", "document": "tw-2026.htm"}
    files = client.Files(fetch, tmp_path)
    for _ in range(2):
        files.report(filing)
        files.facts(7)
    report = "https://www.sec.gov/Archives/edgar/data/7/0261/tw-2026_htm.xml"
    assert asked == [report, client.FACTS.format(cik=7)]
    old = client.Files(fetch, tmp_path, max_age=0)
    old.report(filing)
    old.facts(7)
    assert asked[2:] == [client.FACTS.format(cik=7)]


def test_wrong_content_is_not_kept(tmp_path: Path) -> None:
    files = client.Files(lambda _: b"<html>try later</html>", tmp_path)
    with pytest.raises(client.FetchError, match="not the expected content"):
        files.facts(7)
    with pytest.raises(client.FetchError, match="not the expected content"):
        files.report({"cik": 7, "accn": "0-26-1", "document": "a.htm"})
    assert not list(tmp_path.iterdir())


def test_no_file_has_the_email(tmp_path: Path) -> None:
    files = client.Files(fetch_with(lambda _: httpx.Response(200, json={"0": 1})), tmp_path)
    files.get(client.TICKERS, "tickers.json", json.loads)
    (file,) = tmp_path.iterdir()
    assert EMAIL.encode() not in gzip.decompress(file.read_bytes())


def test_a_company_that_the_api_does_not_know_has_no_facts(tmp_path: Path) -> None:
    files = client.Files(fetch_with(lambda _: httpx.Response(404)), tmp_path)
    assert files.facts(7) == {"facts": {}}
