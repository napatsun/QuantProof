"""Requests to sec.gov, and the files that they leave on this computer.

The SEC asks for a contact email. It is only in the header of requests to sec.gov: never in an
error, a log, the cache or the database.
"""

import gzip
import json
import re
import threading
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path

import httpx2 as httpx

from pipelines.providers.sec_edgar._facts import SAME_PERIOD, Json

HOSTS = ("https://www.sec.gov/", "https://data.sec.gov/")
TICKERS = "https://www.sec.gov/files/company_tickers.json"
FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
FILINGS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
REPORT = "https://www.sec.gov/Archives/edgar/data/{cik}/{filing}/{name}"

SECONDS_BETWEEN = 0.2  # 5 requests per second for all threads together, the SEC allows 10
SECONDS_BEFORE_RETRY = 2.0
FAILURES_IN_A_ROW = 10  # then the network or the SEC is down
CACHE_SECONDS = 20 * 3600  # a run after a stop goes on, and the run of the next week asks again
FORMS = ("10-K", "10-Q", "10-KT", "10-QT")
REFUSED = {
    403: "Check that SEC_CONTACT_EMAIL is a real address, wait 10 minutes and run again.",
    429: "Too many requests from this network. Wait 10 minutes and run again.",
}

type Fetch = Callable[[str], bytes]


class FetchError(Exception):
    """One request failed, maybe only now. The text is safe to print."""


class NotFoundError(FetchError):
    """The SEC does not have this file."""


class RefusedError(Exception):
    """Nothing more may be asked in this run. The text is safe to print."""


class Pace:
    """Lets the threads start one after the other, with at least this many seconds between."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        self.lock = threading.Lock()
        self.last = float("-inf")

    def wait(self) -> None:
        with self.lock:
            time.sleep(max(0.0, self.last + self.seconds - time.monotonic()))
            self.last = time.monotonic()


def make_fetch(email: str, transport: httpx.BaseTransport | None = None) -> Fetch:
    """Requests that go to sec.gov only. No redirects, no proxy or .netrc from the environment."""
    if not re.fullmatch(r"[!-~]+@[!-~]+", email):
        raise ValueError("SEC_CONTACT_EMAIL is not an email address")  # without repeating it
    http = httpx.Client(
        headers={"User-Agent": f"personal-research {email}"},
        timeout=30,
        transport=transport,
        follow_redirects=False,
        trust_env=False,
    )
    real = transport is None
    pace = Pace(SECONDS_BETWEEN if real else 0)
    refused: list[str] = []  # after one refusal no thread may ask again
    failures = 0

    def once(url: str) -> bytes:
        nonlocal failures
        pace.wait()
        if refused:
            raise RefusedError(refused[0])
        try:
            response = http.get(url)
        except httpx.HTTPError as error:  # its own text could have more than the reason
            problem = "timeout" if isinstance(error, httpx.TimeoutException) else "no connection"
        else:
            if response.status_code == 200:
                failures = 0
                return response.content
            problem = f"status {response.status_code}"
            if response.status_code in REFUSED:
                refused.append(f"{problem} from the SEC. {REFUSED[response.status_code]}")
                raise RefusedError(refused[0])
            if response.status_code == 404:
                failures = 0
                raise NotFoundError(problem)
        failures += 1
        if failures >= FAILURES_IN_A_ROW:
            refused.append(f"{failures} requests in a row failed, the last one with: {problem}.")
            raise RefusedError(refused[0])
        raise FetchError(problem)

    def fetch(url: str) -> bytes:
        if not url.startswith(HOSTS):
            raise FetchError("not a sec.gov address")
        try:
            return once(url)
        except NotFoundError:
            raise
        except FetchError:
            time.sleep(SECONDS_BEFORE_RETRY if real else 0)
            return once(url)

    return fetch


def check_xml(body: bytes) -> None:
    if b"contextRef" not in body:
        raise ValueError


def check_html(body: bytes) -> None:
    if b"<html" not in body[:5000].lower():
        raise ValueError


class Files:
    """The files of the SEC, from the cache when it has them. No headers are kept."""

    def __init__(self, fetch: Fetch, cache: Path, max_age: float = CACHE_SECONDS) -> None:
        self.fetch = fetch
        self.cache = cache
        self.max_age = max_age

    def get(
        self, url: str, name: str, check: Callable[[bytes], object], *, changes: bool = True
    ) -> bytes:
        path = self.cache / f"{name}.gz"
        if path.exists() and (not changes or time.time() - path.stat().st_mtime < self.max_age):
            return gzip.decompress(path.read_bytes())
        body = self.fetch(url)
        try:
            check(body)
        except ValueError:
            raise FetchError("not the expected content") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        partial.write_bytes(gzip.compress(body, 5))
        partial.replace(path)
        return body

    def ciks(self) -> dict[str, int]:
        """The CIK of every symbol, in the spelling of the SEC: BRK-B."""
        listed = json.loads(self.get(TICKERS, "tickers.json", json.loads))
        return {row["ticker"]: row["cik_str"] for row in listed.values()}

    def facts(self, cik: int) -> Json:
        """All numbers that the API has. A company that is new to it has none."""
        try:
            body = self.get(FACTS.format(cik=cik), f"facts-{cik}.json", json.loads)
        except NotFoundError:
            return {"facts": {}}
        found: Json = json.loads(body)
        return found

    def filings(self, cik: int) -> list[Json]:
        """The 10-K and 10-Q filings of a company, the newest first."""
        body = self.get(FILINGS.format(cik=cik), f"filings-{cik}.json", json.loads)
        recent = json.loads(body)["filings"]["recent"]
        return [
            {
                "cik": cik,
                "form": form,
                "filed": day,
                "end": end,
                "accn": number,
                "document": document,
            }
            for form, day, end, number, document in zip(
                recent["form"],
                recent["filingDate"],
                recent["reportDate"],
                recent["accessionNumber"],
                recent["primaryDocument"],
                strict=True,
            )
            if form in FORMS
        ]

    def report(self, filing: Json) -> bytes:
        """The XBRL file of a report. A filed report never changes."""
        name = re.sub(r"\.html?$", "_htm.xml", filing["document"])
        file = f"report-{filing['cik']}-{filing['accn'].replace('-', '')}.xml"
        return self.get(link(filing, name), file, check_xml, changes=False)

    def text(self, filing: Json) -> bytes:
        """The report as people read it. A filed report never changes."""
        file = f"text-{filing['cik']}-{filing['accn'].replace('-', '')}.htm"
        return self.get(link(filing), file, check_html, changes=False)


def link(filing: Json, name: str | None = None) -> str:
    """The address of a report, or of another file next to it."""
    number = filing["accn"].replace("-", "")
    return REPORT.format(cik=filing["cik"], filing=number, name=name or filing["document"])


def since_report(filings: list[Json]) -> date | None:
    """Numbers from this day on belong to the newest report. Its period decides, not today."""
    ends = [date.fromisoformat(filing["end"]) for filing in filings if filing["end"]]
    return max(ends) - SAME_PERIOD if ends else None
