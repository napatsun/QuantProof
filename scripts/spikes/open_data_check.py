"""Throwaway check for issue #8: public sources for what Alpaca does not have.

    sec    SEC EDGAR: shares, EPS of 12 months, equity and debt of every S&P 500 company
    rates  US Treasury: 13-week bill rates of this year
    fx     USD/THB from the ECB (through the euro) and from the Federal Reserve (H.10)

No keys. The SEC asks for a contact email: it is read from SEC_CONTACT_EMAIL in .env, sent to
sec.gov only, and never printed. The output contains counts, dates and names, never values.

`sec` saves the answers of the SEC in data/raw/sec_spike/, which git ignores. When it stops, run it
again: it continues, and asks again only for what failed or is older than 7 days.
"""

import argparse
import csv
import gzip
import json
import re
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx2 as httpx
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "data/reference/sp500.csv"

SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_COVER = "https://www.sec.gov/Archives/edgar/data/{cik}/{filing}/R1.htm"
SEC_HOSTS = ("https://www.sec.gov/", "https://data.sec.gov/")
SEC_CACHE = ROOT / "data/raw/sec_spike"
SEC_SECONDS_BETWEEN = 0.2  # 5 requests per second for all threads together, the SEC allows 10
SEC_THREADS = 4
CACHE_SECONDS = 7 * 24 * 3600
SEC_HELP = {
    403: "Check that SEC_CONTACT_EMAIL is a real address, wait 10 minutes and run again.",
    429: "Too many requests from this network. Wait 10 minutes and run again.",
}
TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_bill_rates&field_tdr_date_value={year}"
)
ECB = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
FED = "https://www.federalreserve.gov/releases/h10/hist/dat00_th.htm"
SECONDS_BETWEEN = 0.5

# The names that companies use for what we need. The first one with a fresh number is taken.
COVER_SHARES = "EntityCommonStockSharesOutstanding"
BALANCE_SHARES = ("CommonStockSharesOutstanding",)
WEIGHTED_SHARES = (
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfShareOutstandingBasicAndDiluted",
    "WeightedAverageNumberOfSharesOutstandingBasic",
)
EPS_UNIT = "USD/shares"
EPS = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasicAndDiluted",
    "IncomeLossFromContinuingOperationsPerDilutedShare",
    "EarningsPerShareBasic",
)
EQUITY = (
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
)
DEBT_ALL = ("DebtLongtermAndShorttermCombinedAmount", "DebtAndCapitalLeaseObligations")
DEBT_LONG_TERM = (
    "LongTermDebt",
    "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities",
)
DEBT_NONCURRENT = ("LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations")
DEBT_CURRENT = (
    "DebtCurrent",
    "LongTermDebtCurrent",
    "LongTermDebtAndCapitalLeaseObligationsCurrent",
)
DEBT_SHORT = ("ShortTermBorrowings", "CommercialPaper", "OtherShortTermBorrowings")
DEBT_OTHER = (
    *DEBT_SHORT,
    "SeniorNotes",
    "SeniorLongTermNotes",
    "NotesPayable",
    "LongTermNotesPayable",
    "UnsecuredDebt",
    "SecuredDebt",
    "LoansPayable",
    "LineOfCredit",
    "LongTermLineOfCredit",
    "ConvertibleNotesPayable",
    "SubordinatedDebt",
    "JuniorSubordinatedNotes",
    "OtherLongTermDebt",
    "DebtInstrumentCarryingAmount",
)
DEBT_KNOWN = {*DEBT_ALL, *DEBT_LONG_TERM, *DEBT_NONCURRENT, *DEBT_CURRENT, *DEBT_OTHER}
DEBT_WHOLE = (
    "one number for all debt",
    "long-term debt with its current part",
    "noncurrent and current part",
)
DEBT_LIKE = re.compile(r"Debt|Borrowing|Notes|LoansPayable|CommercialPaper|LineOfCredit")
NOT_DEBT = re.compile(
    r"Securities|Receivable|FairValue|FaceAmount|Unamortized|Issuance|Maturit|Capacity|Interest"
    r"|Discount|Premium|AvailableForSale|HeldToMaturity|Collateral|Allowance|Gain|Tax|Investment"
)
COUNT_ONLY = {  # normal for most companies, so the symbols say nothing
    "Q4 is reported",
    "Q4 only as year - nine months",
    "fiscal year does not end in December",
    "quarter and year to date end on the same day",
    "another date than equity",
    "short-term borrowing is a separate number",
    "more than 5% from net income / shares",
}
SPLIT = 1.4  # the share count of the same period changed this many times: a split, not a buyback
FRESH = timedelta(days=200)  # a quarter, plus the time to file it

Json = dict[str, Any]
Get = Callable[[str], httpx.Response]
Fetch = Callable[[str], bytes]


def make_get(agent: str, transport: httpx.BaseTransport | None = None) -> Get:
    http = httpx.Client(headers={"User-Agent": agent}, timeout=60, transport=transport)

    def get(url: str) -> httpx.Response:
        time.sleep(SECONDS_BETWEEN if transport is None else 0)
        response = http.get(url)
        if response.status_code != 200:
            sys.exit(f"stopped: status {response.status_code} from {response.url.host}")
        return response

    return get


# --- SEC ---
#
# companyfacts has only facts that "apply to the entire filing entity", so a number that a company
# gives per share class is not there. `fy` and `fp` of a fact describe the filing, not the period
# of the number: a 10-K also repeats older years. Periods are therefore matched by their dates.


class FetchError(Exception):
    """One request failed. The text is a reason that is safe to print."""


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


def make_sec_fetch(agent: str, transport: httpx.BaseTransport | None = None) -> Fetch:
    """Requests that go to sec.gov only. No redirects, no proxy or .netrc from the environment."""
    http = httpx.Client(
        headers={"User-Agent": agent},
        timeout=30,
        transport=transport,
        follow_redirects=False,
        trust_env=False,
    )
    pace = Pace(SEC_SECONDS_BETWEEN if transport is None else 0)
    refused: list[str] = []  # after one refusal no thread may ask again

    def fetch(url: str) -> bytes:
        if not url.startswith(SEC_HOSTS):
            raise FetchError("not a sec.gov address")
        pace.wait()
        if refused:
            sys.exit(refused[0])
        try:
            response = http.get(url)
        except httpx.TimeoutException:
            raise FetchError("timeout") from None
        except httpx.HTTPError as error:
            raise FetchError(type(error).__name__) from None
        if response.status_code in SEC_HELP:
            refused.append(
                f"stopped: status {response.status_code} from the SEC. "
                f"{SEC_HELP[response.status_code]} Finished downloads are kept."
            )
            sys.exit(refused[0])
        if response.status_code != 200:
            raise FetchError(f"status {response.status_code}")
        return response.content

    return fetch


def cached(fetch: Fetch, url: str, path: Path, check: Callable[[bytes], object]) -> bytes:
    """The body of a URL, from a file when a run in the last days saved it. No headers are kept."""
    if path.exists() and time.time() - path.stat().st_mtime < CACHE_SECONDS:
        return gzip.decompress(path.read_bytes())
    body = fetch(url)
    try:
        check(body)
    except ValueError:
        raise FetchError("not the expected content") from None
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(gzip.compress(body, 5))
    partial.replace(path)
    return body


def rows(company: Json, name: str, unit: str) -> list[Json]:
    """The facts of one name from 10-K and 10-Q filings, the oldest filing first."""
    found = [
        fact
        for group in ("us-gaap", "dei")
        for fact in company["facts"].get(group, {}).get(name, {}).get("units", {}).get(unit, [])
        if fact.get("form", "").startswith(("10-K", "10-Q"))
    ]
    return sorted(found, key=lambda fact: fact["filed"])


def is_fresh(end: str, today: date) -> bool:
    return end >= str(today - FRESH)


def newest(company: Json, names: Iterable[str], unit: str, today: date) -> tuple[str, Json] | None:
    """The first name with a fresh number, or the least old one. The last filing wins."""
    best = None
    for name in names:
        found = rows(company, name, unit)
        if not found:
            continue
        fact = max(found, key=lambda fact: (fact["end"], fact["filed"]))
        if is_fresh(fact["end"], today):
            return name, fact
        if best is None or fact["end"] > best[1]["end"]:
            best = name, fact
    return best


def state(found: tuple[str, Json] | None, today: date) -> str:
    if found is None:
        return "missing"
    return "ok" if is_fresh(found[1]["end"], today) else "old"


def moved(before: float, after: float, times: float) -> bool:
    """The number changed by this many times or more, up or down."""
    if before <= 0 or after <= 0:
        return before != after
    return max(before / after, after / before) >= times


def shares_facts(company: Json, today: date) -> Json:
    found = newest(company, [COVER_SHARES], "shares", today)
    if found and found[1]["val"] <= 0:
        found = None
    result: Json = {"state": state(found, today), "names": [found[0]] if found else [], "flags": []}
    average = newest(company, WEIGHTED_SHARES, "shares", today)
    other = newest(company, BALANCE_SHARES, "shares", today)
    if result["state"] != "ok":
        result["instead"] = [
            pair[0] for pair in (other, average) if pair and state(pair, today) == "ok"
        ]
        return result
    assert found is not None  # noqa: S101
    if (
        average
        and state(average, today) == "ok"
        and moved(average[1]["val"], found[1]["val"], 1.25)
    ):
        result["flags"].append("far from the weighted average of the income statement")
    by_end = {fact["end"]: fact["val"] for fact in rows(company, COVER_SHARES, "shares")}
    ends = sorted(by_end)[-2:]
    if len(ends) == 2 and moved(by_end[ends[0]], by_end[ends[1]], 1.25):
        result["flags"].append("changed by 1.25 times or more since the filing before")
    return result


def debt_facts(company: Json, equity_end: str | None, today: date) -> Json:
    """Which formula for debt is possible. Nothing found is never the same as a reported zero."""

    def fresh(names: Iterable[str]) -> tuple[str, Json] | None:
        found = newest(company, names, "USD", today)
        return found if state(found, today) == "ok" else None

    everything, long_term = fresh(DEBT_ALL), fresh(DEBT_LONG_TERM)
    noncurrent, current = fresh(DEBT_NONCURRENT), fresh(DEBT_CURRENT)
    others = [name for name in DEBT_OTHER if fresh([name])]
    if everything:
        path, used = "one number for all debt", [everything]
    elif long_term:
        path, used = "long-term debt with its current part", [long_term]
    elif noncurrent and current and noncurrent[1]["end"] == current[1]["end"]:
        path, used = "noncurrent and current part", [noncurrent, current]
    elif noncurrent:
        path, used = "noncurrent part only", [noncurrent]
    elif current or others:
        path, used = "other names only", [pair for name in others if (pair := fresh([name]))]
        used += [current] if current else []
    else:
        every = (*DEBT_ALL, *DEBT_LONG_TERM, *DEBT_NONCURRENT, *DEBT_CURRENT, *DEBT_OTHER)
        path, used = ("only old numbers" if newest(company, every, "USD", today) else "nothing"), []
    flags = []
    if used and all(fact["val"] == 0 for _, fact in used):
        flags.append("reported as zero")
    if used and any(fact["end"] != equity_end for _, fact in used):
        flags.append("another date than equity")
    if path.startswith(("long-term", "noncurrent")) and fresh(DEBT_SHORT):
        flags.append("short-term borrowing is a separate number")
    if (
        long_term
        and noncurrent
        and current
        and long_term[1]["end"] == noncurrent[1]["end"] == current[1]["end"]
        and moved(noncurrent[1]["val"] + current[1]["val"], long_term[1]["val"], 1.1)
    ):
        flags.append("two formulas differ by 1.1 times or more")
    unknown = [
        name
        for name in company["facts"].get("us-gaap", {})
        if DEBT_LIKE.search(name)
        and not NOT_DEBT.search(name)
        and name not in DEBT_KNOWN
        and any(
            "start" not in fact and is_fresh(fact["end"], today)
            for fact in rows(company, name, "USD")
        )
    ]
    names = [name for name, _ in used]
    return {"path": path, "names": names, "flags": flags, "unknown": unknown}


# A period is (start, end). Its facts are in the order of filing: the last one is in force.
Periods = dict[tuple[date, date], list[Json]]


def periods(company: Json, name: str, unit: str) -> Periods:
    result: Periods = {}
    for fact in rows(company, name, unit):
        if "start" in fact:
            key = date.fromisoformat(fact["start"]), date.fromisoformat(fact["end"])
            result.setdefault(key, []).append(fact)
    return result


def days(period: tuple[date, date]) -> int:
    return (period[1] - period[0]).days


def near(one: date, other: date) -> bool:
    return abs((one - other).days) <= 10  # years of 52 or 53 weeks do not end on the same day


def last_twelve_months(found: Periods) -> Json:
    """Year + this year to date - the same months of last year, or why that is not possible.

    A 10-Q has the quarter and the year to date with the same end, so the start decides.
    """
    years = [period for period in found if 350 <= days(period) <= 380]
    if not years:
        return {"reason": "no full year"}
    year = max(years, key=lambda period: period[1])
    end = max(period[1] for period in found if days(period) >= 80)
    if end == year[1]:
        return {"end": end, "used": [year], "value": found[year][-1]["val"], "method": "10-K"}
    now = [p for p in found if p[1] == end and near(p[0], year[1] + timedelta(days=1))]
    if not now:
        return {"reason": "no year to date after the last full year", "end": end}
    to_date = max(now, key=days)
    before = [
        p
        for p in found
        if near(p[0], to_date[0] - timedelta(days=365))
        and near(p[1], to_date[1] - timedelta(days=365))
    ]
    if not before:
        return {"reason": "no same months of last year", "end": end}
    prior = max(before, key=lambda p: found[p][-1]["filed"])
    value = found[year][-1]["val"] + found[to_date][-1]["val"] - found[prior][-1]["val"]
    return {"end": end, "used": [year, to_date, prior], "value": value, "method": "10-K and 10-Q"}


def eps_facts(company: Json, today: date) -> Json:
    tried = [(name, last_twelve_months(periods(company, name, EPS_UNIT))) for name in EPS]
    tried = [pair for pair in tried if periods(company, pair[0], EPS_UNIT)]
    if not tried:
        return {"state": "missing", "names": [], "flags": [], "reason": "no EPS for the company"}
    usable = [pair for pair in tried if "value" in pair[1]]
    fresh = [pair for pair in usable if is_fresh(str(pair[1]["end"]), today)]
    if not fresh:
        name, best = (usable or tried)[0]
        if usable:
            return {"state": "old", "names": [name], "flags": [], "reason": "old"}
        return {"state": "missing", "names": [name], "flags": [], "reason": best["reason"]}
    name, ttm = fresh[0]
    found, flags = periods(company, name, EPS_UNIT), []
    year = ttm["used"][0]
    if any(near(p[1], year[1]) and 80 <= days(p) <= 100 for p in found):
        flags.append("Q4 is reported")
    elif any(near(p[0], year[0]) and 255 <= days(p) <= 290 for p in found):
        flags.append("Q4 only as year - nine months")
    else:
        flags.append("Q4 not possible")
    if not near(year[1], date(year[1].year, 12, 31)) and not near(
        year[1], date(year[1].year - 1, 12, 31)
    ):
        flags.append("fiscal year does not end in December")
    if any(p[1] == ttm["end"] and p != ttm["used"][1] for p in found if len(ttm["used"]) > 1):
        flags.append("quarter and year to date end on the same day")
    if ttm["value"] < 0:
        flags.append("loss")
    shares = next((s for n in WEIGHTED_SHARES if (s := periods(company, n, "shares"))), {})
    split = [
        p
        for p in ttm["used"]
        if p in shares and moved(shares[p][0]["val"], shares[p][-1]["val"], SPLIT)
    ]
    if split:
        flags.append("shares of a used period were restated (split)")
    if len(ttm["used"]) == 3:
        year, _, prior = ttm["used"]
        # Last year's months are on the new basis, the full year is still on the old one.
        if prior in split and year in shares:
            if_mixed = moved(shares[year][-1]["val"], shares[prior][-1]["val"], SPLIT)
            flags += ["EPS before and after a split are mixed"] if if_mixed else []
    if any(found[p][-1]["val"] != found[p][0]["val"] for p in ttm["used"] if p not in split):
        flags.append("EPS of a used period was restated")
    if any(fact["form"].endswith("/A") for p in ttm["used"] for fact in found[p]):
        flags.append("an amended filing is used")
    income = last_twelve_months(periods(company, "NetIncomeLoss", "USD"))
    current = [p for p in shares if p[1] == ttm["end"]]
    if income.get("end") == ttm["end"] and "value" in income and current:
        count = shares[min(current, key=days)][-1]["val"]
        if count > 0:
            gap = abs(income["value"] / count - ttm["value"]) / max(abs(ttm["value"]), 0.01)
            flags += [f"more than {x}% from net income / shares" for x in (5, 25) if gap > x / 100]
    else:
        flags.append("net income / shares could not be compared")
    return {"state": "ok", "names": [name], "flags": flags, "method": ttm["method"]}


def measure(company: Json, today: date) -> Json:
    equity = newest(company, EQUITY, "USD", today)
    filed = [
        fact["filed"]
        for group in company["facts"].values()
        for concept in group.values()
        for unit in concept["units"].values()
        for fact in unit
    ]
    reports = [
        fact
        for name in (*EQUITY, "Assets", COVER_SHARES)
        for unit in ("USD", "shares")
        for fact in rows(company, name, unit)
    ]
    last = max(reports, key=lambda fact: fact["filed"], default=None)
    return {
        "shares": shares_facts(company, today),
        "eps": eps_facts(company, today),
        "equity": {
            "state": state(equity, today),
            "names": [equity[0]] if equity else [],
            "flags": ["negative or zero"] if equity and equity[1]["val"] <= 0 else [],
        },
        "debt": debt_facts(company, equity[1]["end"] if equity else None, today),
        "first_filed": min(filed, default=None),
        "last_filing": last["accn"] if last else None,
        "us_gaap": "us-gaap" in company["facts"],
    }


def plain(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", symbol.upper())


def check_page(body: bytes) -> None:
    if b"</table>" not in body:
        raise ValueError


def cover_classes(html: str) -> list[tuple[str, int]]:
    """(symbol or "", how many share counts) for every share class on the cover page of a filing."""
    table = html.split("</table>")[0]
    sections: list[Json] = [{"symbols": [], "counts": 0}]
    for kind, row in re.findall(r'<tr class="(\w+)">(.*?)</tr>', table, re.DOTALL):
        if kind == "rh":
            sections.append({"symbols": [], "counts": 0})
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL)
        texts = [re.sub(r"<[^>]+>|&#160;|&nbsp;|\s+", " ", cell).strip() for cell in cells]
        filled = [text for text in texts[1:] if text]
        if texts and texts[0] == "Trading Symbol":
            sections[-1]["symbols"] += filled
        elif texts and texts[0] == "Entity Common Stock, Shares Outstanding":
            sections[-1]["counts"] += len(filled)
    return [
        (plain(section["symbols"][0]) if section["symbols"] else "", section["counts"])
        for section in sections
        if section["counts"]
    ]


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.1%})" if whole else "0/0"


def tally(items: Iterable[str]) -> dict[str, int]:
    return dict(Counter(items).most_common())


def listing(symbols: Iterable[str]) -> str:
    found = sorted(symbols)
    return f"{len(found)}: {' '.join(found)}" if found else "0"


def flagged(facts: dict[str, Json], kind: str) -> dict[str, str]:
    by_flag: dict[str, list[str]] = {}
    for symbol, found in facts.items():
        for flag in found[kind]["flags"]:
            by_flag.setdefault(flag, []).append(symbol)
    return {
        flag: str(len(symbols)) if flag in COUNT_ONLY else listing(symbols)
        for flag, symbols in sorted(by_flag.items())
    }


def sec(fetch: Fetch, today: date, cache: Path) -> Json:
    with REFERENCE.open(encoding="utf-8", newline="") as file:
        members = [row for row in csv.DictReader(file) if not row["valid_to"]]
    sectors = {row["symbol"]: row["sector"] for row in members}
    try:
        tickers = json.loads(cached(fetch, SEC_TICKERS, cache / "tickers.json.gz", json.loads))
    except FetchError as error:
        sys.exit(f"stopped: the list of CIKs could not be read ({error})")
    listed = {row["ticker"]: row for row in tickers.values()}
    ciks: dict[str, int] = {}
    other_name = []
    for member in members:
        entry = listed.get(member["symbol"].replace(".", "-"))
        if entry is None:
            continue
        ciks[member["symbol"]] = entry["cik_str"]
        ours, theirs = plain(member["name"]), plain(entry["title"])
        if ours.removeprefix("THE")[:4] != theirs.removeprefix("THE")[:4]:
            other_name.append(member["symbol"])

    # One company can have several symbols. Its facts are read once.
    companies: dict[int, list[str]] = {}
    for symbol, cik in ciks.items():
        companies.setdefault(cik, []).append(symbol)
    facts: dict[str, Json] = {}  # by the first symbol of the company
    failed: dict[str, str] = {}
    covers: dict[str, list[tuple[str, int]]] = {}
    in_a_row = 0

    def facts_of(cik: int) -> bytes:
        url = SEC_FACTS.format(cik=cik)
        return cached(fetch, url, cache / f"facts-{cik}.json.gz", json.loads)

    def download(cik: int) -> str:
        """Only fills the cache, so that not all companies are in memory together."""
        try:
            facts_of(cik)
        except FetchError as error:
            return str(error)
        return ""

    pool = ThreadPoolExecutor(SEC_THREADS)
    downloads = {cik: pool.submit(download, cik) for cik in companies}
    for number, (cik, symbols) in enumerate(companies.items(), start=1):
        if number % 25 == 0:
            print(f"  {number}/{len(companies)} companies", file=sys.stderr)
        name = symbols[0]
        try:
            problem = downloads[cik].result()
        except SystemExit:
            pool.shutdown(cancel_futures=True)
            raise
        if problem:
            failed[name] = problem
            in_a_row += problem != "status 404"
            if in_a_row == 10:
                pool.shutdown(cancel_futures=True)
                sys.exit("stopped: 10 companies in a row failed. Check the network and run again.")
            continue
        in_a_row = 0
        try:
            found = measure(json.loads(facts_of(cik)), today)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            failed[name] = f"unexpected data ({type(error).__name__})"
            continue
        facts[name] = found
        if (found["shares"]["state"] != "ok" or len(symbols) > 1) and found["last_filing"]:
            filing = found["last_filing"].replace("-", "")
            url = SEC_COVER.format(cik=cik, filing=filing)
            try:
                page = cached(fetch, url, cache / f"cover-{cik}-{filing}.htm.gz", check_page)
                covers[name] = cover_classes(page.decode(errors="replace"))
            except FetchError as error:
                failed[f"{name} (cover page)"] = str(error)

    pool.shutdown()
    owner = {symbol: symbols[0] for symbols in companies.values() for symbol in symbols}

    def by_symbol(good: Callable[[Json], bool]) -> list[str]:
        return [s for s in sectors if owner.get(s) in facts and good(facts[owner[s]])]

    def table(good: list[str]) -> dict[str, str]:
        size = Counter(sectors.values())
        found = Counter(sectors[symbol] for symbol in good)
        return {sector: percent(found[sector], size[sector]) for sector in sorted(size)}

    def value(kind: str) -> Json:
        good = by_symbol(lambda f: f[kind]["state"] == "ok")
        names = tally(name for f in facts.values() for name in f[kind]["names"])
        return {
            "complete": percent(len(good), len(sectors)),
            "old": listing(by_symbol(lambda f: f[kind]["state"] == "old")),
            "missing": listing(by_symbol(lambda f: f[kind]["state"] == "missing")),
            "names (companies)": names,
            "by sector": table(good),
            "warnings": flagged(facts, kind),
        }

    def on_cover(symbol: str) -> bool:
        classes = covers.get(owner.get(symbol, ""), [])
        single = len(classes) == 1 and len(companies[ciks[symbol]]) == 1
        return single or (plain(symbol), 1) in classes

    shares, eps, equity = value("shares"), value("eps"), value("equity")
    gaps = by_symbol(lambda f: f["shares"]["state"] != "ok")
    shares["empty, limit is 10%"] = percent(
        len(sectors) - len(by_symbol(lambda f: f["shares"]["state"] == "ok")), len(sectors)
    )
    shares["gaps with another name"] = tally(
        name for f in facts.values() for name in f["shares"].get("instead", [])
    )
    shares["gaps without another name"] = listing(
        s for s in gaps if not facts[owner[s]]["shares"]["instead"]
    )
    shares["gaps with this symbol on the cover page"] = percent(
        sum(on_cover(s) for s in gaps), len(gaps)
    )
    shares["gaps not solved by the cover page"] = listing(s for s in gaps if not on_cover(s))
    eps["method"] = tally(f["eps"]["method"] for f in facts.values() if "method" in f["eps"])
    eps["why not"] = tally(f["eps"]["reason"] for f in facts.values() if "reason" in f["eps"])

    paths = tally(facts[owner[s]]["debt"]["path"] for s in sectors if owner.get(s) in facts)
    whole = by_symbol(lambda f: f["debt"]["path"] in DEBT_WHOLE)
    debt = {
        "complete (first three formulas)": percent(len(whole), len(sectors)),
        "by sector": table(whole),
        "formula": {path: percent(count, len(sectors)) for path, count in paths.items()},
        "formula by sector": {
            sector: tally(
                facts[owner[s]]["debt"]["path"]
                for s in sectors
                if sectors[s] == sector and owner.get(s) in facts
            )
            for sector in sorted(set(sectors.values()))
        },
        "not found, which is not zero": listing(
            by_symbol(lambda f: f["debt"]["path"] == "nothing")
        ),
        "only old numbers": listing(by_symbol(lambda f: f["debt"]["path"] == "only old numbers")),
        "names (companies)": tally(n for f in facts.values() for n in f["debt"]["names"]),
        "warnings": flagged(facts, "debt"),
        "names not in our list, companies without a complete formula": {
            sector: dict(
                Counter(
                    name
                    for symbol, f in facts.items()
                    if sectors[symbol] == sector and f["debt"]["path"] not in DEBT_WHOLE
                    for name in f["debt"]["unknown"]
                ).most_common(6)
            )
            for sector in sorted(set(sectors.values()))
        },
    }
    several = {names[0]: names for names in companies.values() if len(names) > 1}
    recent = str(today - timedelta(days=730))
    return {
        "read on": str(today),
        "symbols": len(sectors),
        "companies": len(companies),
        "facts read": len(facts),
        "failed": failed,
        "without CIK": listing(s for s in sectors if s not in ciks),
        "SEC name starts differently": listing(other_name),
        "first filing in the last two years": {
            s: f["first_filed"] for s, f in facts.items() if (f["first_filed"] or "") >= recent
        },
        "without US-GAAP": listing(s for s, f in facts.items() if not f["us_gaap"]),
        "shares": shares,
        "eps 12 months": eps,
        "equity": equity,
        "debt": debt,
        "companies with several symbols": {
            " ".join(names): {
                "shares in the API": facts[name]["shares"]["state"]
                if name in facts
                else "not read",
                "classes on the cover page": len(covers.get(name, [])),
                "symbols matched on the cover page": sum(on_cover(s) for s in names),
            }
            for name, names in several.items()
        },
        "symbols counted twice if each gets the company total": sum(
            len(names) - 1 for names in several.values()
        ),
        "gaps with two or more classes on the cover page": listing(
            s for s in gaps if len(covers.get(owner[s], [])) > 1
        ),
    }


# --- Rates and currencies ---


def treasury_days(xml: bytes) -> list[str]:
    """The days with both the discount rate and the coupon equivalent of the 13-week bill."""
    days = []
    for entry in ElementTree.fromstring(xml).findall(".//{*}properties"):  # noqa: S314
        found = [entry.findtext(f"{{*}}ROUND_B1_{kind}_13WK_2") for kind in ("CLOSE", "YIELD")]
        if all(found):
            days.append((entry.findtext("{*}INDEX_DATE") or "")[:10])
    return sorted(days)


def rates(get: Get, today: date) -> Json:
    days = treasury_days(get(TREASURY.format(year=today.year)).content)
    return {"days": len(days), "first": days[0], "last": days[-1]}


def ecb_days(xml: bytes) -> list[str]:
    """The days with both USD and THB, from which USD/THB can be calculated."""
    return sorted(
        day.attrib["time"]
        for day in ElementTree.fromstring(xml).iter()  # noqa: S314
        if "time" in day.attrib and {"USD", "THB"} <= {rate.get("currency") for rate in day}
    )


def fed_days(html: str) -> list[date]:
    rows = re.findall(r"(\d{1,2}-[A-Z]{3}-\d{2})\s*</th>\s*<td[^>]*>\s*([\d.]+|ND)", html)
    return [
        datetime.strptime(day, "%d-%b-%y").replace(tzinfo=UTC).date()
        for day, value in rows
        if value != "ND"
    ]


def fx(get: Get, today: date) -> Json:
    ecb, fed = ecb_days(get(ECB).content), fed_days(get(FED).text)
    return {
        "ecb": {"days": len(ecb), "first": ecb[0], "last": ecb[-1]},
        "fed": {"days": len(fed), "first": str(min(fed)), "last": str(max(fed))},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("commands", nargs="+", choices=("sec", "rates", "fx"))
    parser.add_argument(
        "--env-file", type=Path, default=ROOT / ".env", help="only SEC_CONTACT_EMAIL is used"
    )
    args = parser.parse_args()
    today = datetime.now(UTC).date()
    for name in args.commands:
        if name == "sec":
            email = (dotenv_values(args.env_file).get("SEC_CONTACT_EMAIL") or "").strip()
            print(f"SEC_CONTACT_EMAIL: {'set' if email else 'empty'}")
            if not email:
                return 1
            try:
                fetch = make_sec_fetch(f"personal-research {email}")
                result = sec(fetch, today, SEC_CACHE)
            except Exception as error:  # a traceback could contain the email
                sys.exit(f"stopped: {type(error).__name__} in the sec command")
        else:
            result = {"rates": rates, "fx": fx}[name](make_get("personal-research"), today)
        print(f"{name}:", json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
