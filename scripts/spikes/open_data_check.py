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
import contextlib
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
SEC_FILINGS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SEC_COVER = "https://www.sec.gov/Archives/edgar/data/{cik}/{filing}/R1.htm"
SEC_REPORT = "https://www.sec.gov/Archives/edgar/data/{cik}/{filing}/{name}"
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
# The cover counts issued shares, so the basic average is the one to compare with.
BASIC_SHARES = (WEIGHTED_SHARES[2], WEIGHTED_SHARES[1], WEIGHTED_SHARES[0])
EPS_UNIT = "USD/shares"
EPS_DILUTED = (
    "EarningsPerShareDiluted",
    "EarningsPerShareBasicAndDiluted",
    "IncomeLossFromContinuingOperationsPerDilutedShare",
)
EPS_BASIC = ("EarningsPerShareBasic",)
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
CLASS_RATE = "CommonStockConversionRate"  # V reports it for each class and quarter
JOIN_USD = ("NetIncomeLoss", "StockholdersEquity", "Assets")
PREFERRED = (
    "PreferredStockValue",
    "PreferredStockValueOutstanding",
    "PreferredStockIncludingAdditionalPaidInCapitalNetOfDiscount",
    "PreferredStockIncludingAdditionalPaidInCapital",
)
UNAMORTIZED = (
    "DebtInstrumentUnamortizedDiscountPremiumAndDebtIssuanceCostsNet",
    "DebtInstrumentUnamortizedDiscountPremiumNet",
)
PREFERRED_SHARES = ("PreferredStockSharesOutstanding", "PreferredStockSharesIssued")
PREFERRED_DIVIDENDS = (
    "PreferredStockDividendsIncomeStatementImpact",
    "PreferredStockDividendsAndOtherAdjustments",
    "DividendsPreferredStock",
)
COMMON_INCOME = (
    "NetIncomeLossAvailableToCommonStockholdersBasic",
    "NetIncomeLossAvailableToCommonStockholdersDiluted",
)
MINORITY = ("NetIncomeLossAttributableToNoncontrollingInterest", "MinorityInterest")
ISSUED_SHARES = "CommonStockSharesIssued"
TREASURY_SHARES = ("TreasuryStockCommonShares", "TreasuryStockShares")
FILE_NAMES = {
    *PREFERRED,
    *UNAMORTIZED,
    *MINORITY,
    "ProfitLoss",
    *PREFERRED_SHARES,
    *PREFERRED_DIVIDENDS,
    *COMMON_INCOME,
    ISSUED_SHARES,
    *TREASURY_SHARES,
    *DEBT_KNOWN,
    *JOIN_USD,
    *EQUITY,
    *EPS_DILUTED,
    *EPS_BASIC,
    *WEIGHTED_SHARES,
    *BALANCE_SHARES,
    COVER_SHARES,
    CLASS_RATE,
    "TradingSymbol",
}
VALUES = ("shares", "eps", "equity", "debt")
# Written by the companies, read by hand: note 18 of the BRK 10-Q of 2026-09-30 and "Class B Common
# Stock Conversions" in the MA 10-K of 2025. BF.B has no rate: its classes cannot be converted.
OFFICIAL_RATES = {"BRK.B": {"A": 1500.0, "B": 1.0}, "MA": {"A": 1.0, "B": 1.0}}
NOT_COMMON = re.compile(r"Preferred|Units?$|Diluted|Warrant")
PREDECESSORS = {"SYY": 96021, "XOM": 34088}  # new holding companies, checked by hand on EDGAR
DEBT_LIKE = re.compile(
    r"Debt|Borrowing|Notes|LoansPayable|CommercialPaper|LineOfCredit|AdvancesFromFederalHomeLoan"
)
ONE_FOR_ONE = re.compile(
    r"(one|share)[- ](for|to)[- ](one|share)\b|1[- ]?(:|for|to)[- ]?1\b|(same|equal) number of"
    r"|(into|for) (one|1)( \(1\))? (fully paid and non-?assessable )?share",
    re.IGNORECASE,
)
NOT_DEBT = re.compile(
    r"Securities|Receivable|FairValue|FaceAmount|Unamortized|Issuance|Maturit|Capacity|Interest"
    r"|Discount|Premium|AvailableForSale|HeldToMaturity|Collateral|Allowance|Gain|Tax|Investment"
    r"|OtherThanLongterm|Expire|AssetsCarrying|AndEquity|RepurchaseAmount|NotSubjectToMaster|ByBranch"
)
COUNT_ONLY = {  # normal for most companies, so the symbols say nothing
    "Q4 is reported",
    "Q4 only as year - nine months",
    "fiscal year does not end in December",
    "quarter and year to date end on the same day",
    "another date than equity",
    "short-term borrowing is a separate number",
    "more than 5% from net income / shares",
    "short-term borrowing is 10% of long-term debt or more",
}
SPLIT_RATIOS = (1.5, *range(2, 51))
SPLIT = 1.4  # the share count of the same period changed this many times: a split, not a buyback
SAME_PERIOD = timedelta(days=10)
FRESH = timedelta(days=200)  # the old rule, only to compare: a quarter, plus the time to file it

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


def is_fresh(end: str, since: date) -> bool:
    """`since` follows from the newest report that the company filed, not from the age."""
    return end >= str(since)


def newest(company: Json, names: Iterable[str], unit: str, since: date) -> tuple[str, Json] | None:
    """The first name with a fresh number, or the least old one.

    Of the numbers with the last end, the last filing and then the shortest period wins.
    """
    best = None
    for name in names:
        found = rows(company, name, unit)
        if not found:
            continue
        fact = max(found, key=lambda fact: (fact["end"], fact["filed"], fact.get("start", "")))
        if is_fresh(fact["end"], since):
            return name, fact
        if best is None or fact["end"] > best[1]["end"]:
            best = name, fact
    return best


def state(found: tuple[str, Json] | None, since: date) -> str:
    if found is None:
        return "missing"
    return "ok" if is_fresh(found[1]["end"], since) else "old"


def moved(before: float, after: float, times: float) -> bool:
    """The number changed by this many times or more, up or down."""
    if before <= 0 or after <= 0:
        return before != after
    return max(before / after, after / before) >= times


def fresh_value(company: Json, names: Iterable[str], unit: str, since: date) -> float | None:
    found = newest(company, names, unit, since)
    return found[1]["val"] if found and state(found, since) == "ok" else None


def shares_facts(company: Json, since: date) -> Json:
    found = newest(company, [COVER_SHARES], "shares", since)
    if found and found[1]["val"] <= 0:
        found = None
    result: Json = {"state": state(found, since), "names": [found[0]] if found else [], "flags": []}
    result["value"] = fresh_value(company, [COVER_SHARES], "shares", since)
    result["basic"] = fresh_value(company, BASIC_SHARES, "shares", since)
    result["balance"] = fresh_value(company, BALANCE_SHARES, "shares", since)
    result["issued"] = fresh_value(company, [ISSUED_SHARES], "shares", since)
    result["treasury"] = fresh_value(company, TREASURY_SHARES, "shares", since)
    average = newest(company, WEIGHTED_SHARES, "shares", since)
    other = newest(company, BALANCE_SHARES, "shares", since)
    if result["state"] != "ok":
        result["instead"] = [
            pair[0] for pair in (other, average) if pair and state(pair, since) == "ok"
        ]
        return result
    assert found is not None  # noqa: S101
    if (
        average
        and state(average, since) == "ok"
        and moved(average[1]["val"], found[1]["val"], 1.25)
    ):
        wrong = moved(average[1]["val"], found[1]["val"], 500)
        result["flags"].append(
            "weighted average has a wrong scale" if wrong else "far from the weighted average"
        )
    by_end = {fact["end"]: fact["val"] for fact in rows(company, COVER_SHARES, "shares")}
    ends = sorted(by_end)[-2:]
    if len(ends) == 2 and moved(by_end[ends[0]], by_end[ends[1]], 1.25):
        result["flags"].append("changed by 1.25 times or more since the filing before")
    return result


def debt_facts(company: Json, equity_end: str | None, since: date) -> Json:
    """Which formula for debt is possible. Nothing found is never the same as a reported zero."""

    def fresh(names: Iterable[str]) -> tuple[str, Json] | None:
        found = newest(company, names, "USD", since)
        return found if state(found, since) == "ok" else None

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
        path, used = ("only old numbers" if newest(company, every, "USD", since) else "nothing"), []
    flags = []
    if used and all(fact["val"] == 0 for _, fact in used):
        flags.append("reported as zero")
    if used and any(fact["end"] != equity_end for _, fact in used):
        flags.append("another date than equity")
    if path.startswith(("long-term", "noncurrent")) and (short := fresh(DEBT_SHORT)):
        flags.append("short-term borrowing is a separate number")
        long = sum(fact["val"] for _, fact in used)
        if short[1]["val"] >= 0.1 * long:
            flags.append("short-term borrowing is 10% of long-term debt or more")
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
            "start" not in fact and is_fresh(fact["end"], since)
            for fact in rows(company, name, "USD")
        )
    ]
    names = [name for name, _ in used]
    short = fresh(DEBT_SHORT)
    day = used[0][1]["end"] if used else ""
    same_day = short and short[1]["end"] == day
    lines = {}
    for name in company["facts"].get("us-gaap", {}):
        if name in DEBT_KNOWN or (DEBT_LIKE.search(name) and not NOT_DEBT.search(name)):
            same = [f for f in rows(company, name, "USD") if "start" not in f and f["end"] == day]
            if same:
                lines[name] = same[-1]["val"]
    return {
        "path": path,
        "names": names,
        "flags": flags,
        "unknown": unknown,
        "value": sum(fact["val"] for _, fact in used) if used else None,
        "short": short[1]["val"] if short and same_day else None,
        "lines": lines,
        "unamortized": fresh_value(company, UNAMORTIZED, "USD", since),
    }


def common_facts(company: Json, since: date) -> Json:
    """What of the equity and of the income belongs to the holders of preferred stock."""

    def year(names: Iterable[str]) -> float | None:
        for name in names:
            found = last_twelve_months(periods(company, name, "USD"))
            if "value" in found and is_fresh(str(found["end"]), since):
                return float(found["value"])
        return None

    values = [fresh_value(company, [name], "USD", since) for name in PREFERRED]
    minority = any(
        rows(company, name, "USD") and is_fresh(rows(company, name, "USD")[-1]["end"], since)
        for name in MINORITY
    )
    return {
        "preferred": max((value for value in values if value is not None), default=None),
        "preferred_shares": fresh_value(company, PREFERRED_SHARES, "shares", since),
        "dividends": year(PREFERRED_DIVIDENDS),
        "common_income": year(COMMON_INCOME),
        "income": year(["NetIncomeLoss"]),
        "all_income": None if minority else year(["ProfitLoss"]),
    }


# A period is (start, end). Its facts are in the order of filing: the last one is in force.
Period = tuple[date, date]
Periods = dict[Period, list[Json]]


def periods(company: Json, name: str, unit: str) -> Periods:
    result: Periods = {}
    for fact in rows(company, name, unit):
        if "start" in fact:
            key = date.fromisoformat(fact["start"]), date.fromisoformat(fact["end"])
            result.setdefault(key, []).append(fact)
    return result


def days(period: Period) -> int:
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


def eps_periods(company: Json, names: Iterable[str]) -> tuple[Periods, dict[Period, str]]:
    """The periods of all names. A period that has several names takes the first one.

    Some companies use one name in the 10-K and another in the 10-Q.
    """
    found: Periods = {}
    name_of: dict[Period, str] = {}
    for name in names:
        for period, facts in periods(company, name, EPS_UNIT).items():
            if period not in found:
                found[period], name_of[period] = facts, name
    return found, name_of


def split_ratio(before: float, after: float) -> float | None:
    """A usual ratio such as 4 or 1/3, or None when the change is something else."""
    change = after / before
    for ratio in SPLIT_RATIOS:
        for exact in (ratio, 1 / ratio):
            if abs(change / exact - 1) <= 0.01:
                return exact
    return None


def eps_facts(company: Json, since: date) -> Json:
    tried = [
        (names, last_twelve_months(found))
        for names in (EPS_DILUTED, EPS_BASIC)
        if (found := eps_periods(company, names)[0])
    ]
    if not tried:
        return {"state": "missing", "names": [], "flags": [], "reason": "no EPS for the company"}
    usable = [pair for pair in tried if "value" in pair[1]]
    fresh = [pair for pair in usable if is_fresh(str(pair[1]["end"]), since)]
    if not fresh:
        if usable:
            return {"state": "old", "names": [], "flags": [], "reason": "old"}
        return {"state": "missing", "names": [], "flags": [], "reason": tried[0][1]["reason"]}
    names, ttm = fresh[0]
    found, name_of = eps_periods(company, names)
    used_names = sorted({name_of[period] for period in ttm["used"]})
    flags = ["different names in one sum"] if len(used_names) > 1 else []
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
        if (
            prior in split
            and year in shares
            and moved(shares[year][-1]["val"], shares[prior][-1]["val"], SPLIT)
        ):
            ratio = split_ratio(shares[prior][0]["val"], shares[prior][-1]["val"])
            if ratio is None:
                reason = "EPS before and after a split, ratio not clear"
                return {"state": "missing", "names": [], "flags": [], "reason": reason}
            flags.append("the year is moved to the basis after a split")
            ttm["value"] += found[year][-1]["val"] * (1 / ratio - 1)
    changes = {}
    for period in ttm["used"]:
        before, after = found[period][0]["val"], found[period][-1]["val"]
        ratio = 1.0
        if period in split:
            ratio = split_ratio(shares[period][0]["val"], shares[period][-1]["val"]) or 1.0
        if before and abs(after * ratio / before - 1) > 0.10:
            if any(abs(after * scale / before - 1) < 0.02 for scale in (1e3, 1e6)):
                continue  # the first report had the wrong unit, the last one is used
            changes[f"{period[0]} {period[1]}"] = [before, after, ratio]
    if ttm["value"] < 0:
        flags.append("loss")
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
    return {
        "state": "ok",
        "names": used_names,
        "flags": flags,
        "method": ttm["method"],
        "value": ttm["value"],
        "changes": changes,
    }


def measure(company: Json, since: date) -> Json:
    equity = newest(company, EQUITY, "USD", since)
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
    balance = [fact["end"] for name in (*EQUITY, "Assets") for fact in rows(company, name, "USD")]
    income = last_twelve_months(periods(company, "NetIncomeLoss", "USD"))
    return {
        "shares": shares_facts(company, since),
        "eps": eps_facts(company, since),
        "equity": {
            "state": state(equity, since),
            "names": [equity[0]] if equity else [],
            "value": fresh_value(company, EQUITY, "USD", since),
            "flags": ["negative or zero"] if equity and equity[1]["val"] <= 0 else [],
        },
        "debt": debt_facts(company, equity[1]["end"] if equity else None, since),
        "common": common_facts(company, since),
        "first_filed": min(filed, default=None),
        "last_filing": last["accn"] if last else None,
        "last_filed": last["filed"] if last else "",
        "last_end": max(balance, default=""),
        "has_net_income": "value" in income and is_fresh(str(income["end"]), since),
        "us_gaap": "us-gaap" in company["facts"],
    }


def plain(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", symbol.upper())


def check_page(body: bytes) -> None:
    if b"</table>" not in body:
        raise ValueError


def cover_classes(html: str) -> tuple[list[tuple[str, int]], set[str]]:
    """(symbol or "", how many share counts) of every share class, and all symbols of the page."""
    table = html.split("</table>")[0]
    sections: list[Json] = [{"symbols": [], "counts": 0}]
    for kind, row in re.findall(r'<tr class="(\w+)">(.*?)</tr>', table, re.DOTALL):
        if kind == "rh":
            sections.append({"symbols": [], "counts": 0})
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.DOTALL)
        texts = [re.sub(r"<[^>]+>|&#160;|&nbsp;|\s+", " ", cell).strip() for cell in cells]
        filled = [text for text in texts[1:] if text]
        if texts and texts[0].lower().startswith("trading symbol"):
            sections[-1]["symbols"] += filled
        elif texts and re.match(r"(Entity )?Common.*Shares.*Outstanding", texts[0]):
            sections[-1]["counts"] += len(filled)
    classes = [
        (plain(section["symbols"][0]) if section["symbols"] else "", section["counts"])
        for section in sections
        if section["counts"]
    ]
    if sections[0]["counts"]:  # without a class or a registrant: the number of the company itself
        classes = classes[:1]
    return classes, {plain(symbol) for section in sections for symbol in section["symbols"]}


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


# The XBRL file of a report has what companyfacts leaves out: numbers per share class, and reports
# that the API does not have. A joint report has numbers of several registrants: only those of the
# company itself count, never those of a subsidiary.

CLASS_AXIS, ENTITY_AXIS = "StatementClassOfStockAxis", "LegalEntityAxis"


def local(name: str) -> str:
    """The name without its namespace: {uri}Name or prefix:Name."""
    return re.split(r"[}:]", name)[-1]


def class_key(member: str) -> str:
    """BRK has CommonClassBMember for shares and EquivalentClassBMember for EPS: both are B."""
    found = re.search(r"Class([A-Z]\d?)(?:[A-Z][a-z].*)?Member$", member)
    return found[1] if found else member.removesuffix("Member")


def read_report(xml: bytes, cik: int, form: str, filed: str) -> Json:
    """The facts of one report: of the whole company as in companyfacts, and per share class."""
    root = ElementTree.fromstring(xml)  # noqa: S314
    contexts: dict[str, tuple[Json, dict[str, str]]] = {}
    for context in root.iter("{http://www.xbrl.org/2003/instance}context"):
        day = {local(e.tag): (e.text or "").strip() for e in context.findall(".//{*}period/*")}
        dates = {"end": day.get("instant") or day.get("endDate", "")}
        if "startDate" in day:
            dates["start"] = day["startDate"]
        members = {
            local(e.attrib["dimension"]): local((e.text or "").strip())
            for e in context.findall(".//{*}explicitMember")
        }
        members |= {local(e.attrib["dimension"]): "typed" for e in context.iter("{*}typedMember")}
        contexts[context.attrib["id"]] = dates, members
    own = {
        contexts[e.attrib["contextRef"]][1].get(ENTITY_AXIS)
        for e in root.iterfind("{*}EntityCentralIndexKey")
        if (e.text or "").strip().isdigit() and int(e.text or 0) == cik
    }
    if not own:
        raise FetchError("the report belongs to another company")
    company: Json = {"facts": {"us-gaap": {}, "dei": {}}}
    classes: Json = {}
    symbols: dict[str, str] = {}
    for e in root:
        name = local(e.tag)
        if name not in FILE_NAMES and (NOT_DEBT.search(name) or not DEBT_LIKE.search(name)):
            continue
        if e.attrib.get("contextRef") not in contexts:
            continue
        dates, members = contexts[e.attrib["contextRef"]]
        if members.get(ENTITY_AXIS) not in own | {None}:
            continue
        rest = {axis: member for axis, member in members.items() if axis != ENTITY_AXIS}
        if set(rest) - {CLASS_AXIS}:
            continue
        key = class_key(rest[CLASS_AXIS]) if rest else ""
        text = (e.text or "").strip()
        if name == "TradingSymbol":
            symbols[plain(text)] = key
            continue
        try:
            fact = {**dates, "val": float(text), "form": form, "filed": filed, "accn": ""}
        except ValueError:  # an empty number
            continue
        per_share = "PerShare" in name or "PerDilutedShare" in name
        unit = EPS_UNIT if per_share else "shares" if "Shares" in name else "USD"
        if name == CLASS_RATE:
            unit = "pure"
        target = classes.setdefault(key, {"facts": {}}) if rest else company
        group = "dei" if name == COVER_SHARES else "us-gaap"
        names = target["facts"].setdefault(group, {})
        names.setdefault(name, {"units": {unit: []}})["units"][unit].append(fact)
    return {"company": company, "classes": classes, "symbols": symbols}


def merge(target: Json, more: Json) -> None:
    for group, names in more["facts"].items():
        for name, concept in names.items():
            units = target["facts"].setdefault(group, {}).setdefault(name, {"units": {}})["units"]
            for unit, found in concept["units"].items():
                units.setdefault(unit, []).extend(found)


def class_facts(reports: list[Json], since: date) -> Json:
    """Share counts, EPS and written conversion rates of the classes of common stock."""
    classes: Json = {}
    symbols: dict[str, str] = {}
    for report in reports:
        symbols |= report["symbols"]
        for key, found in report["classes"].items():
            merge(classes.setdefault(key, {"facts": {}}), found)
    counts, rates = {}, {}
    basic = {k: fresh_value(f, BASIC_SHARES, "shares", since) for k, f in classes.items()}
    balance = {k: fresh_value(f, BALANCE_SHARES, "shares", since) for k, f in classes.items()}
    for key, found in classes.items():
        if NOT_COMMON.search(key):
            continue
        rate = newest(found, [CLASS_RATE], "pure", since)
        if rate and state(rate, since) == "ok" and rate[1]["val"] > 0:
            rates[key] = rate[1]["val"]
        cover = newest(found, [COVER_SHARES], "shares", since)
        if state(cover, since) == "ok" and cover and cover[1]["val"] > 0:
            counts[key] = cover[1]["val"]
    eps = {}
    for key, found in classes.items():
        for names in (EPS_DILUTED, EPS_BASIC):
            by_period = eps_periods(found, names)[0]
            if by_period:
                eps[key] = by_period
                break
    return {
        "counts": counts,
        "eps": eps,
        "rates": rates,
        "symbols": symbols,
        "basic": basic,
        "balance": balance,
    }


def shares_from_classes(found: Json, symbol: str, average: float | None, words: str) -> Json:
    """The shares of a company in units of the class of the symbol.

    Only a rate that the company wrote is used. EPS per class is only there to check it.
    """
    counts, eps = found["counts"], found["eps"]
    own = found["symbols"].get(plain(symbol))
    if not counts:
        return {"how": "no shares per class", "solved": False}
    if own not in counts:  # the symbol has no class, or a name that no share count uses
        own = next(iter(counts)) if len(counts) == 1 else None
    by_eps = {}
    common = set.intersection(*(set(eps.get(key, {})) for key in counts))
    if common and len(counts) > 1:
        period = max(common, key=lambda p: (p[1], days(p)))
        base = eps[own or min(counts)][period][-1]["val"]
        by_eps = {k: eps[k][period][-1]["val"] / base for k in counts} if base else {}
    tagged = {**found["rates"], own: 1.0} if own and found["rates"] else {}
    if len(counts) == 1:
        how, rates = "one class of common stock", dict.fromkeys(counts, 1.0)
    elif counts.keys() <= OFFICIAL_RATES.get(symbol, {}).keys():
        how, rates = "rate read by hand in the report", OFFICIAL_RATES[symbol]
    elif counts.keys() <= tagged.keys():
        how, rates = "rate in the XBRL file", tagged
    elif words == "one for one":
        how, rates = "one for one in the words of the 10-K", dict.fromkeys(counts, 1.0)
    else:
        return {"how": "no written rate found", "own": own, "by eps": by_eps, "solved": False}
    total = sum(count * rates[key] for key, count in counts.items())
    fits = None if average is None else not moved(average, total, 1.25)
    if fits is False:
        how += ", but does not fit the average"
    return {
        "how": how,
        "own": own,
        "by eps": by_eps,
        "rates": {key: rates[key] for key in counts},
        "total": total,
        "solved": fits is not False,
    }


def report_list(body: bytes) -> list[Json]:
    """The 10-K and 10-Q filings of a company, the newest first."""
    recent = json.loads(body)["filings"]["recent"]
    return [
        {"form": form, "filed": day, "end": end, "accn": number, "document": document}
        for form, day, end, number, document in zip(
            recent["form"],
            recent["filingDate"],
            recent["reportDate"],
            recent["accessionNumber"],
            recent["primaryDocument"],
            strict=True,
        )
        if form in ("10-K", "10-Q", "10-KT", "10-QT")
    ]


def since_report(filings: list[Json]) -> date | None:
    """Numbers from this day on belong to the newest report. Its period decides, not today."""
    ends = [date.fromisoformat(filing["end"]) for filing in filings if filing["end"]]
    return max(ends) - SAME_PERIOD if ends else None


def conversion_words(html: str) -> str:
    """How a 10-K describes the conversion of a share class. The ratio itself is read by hand."""
    text = re.sub(r"<[^>]+>|&#\d+;|&nbsp;|\s+", " ", html)
    text = re.sub(r"\s+", " ", text)
    about = [
        sentence
        for sentence in re.split(r"(?<=[a-z)]\.) ", text)
        if len(sentence) < 2000
        and re.search(r"\bconver(t|s)", sentence, re.IGNORECASE)
        and re.search(r"\bclass [a-z]\b", sentence, re.IGNORECASE)
    ]
    if any(ONE_FOR_ONE.search(sentence) for sentence in about):
        return "one for one"
    return "other words, read by hand" if about else "not in the 10-K"


def same_history(old: Json, new: Json) -> tuple[int, int]:
    """(equal, all) numbers of periods that both CIKs report. A safe join needs them all equal."""
    equal = total = 0
    for names, unit in ((JOIN_USD, "USD"), (EPS_DILUTED, EPS_UNIT)):
        for name in names:
            before = {(f.get("start"), f["end"]): f["val"] for f in rows(old, name, unit)}
            after = {(f.get("start"), f["end"]): f["val"] for f in rows(new, name, unit)}
            both = before.keys() & after.keys()
            total += len(both)
            equal += sum(before[key] == after[key] for key in both)
    return equal, total


class Files:
    """Reads the reports of the companies with a gap, and counts what that costs."""

    def __init__(self, fetch: Fetch, cache: Path) -> None:
        self.cache = cache
        self.requests: Counter[str] = Counter()
        self.bytes: Counter[str] = Counter()
        self.seconds: dict[str, float] = {}
        self.lock = threading.Lock()
        self.fetch = fetch
        self.failed: dict[str, str] = {}  # not asked again in this run

    def get(self, kind: str, url: str, name: str, check: Callable[[bytes], object]) -> bytes:
        def counted(address: str) -> bytes:
            if address in self.failed:
                raise FetchError(self.failed[address])
            start = time.monotonic()
            try:
                body = self.fetch(address)
            except FetchError as error:
                self.failed[address] = str(error)
                raise
            with self.lock:
                self.requests[kind] += 1
                self.bytes[kind] += len(body)
                self.seconds[kind] = self.seconds.get(kind, 0) + time.monotonic() - start
            return body

        return cached(counted, url, self.cache / f"{name}.gz", check)

    def filings(self, cik: int) -> list[Json]:
        url = SEC_FILINGS.format(cik=cik)
        body = self.get("lists of filings", url, f"filings-{cik}.json", json.loads)
        return [{**filing, "cik": cik} for filing in report_list(body)]

    def report(self, filing: Json) -> bytes:
        cik = filing["cik"]
        number = filing["accn"].replace("-", "")
        document = re.sub(r"\.html?$", "_htm.xml", filing["document"])
        url = SEC_REPORT.format(cik=cik, filing=number, name=document)
        return self.get("XBRL files", url, f"report-{cik}-{number}.xml", check_xml)

    def conversion(self, cik: int) -> str:
        years = [f for f in self.filings(cik) if f["form"] == "10-K"]
        if not years:
            return "no 10-K"
        number = years[0]["accn"].replace("-", "")
        url = SEC_REPORT.format(cik=cik, filing=number, name=years[0]["document"])
        body = self.get("10-K texts", url, f"text-{cik}-{number}.htm", lambda _: None)
        return conversion_words(body.decode(errors="replace"))

    def needed(self, cik: int, with_year: bool) -> list[Json]:
        """The newest report, and the newest 10-K when the EPS of a year can be missing."""
        filings = self.filings(cik)
        newest_year = (
            [f for f in filings if f["form"] in ("10-K", "10-KT")][:1] if with_year else []
        )
        return filings[:1] + [f for f in newest_year if f not in filings[:1]]

    def download(self, cik: int, with_year: bool) -> str:
        problem = ""
        try:
            wanted = self.needed(cik, with_year)
        except FetchError as error:
            return str(error)
        for filing in wanted:
            try:
                self.report(filing)
            except FetchError as error:
                problem = str(error)
        return problem


def check_xml(body: bytes) -> None:
    if b"contextRef" not in body:
        raise ValueError


def with_files(
    files: Files, api: Json, cik: int, old_cik: int | None, with_year: bool, since: date
) -> Json:
    """The four values again, from the API and the reports together."""
    merged = json.loads(json.dumps(api))
    filings = files.needed(cik, with_year)
    joined = None
    if old_cik:
        url = SEC_FACTS.format(cik=old_cik)
        old = json.loads(files.get("facts of an old CIK", url, f"facts-{old_cik}.json", json.loads))
        joined = same_history(old, merged)
        if joined[0] == joined[1] > 0:  # without a common number nothing shows that it is safe
            merge(merged, old)
            seen = {filing["accn"] for filing in filings}
            filings += [f for f in files.needed(old_cik, True) if f["accn"] not in seen]
    reports = []
    for filing in filings:
        try:
            body = files.report(filing)
            reports.append(read_report(body, filing["cik"], filing["form"], filing["filed"]))
        except FetchError:  # already in the list of failures
            continue
    for report in reports:
        merge(merged, report["company"])
    found = measure(merged, since)
    average = newest(merged, WEIGHTED_SHARES, "shares", since)
    classes = class_facts(reports, since)
    found |= {"classes": classes, "joined": joined, "reports": len(reports)}
    found["average"] = average[1]["val"] if average and state(average, since) == "ok" else None
    found["eps_classes"] = {}
    for key, by_period in classes["eps"].items():
        ttm = last_twelve_months(by_period)
        if "value" in ttm and is_fresh(str(ttm["end"]), since):
            found["eps_classes"][key] = ttm["value"]
    return found


def files_result(
    before: dict[str, Json],
    after: dict[str, Json],
    owner: dict[str, str],
    sectors: dict[str, str],
    not_in_api: dict[str, int],
    conversions: dict[str, str],
    files: Files,
) -> Json:
    """Complete before and after reading the reports, by cause, with the symbols still missing."""

    def cause(symbol: str, kind: str) -> str:
        name = owner[symbol]
        found = after.get(name)
        if symbol in PREDECESSORS:
            return "history is under an old CIK"
        if name in not_in_api:
            return "report is not in the API"
        per_class = found and (
            found["classes"]["counts"] if kind == "shares" else found["classes"]["eps"]
        )
        if kind in ("shares", "eps") and per_class:
            return "only per share class"
        return "not reported as one number for the company"

    how: dict[str, str] = {}
    solved_by_class: set[str] = set()
    checks = {}
    for symbol, name in owner.items():
        found = after.get(name)
        if not found or (before[name]["shares"]["state"] == "ok" and name not in not_in_api):
            continue
        if found["shares"]["state"] == "ok":
            how[symbol] = "one number for the company"
            continue
        words = conversions.get(name, "")
        result = shares_from_classes(found["classes"], symbol, found["average"], words)
        how[symbol] = result["how"]
        if result["solved"]:
            solved_by_class.add(symbol)
        by_eps, rates = result.get("by eps", {}), result.get("rates", {})
        if any(abs(value - rates.get(key, 0)) > 0.02 for key, value in by_eps.items()):
            checks[symbol] = " ".join(
                f"{key}={value:.4g} (written {rates.get(key, 'no')})"
                for key, value in sorted(by_eps.items())
            )

    def good_before(symbol: str, kind: str) -> bool:
        found = before.get(owner.get(symbol, ""))
        if not found:
            return False
        if kind == "debt":
            return found["debt"]["path"] in DEBT_WHOLE
        return bool(found[kind]["state"] == "ok")

    def good_after(symbol: str, kind: str) -> bool:
        found = after.get(owner.get(symbol, ""))
        if not found:
            return good_before(symbol, kind)
        if kind == "debt":
            return found["debt"]["path"] in DEBT_WHOLE
        if found[kind]["state"] == "ok":
            return True
        if kind == "shares":
            return symbol in solved_by_class
        if kind == "eps":
            own = found["classes"]["symbols"].get(plain(symbol))
            return own in found["eps_classes"] or len(found["eps_classes"]) == 1
        return False

    values: Json = {}
    for kind in VALUES:
        gaps = [s for s in sectors if s in owner and not good_before(s, kind)]
        solved = {s for s in gaps if good_after(s, kind)}
        causes = {s: cause(s, kind) for s in gaps}
        values[kind] = {
            "before": percent(sum(good_before(s, kind) for s in sectors), len(sectors)),
            "after": percent(sum(good_after(s, kind) for s in sectors), len(sectors)),
            "by cause": {
                name: f"{sum(causes[s] == name for s in solved)} of {count} solved"
                for name, count in tally(causes.values()).items()
            },
            "still missing": {
                name: listing(s for s in gaps if causes[s] == name and s not in solved)
                for name in sorted({causes[s] for s in gaps if s not in solved})
            },
        }
    groups: dict[str, list[str]] = {}
    for symbol, text in how.items():
        groups.setdefault(text, []).append(symbol)
    choices: dict[str, list[str]] = {}
    for symbol, name in owner.items():
        found = after.get(name)
        if found and found["eps"]["state"] != "ok" and found["eps_classes"]:
            own = found["classes"]["symbols"].get(plain(symbol))
            tied = own in found["eps_classes"]
            choices.setdefault("tied to a class" if tied else "class not tied", []).append(symbol)
    return {
        "companies read": len(after),
        "values": values,
        "shares, how": {text: listing(symbols) for text, symbols in sorted(groups.items())},
        "EPS of a class / EPS of the listed class, only to check": checks,
        "eps only per class": {text: listing(symbols) for text, symbols in choices.items()},
        "old CIK, equal numbers of the same periods": {
            s: percent(*after[owner[s]]["joined"]) for s in PREDECESSORS if owner.get(s) in after
        },
        "cost in this run": {
            kind: f"{count} requests, {files.bytes[kind] / 1e6:.0f} MB, "
            f"{files.seconds[kind] / count:.1f} s each"
            for kind, count in files.requests.items()
        },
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
    covers: dict[str, tuple[list[tuple[str, int]], set[str]]] = {}
    not_in_api: dict[str, int] = {}
    sinces: dict[str, date] = {}
    by_age: dict[str, Json] = {}  # the same values with the old rule of 200 days
    in_a_row = 0
    files = Files(fetch, cache)

    def facts_of(cik: int) -> bytes:
        url = SEC_FACTS.format(cik=cik)
        return cached(fetch, url, cache / f"facts-{cik}.json.gz", json.loads)

    def download(cik: int) -> str:
        """Only fills the cache, so that not all companies are in memory together."""
        try:
            facts_of(cik)
        except FetchError as error:
            return str(error)
        with contextlib.suppress(FetchError):  # reported below
            files.filings(cik)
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
            data = json.loads(facts_of(cik))
            try:
                filings = files.filings(cik)
                since = since_report(filings)
                if since is None and name in PREDECESSORS:
                    since = since_report(files.filings(PREDECESSORS[name]))
            except FetchError as error:
                failed[f"{name} (list of filings, so only the age is checked)"] = str(error)
                filings, since = [], None
            sinces[name] = since or today - FRESH
            by_age[name] = measure(data, today - FRESH)
            found = measure(data, sinces[name])
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            failed[name] = f"unexpected data ({type(error).__name__})"
            continue
        facts[name] = found
        newer = [f for f in filings if f["filed"] > found["last_filed"]]
        if newer and found["last_end"] < str(sinces[name]):
            not_in_api[name], found["last_filing"] = len(newer), newer[0]["accn"]
        if (found["shares"]["state"] != "ok" or len(symbols) > 1) and found["last_filing"]:
            filing = found["last_filing"].replace("-", "")
            url = SEC_COVER.format(cik=cik, filing=filing)
            try:
                page = cached(fetch, url, cache / f"cover-{cik}-{filing}.htm.gz", check_page)
                covers[name] = cover_classes(page.decode(errors="replace"))
            except FetchError as error:
                failed[f"{name} (cover page)"] = str(error)

    # The reports themselves, for the companies where one of the four values has a gap.
    gap = {
        name: found["eps"]["state"] != "ok"
        for name, found in facts.items()
        if name in PREDECESSORS
        or name in not_in_api
        or found["debt"]["path"] not in DEBT_WHOLE
        or any(found[kind]["state"] != "ok" for kind in ("shares", "eps", "equity"))
    }
    waiting = {name: pool.submit(files.download, ciks[name], year) for name, year in gap.items()}
    after: dict[str, Json] = {}
    for number, (name, year) in enumerate(gap.items(), start=1):
        if number % 25 == 0:
            print(f"  {number}/{len(gap)} companies with a gap", file=sys.stderr)
        try:
            problem = waiting[name].result()
        except SystemExit:
            pool.shutdown(cancel_futures=True)
            raise
        if problem:
            failed[f"{name} (reports)"] = problem
        try:
            api, old = json.loads(facts_of(ciks[name])), PREDECESSORS.get(name)
            after[name] = with_files(files, api, ciks[name], old, year, sinces[name])
        except FetchError as error:
            failed[f"{name} (reports)"] = str(error)
        except (KeyError, TypeError, ValueError, AttributeError, ElementTree.ParseError) as error:
            failed[f"{name} (reports)"] = f"unexpected data ({type(error).__name__})"

    conversions: dict[str, str] = {}
    many = {n: ciks[n] for n, f in after.items() if len(f["classes"]["counts"]) > 1}
    texts = {name: pool.submit(files.conversion, cik) for name, cik in many.items()}
    for name, text in texts.items():
        try:
            conversions[name] = text.result()
        except FetchError as error:
            failed[f"{name} (text of the 10-K)"] = str(error)
        except SystemExit:
            pool.shutdown(cancel_futures=True)
            raise

    pool.shutdown()
    owner = {symbol: symbols[0] for symbols in companies.values() for symbol in symbols}

    def complete(measured: dict[str, Json], symbol: str, kind: str) -> bool:
        found = measured.get(owner[symbol])
        if found is None:
            return False
        if kind == "debt":
            return found["debt"]["path"] in DEBT_WHOLE
        return bool(found[kind]["state"] == "ok")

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

    def on_cover(symbol: str) -> str:
        """How the cover page of the newest report gives the shares of a symbol."""
        classes, symbols = covers.get(owner.get(symbol, ""), ([], set()))
        if (plain(symbol), 1) in classes:
            return "the class of this symbol"
        if len(companies[ciks[symbol]]) > 1 or plain(symbol) not in symbols:
            return "no"
        if [name for name, _ in classes].count("") == len(classes) == 1:
            return "one number for the company"
        return "several classes, not tied to the symbol" if classes else "no"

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
    shares["gaps on the cover page of the newest report"] = tally(on_cover(s) for s in gaps)
    shares["gaps with several classes"] = listing(
        s for s in gaps if on_cover(s).startswith("several")
    )
    shares["gaps not on the cover page"] = listing(s for s in gaps if on_cover(s) == "no")
    tied = [s for s in gaps if on_cover(s) != "no" and not on_cover(s).startswith("several")]
    good = by_symbol(lambda f: f["shares"]["state"] == "ok")
    shares["complete with the cover page, one class"] = percent(len(good + tied), len(sectors))
    shares["complete with the cover page, sum of classes too"] = percent(
        len(good) + sum(on_cover(s) != "no" for s in gaps), len(sectors)
    )
    eps_gaps = by_symbol(lambda f: f["eps"]["state"] != "ok")
    eps["gaps with net income of 12 months"] = listing(
        s for s in eps_gaps if facts[owner[s]]["has_net_income"]
    )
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
        "filed 10-K and 10-Q that the API does not have": not_in_api,
        "complete when only the age counts (200 days)": {
            kind: percent(sum(complete(by_age, s, kind) for s in owner), len(sectors))
            for kind in VALUES
        },
        "young enough, but not of the newest report": {
            kind: listing(
                s for s in owner if complete(by_age, s, kind) and not complete(facts, s, kind)
            )
            for kind in VALUES
        },
        "without US-GAAP": listing(s for s, f in facts.items() if not f["us_gaap"]),
        "shares": shares,
        "eps 12 months": eps,
        "equity": equity,
        "debt": debt,
        "conversion of classes, words in the newest 10-K": {
            words: listing(s for s, found in conversions.items() if found == words)
            for words in sorted(set(conversions.values()))
        },
        "with the reports themselves": files_result(
            facts, after, owner, sectors, not_in_api, conversions, files
        ),
        "companies with several symbols": {
            " ".join(names): {
                "shares in the API": facts[name]["shares"]["state"]
                if name in facts
                else "not read",
                "classes on the cover page": len(covers[name][0]) if name in covers else 0,
                "symbols matched on the cover page": sum(on_cover(s) != "no" for s in names),
            }
            for name, names in several.items()
        },
        "symbols counted twice if each gets the company total": sum(
            len(names) - 1 for names in several.values()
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
