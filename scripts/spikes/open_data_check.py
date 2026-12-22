"""Throwaway check for issue #8: public sources for what Alpaca does not have.

    sec    SEC EDGAR: S&P 500 symbols with a CIK, and the facts behind P/E, ROE, D/E and P/B
    rates  US Treasury: 13-week bill rates of this year
    fx     USD/THB from the ECB (through the euro) and from the Federal Reserve (H.10)

No keys. The SEC asks for a contact email: it is read from SEC_CONTACT_EMAIL in .env, sent to
sec.gov only, and never printed. The output contains counts, dates and names, never values.
"""

import argparse
import csv
import json
import re
import sys
import time
from collections.abc import Callable, Iterable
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
TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_bill_rates&field_tdr_date_value={year}"
)
ECB = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
FED = "https://www.federalreserve.gov/releases/h10/hist/dat00_th.htm"
SECONDS_BETWEEN = 0.5  # the SEC allows 10 requests per second

SAMPLE = ("AAPL", "MSFT", "JPM", "XOM", "KO", "GE", "NVDA", "TSLA", "BRK.B", "PLD")
CONCEPTS = {  # what we need, and the names that companies use for it
    "eps": ("EarningsPerShareDiluted", "EarningsPerShareBasic"),
    "net income": ("NetIncomeLoss", "ProfitLoss"),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "liabilities": ("Liabilities",),
    "debt": ("LongTermDebt", "LongTermDebtNoncurrent"),
    "shares": ("EntityCommonStockSharesOutstanding",),
}
FRESH = timedelta(days=200)  # a quarter, plus the time to file it

Json = dict[str, Any]
Get = Callable[[str], httpx.Response]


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


def latest_end(facts: Json, names: Iterable[str]) -> str | None:
    """The newest period for which any of the names has a value."""
    groups = facts.get("facts", {})
    ends = [
        fact["end"]
        for name in names
        for group in groups.values()
        for unit in group.get(name, {}).get("units", {}).values()
        for fact in unit
    ]
    return max(ends, default=None)


def sec(get: Get, today: date) -> Json:
    with REFERENCE.open(encoding="utf-8", newline="") as file:
        symbols = [row["symbol"] for row in csv.DictReader(file) if not row["valid_to"]]
    listed = {row["ticker"]: row["cik_str"] for row in get(SEC_TICKERS).json().values()}
    ciks = {symbol: listed.get(symbol.replace(".", "-")) for symbol in symbols}
    companies = {}
    for symbol in SAMPLE:
        cik = ciks.get(symbol)
        if cik is None:
            companies[symbol] = "no CIK"
            continue
        facts = get(SEC_FACTS.format(cik=cik)).json()
        ends = {name: latest_end(facts, names) for name, names in CONCEPTS.items()}
        stale = [name for name, end in ends.items() if not end or end < str(today - FRESH)]
        companies[symbol] = f"missing or old: {', '.join(stale)}" if stale else "all"
    return {
        "symbols": len(symbols),
        "with_cik": sum(cik is not None for cik in ciks.values()),
        "without_cik": [symbol for symbol, cik in ciks.items() if cik is None],
        "companies": companies,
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
    args = parser.parse_args()
    today = datetime.now(UTC).date()
    for name in args.commands:
        if name == "sec":
            email = (dotenv_values(ROOT / ".env").get("SEC_CONTACT_EMAIL") or "").strip()
            print(f"SEC_CONTACT_EMAIL: {'set' if email else 'empty'}")
            if not email:
                return 1
            result = sec(make_get(f"personal-research {email}"), today)
        else:
            result = {"rates": rates, "fx": fx}[name](make_get("personal-research"), today)
        print(f"{name}:", json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
