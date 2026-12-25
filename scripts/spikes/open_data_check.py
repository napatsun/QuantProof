"""Throwaway check for issue #8: public sources for what Alpaca does not have.

    rates  US Treasury: 13-week bill rates of this year
    fx     USD/THB from the ECB (through the euro) and from the Federal Reserve (H.10)

No keys. The output contains counts, dates and names, never values. The part for SEC EDGAR became
pipelines/providers/sec_edgar. As it was when decision 0006 was measured, it is in commit 98694de.
"""

import argparse
import json
import re
import sys
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any
from xml.etree import ElementTree

import httpx2 as httpx

TREASURY = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_bill_rates&field_tdr_date_value={year}"
)
ECB = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
FED = "https://www.federalreserve.gov/releases/h10/hist/dat00_th.htm"
SECONDS_BETWEEN = 0.5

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
    parser.add_argument("commands", nargs="+", choices=("rates", "fx"))
    args = parser.parse_args()
    today = datetime.now(UTC).date()
    for name in args.commands:
        result = {"rates": rates, "fx": fx}[name](make_get("personal-research"), today)
        print(f"{name}:", json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
