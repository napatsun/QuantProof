"""UST13W: the 13-week bill of the US Treasury (spec 03, section 3.2)."""

import math
from datetime import date
from xml.etree import ElementTree

from pipelines.providers._http import Get, SourceError

NAME = "us_treasury"
SERIES = "UST13W"
FIRST_YEAR = 2002  # the oldest year of the source
URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
    "?data=daily_treasury_bill_rates&field_tdr_date_value={year}"
)
COUPON_EQUIVALENT = "{*}ROUND_B1_YIELD_13WK_2"  # never ROUND_B1_CLOSE_13WK_2, the discount rate


def read_year(get: Get, year: int) -> dict[date, float]:
    """The yearly rate of each day as a fraction: 0.042 is 4.2%. It can be 0 or negative."""
    return parse(get(URL.format(year=year)))


def parse(xml: bytes) -> dict[date, float]:
    found = {}
    try:
        for entry in ElementTree.fromstring(xml).findall(".//{*}properties"):  # noqa: S314
            text = (entry.findtext(COUPON_EQUIVALENT) or "").strip()
            if not text:  # a day without this bill
                continue
            value = float(text) / 100
            if not math.isfinite(value):
                raise ValueError
            found[date.fromisoformat((entry.findtext("{*}INDEX_DATE") or "")[:10])] = value
    except ElementTree.ParseError, ValueError:
        raise SourceError("not the expected content") from None
    return found
