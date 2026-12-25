"""USDTHB, baht for one dollar, from two sources that are never mixed (spec 03, section 3.2)."""

import math
import re
from datetime import UTC, date, datetime
from xml.etree import ElementTree

from pipelines.providers._http import Get, SourceError

PAIR = "USDTHB"
ECB, FED = "ecb", "fed"
ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.xml"
FED_URL = "https://www.federalreserve.gov/releases/h10/hist/dat00_th.htm"
FED_DAY = re.compile(r"(\d{1,2}-[A-Z]{3}-\d{2})\s*</th>\s*<td[^>]*>\s*([\d.]+|ND)")


def read(get: Get, source: str) -> dict[date, float]:
    """All days that the source has."""
    if source == ECB:
        found = parse_ecb(get(ECB_URL))
    else:
        found = parse_fed(get(FED_URL).decode(errors="replace"))
    if not found:  # both files always have years of data
        raise SourceError("not the expected content")
    return found


def parse_ecb(xml: bytes) -> dict[date, float]:
    """THB for one euro / USD for one euro, on the days that have both."""
    found = {}
    try:
        for day in ElementTree.fromstring(xml).iter():  # noqa: S314
            if "time" not in day.attrib:
                continue
            rates = {rate.get("currency"): rate.get("rate") for rate in day}
            if (usd := rates.get("USD")) and (thb := rates.get("THB")):
                found[date.fromisoformat(day.attrib["time"])] = _positive(float(thb) / float(usd))
    except ElementTree.ParseError, ValueError, ZeroDivisionError:
        raise SourceError("not the expected content") from None
    return found


def parse_fed(html: str) -> dict[date, float]:
    """The noon rates in New York. A day with `ND` has no data."""
    try:
        return {
            datetime.strptime(day, "%d-%b-%y").replace(tzinfo=UTC).date(): _positive(float(value))
            for day, value in FED_DAY.findall(html)
            if value != "ND"
        }
    except ValueError:
        raise SourceError("not the expected content") from None


def _positive(rate: float) -> float:
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError
    return rate
