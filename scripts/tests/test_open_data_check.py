"""All values are made up. Nothing here uses the network."""

from datetime import date

import httpx2 as httpx
import pytest
from spikes import open_data_check as check


def test_a_refusal_stops() -> None:
    get = check.make_get("tester", httpx.MockTransport(lambda _: httpx.Response(403)))
    with pytest.raises(SystemExit, match="status 403"):
        get(check.FED)


def test_treasury_needs_both_rates() -> None:
    def entry(day: str, coupon: str) -> str:
        return (
            f"<m:properties><d:INDEX_DATE>{day}T00:00:00</d:INDEX_DATE>"
            f"<d:ROUND_B1_CLOSE_13WK_2>1.0</d:ROUND_B1_CLOSE_13WK_2>"
            f"<d:ROUND_B1_YIELD_13WK_2>{coupon}</d:ROUND_B1_YIELD_13WK_2></m:properties>"
        )

    rows = entry("2026-01-05", "1.1") + entry("2026-01-02", "1.1") + entry("2026-01-06", "")
    xml = f'<feed xmlns:m="urn:m" xmlns:d="urn:d">{rows}</feed>'
    assert check.treasury_days(xml.encode()) == ["2026-01-02", "2026-01-05"]


def test_ecb_needs_both_currencies() -> None:
    xml = (
        '<Cube xmlns="urn:e"><Cube time="2026-01-05"><Cube currency="USD" rate="1"/>'
        '<Cube currency="THB" rate="1"/></Cube>'
        '<Cube time="2026-01-06"><Cube currency="USD" rate="1"/></Cube></Cube>'
    )
    assert check.ecb_days(xml.encode()) == ["2026-01-05"]


def test_fed_skips_days_without_data() -> None:
    row = '<tr><th id="r1">{}</th>\n<td headers="r1">{}</td></tr>'
    html = row.format(" 2-JAN-26 ", " 1.5 ") + row.format("5-JAN-26", "ND")
    assert check.fed_days(html) == [date(2026, 1, 2)]
