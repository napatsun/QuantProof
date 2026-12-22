"""All values are made up. Nothing here uses the network."""

from datetime import date
from pathlib import Path

import httpx2 as httpx
import pytest
from spikes import open_data_check as check

TODAY = date(2026, 12, 22)


def facts(end: str) -> check.Json:
    names = [name for group in check.CONCEPTS.values() for name in group[:1]]
    return {"facts": {"us-gaap": {name: {"units": {"USD": [{"end": end}]}} for name in names}}}


def test_sec_matches_symbols_and_finds_old_facts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reference = tmp_path / "list.csv"
    reference.write_text("symbol,valid_to\nAAA,\nBB.B,\nCCC,\nOLD,2026-12-20\n")
    monkeypatch.setattr(check, "REFERENCE", reference)
    monkeypatch.setattr(check, "SAMPLE", ("AAA", "BB.B", "CCC"))
    tickers = {"0": {"ticker": "AAA", "cik_str": 1}, "1": {"ticker": "BB-B", "cik_str": 2}}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["User-Agent"] == "tester"
        if request.url.path.endswith("company_tickers.json"):
            return httpx.Response(200, json=tickers)
        assert "/CIK000000000" in request.url.path
        new = request.url.path.endswith("1.json")
        return httpx.Response(200, json=facts("2026-09-30" if new else "2020-09-30"))

    found = check.sec(check.make_get("tester", httpx.MockTransport(handler)), TODAY)
    assert (found["symbols"], found["with_cik"], found["without_cik"]) == (3, 2, ["CCC"])
    assert found["companies"]["AAA"] == "all"
    assert "missing or old: eps" in found["companies"]["BB.B"]
    assert found["companies"]["CCC"] == "no CIK"


def test_a_refusal_stops() -> None:
    get = check.make_get("tester", httpx.MockTransport(lambda _: httpx.Response(403)))
    with pytest.raises(SystemExit, match="status 403"):
        get(check.SEC_TICKERS)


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
