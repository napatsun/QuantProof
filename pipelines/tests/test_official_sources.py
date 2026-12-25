"""Reading the Treasury, the ECB and the Fed. All values are made up, nothing uses the network."""

from datetime import date

import httpx2 as httpx
import pytest

from pipelines.providers import us_treasury, usdthb
from pipelines.providers._http import SourceError, make_get


def treasury(*days: tuple[str, str]) -> bytes:
    """(day, coupon equivalent). The discount rate is another number and must not be used."""
    rows = "".join(
        f"<m:properties><d:INDEX_DATE>{day}T00:00:00</d:INDEX_DATE>"
        "<d:ROUND_B1_CLOSE_13WK_2>99</d:ROUND_B1_CLOSE_13WK_2>"
        f"<d:ROUND_B1_YIELD_13WK_2>{value}</d:ROUND_B1_YIELD_13WK_2></m:properties>"
        for day, value in days
    )
    return f'<feed xmlns:m="urn:m" xmlns:d="urn:d">{rows}</feed>'.encode()


def ecb(*days: tuple[str, str, str]) -> bytes:
    rows = "".join(
        f'<Cube time="{day}"><Cube currency="USD" rate="{usd}"/>'
        f'<Cube currency="THB" rate="{thb}"/></Cube>'
        for day, usd, thb in days
    )
    return f'<Cube xmlns="urn:e">{rows}</Cube>'.encode()


def fed(*days: tuple[str, str]) -> bytes:
    row = '<tr><th id="r1"> {} </th>\n<td headers="r1"> {} </td></tr>'
    return "".join(row.format(*day) for day in days).encode()


def test_treasury_uses_the_coupon_equivalent_as_a_fraction() -> None:
    found = us_treasury.parse(
        treasury(("2026-01-05", "4.2"), ("2026-01-06", "0.00"), ("2026-01-07", "-0.05"))
    )
    assert found == {
        date(2026, 1, 5): pytest.approx(0.042),
        date(2026, 1, 6): 0,
        date(2026, 1, 7): pytest.approx(-0.0005),
    }
    assert us_treasury.parse(treasury(("2026-01-05", ""))) == {}  # a day without the bill


def test_baht_for_one_dollar() -> None:
    assert usdthb.parse_ecb(ecb(("2026-01-05", "1.25", "40"))) == {date(2026, 1, 5): 32}
    missing = b'<Cube><Cube time="2026-01-05"><Cube currency="USD" rate="1"/></Cube></Cube>'
    assert usdthb.parse_ecb(missing) == {}
    table = fed(("2-JAN-26", "31.5"), ("5-JAN-26", "ND"), ("31-DEC-99", "37"))
    assert usdthb.parse_fed(table.decode()) == {date(2026, 1, 2): 31.5, date(1999, 12, 31): 37}


@pytest.mark.parametrize("body", [b"<html>", b"", treasury(("2026-01-05", "x"))])
def test_treasury_with_other_content(body: bytes) -> None:
    with pytest.raises(SourceError, match="not the expected content"):
        us_treasury.parse(body)
    with pytest.raises(SourceError, match="not the expected content"):
        us_treasury.parse(treasury(("2026-01-05", "nan")))


@pytest.mark.parametrize("source", [usdthb.ECB, usdthb.FED])
@pytest.mark.parametrize("body", [b"<html>later</html>", b"", ecb(("2026-01-05", "0", "40"))])
def test_fx_with_other_content(source: str, body: bytes) -> None:
    with pytest.raises(SourceError, match="not the expected content"):
        usdthb.read(lambda _: body, source)


def test_after_429_it_waits_three_times() -> None:
    waits: list[float] = []
    asked: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(429 if len(asked) < 4 else 200, content=b"x")

    get = make_get(httpx.MockTransport(handler), waits.append)
    assert get("https://example.invalid/") == b"x"
    assert waits == [30, 120, 600]
    waits.clear()
    with pytest.raises(SourceError, match="status 429"):
        make_get(httpx.MockTransport(lambda _: httpx.Response(429)), waits.append)(
            "https://example.invalid/"
        )
    assert waits == [30, 120, 600]
    assert all("@" not in request.headers["User-Agent"] for request in asked)


@pytest.mark.parametrize("status", [302, 403, 500])
def test_other_answers_are_not_tried_again(status: int) -> None:
    get = make_get(httpx.MockTransport(lambda _: httpx.Response(status)), lambda _: pytest.fail())
    with pytest.raises(SourceError, match=f"status {status}"):
        get("https://example.invalid/")


def test_no_connection_does_not_repeat_the_address() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}")

    with pytest.raises(SourceError) as problem:
        make_get(httpx.MockTransport(handler))("https://example.invalid/secret")
    assert str(problem.value) == "no connection (ConnectError)"
