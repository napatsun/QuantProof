"""Reading the numbers of the SEC. All values are made up. Nothing here uses the network."""

import json
from datetime import date
from pathlib import Path

import pytest

from pipelines.providers.sec_edgar import _client as client
from pipelines.providers.sec_edgar import _company as whole
from pipelines.providers.sec_edgar import _facts as check
from pipelines.providers.sec_edgar import _reports as reports

SINCE = date(2026, 6, 5)
DAY = date.fromisoformat


def number(
    end: str, val: float, filed: str = "", start: str = "", form: str = "10-Q"
) -> check.Json:
    fact = {"end": end, "val": val, "filed": filed or end, "form": form, "accn": "0-26-1"}
    return {**fact, "start": start} if start else fact


def company(**names: list[check.Json]) -> check.Json:
    """The names of a company, each with its facts. The unit follows from the name."""

    def unit(name: str) -> str:
        return (
            "USD/shares"
            if "PerShare" in name or "PerDilutedShare" in name
            else "shares"
            if "Shares" in name
            else "USD"
        )

    group = {name: {"units": {unit(name): facts}} for name, facts in names.items()}
    cover = {name: group.pop(name) for name in [check.COVER_SHARES] if name in group}
    return {"facts": {"us-gaap": group, "dei": cover}}


def year_and_nine_months(year: float, now: float, before: float) -> list[check.Json]:
    """What a company with a December year has filed by the end of October 2026."""
    return [
        number("2025-09-30", before, "2025-10-30", "2025-01-01"),
        number("2025-12-31", year, "2026-02-20", "2025-01-01", "10-K"),
        number("2026-09-30", 99.0, "2026-10-30", "2026-07-01"),  # the quarter, same end
        number("2026-09-30", now, "2026-10-30", "2026-01-01"),
    ]


def test_eps_of_twelve_months_uses_the_year_to_date_and_not_the_quarter() -> None:
    facts = company(EarningsPerShareDiluted=year_and_nine_months(4.0, 3.5, 3.0))
    found = check.last_twelve_months(
        check.periods(facts, "EarningsPerShareDiluted", check.EPS_UNIT)
    )
    assert (found["value"], found["end"]) == (4.5, DAY("2026-09-30"))
    assert check.eps_facts(facts, SINCE) == {"state": "ok", "value": 4.5, "changes": {}}


def test_a_year_that_ends_in_september_with_53_weeks() -> None:
    eps = [
        number("2025-12-27", 1.0, "2026-01-30", "2025-09-28"),
        number("2026-10-03", 5.0, "2026-11-20", "2025-09-28", "10-K"),
    ]
    assert check.eps_facts(company(EarningsPerShareDiluted=eps), SINCE)["value"] == 5.0
    # A quarter later the first quarters of both years are 7 days further apart than a year.
    eps.append(number("2027-01-02", 2.0, "2027-01-29", "2026-10-04"))
    found = check.last_twelve_months(
        check.periods(company(EarningsPerShareDiluted=eps), "EarningsPerShareDiluted", "USD/shares")
    )
    assert found["value"] == 6.0


@pytest.mark.parametrize("year_on_new_basis", [False, True])
def test_eps_before_and_after_a_split_is_noticed(year_on_new_basis: bool) -> None:
    eps, shares = year_and_nine_months(4.0, 0.35, 3.0), year_and_nine_months(100, 1000, 100)
    if year_on_new_basis:  # the split came before the 10-K
        shares[1]["val"] = 1000
    # The 10-Q of this year repeats last year's months on the new basis.
    eps.append(number("2025-09-30", 0.3, "2026-10-30", "2025-01-01"))
    shares.append(number("2025-09-30", 1000, "2026-10-30", "2025-01-01"))
    facts = company(
        EarningsPerShareDiluted=eps, WeightedAverageNumberOfDilutedSharesOutstanding=shares
    )
    year = 4.0 if year_on_new_basis else 0.4
    assert check.eps_facts(facts, SINCE)["value"] == pytest.approx(year + 0.35 - 0.3)
    if not year_on_new_basis:
        for row in shares:  # not a usual ratio: no value instead of a wrong one
            row["val"] = 171 if row["val"] == 1000 else row["val"]
        assert check.eps_facts(facts, SINCE) == {"state": "missing"}


def test_the_10_k_and_the_10_q_can_use_different_names() -> None:
    eps = year_and_nine_months(4.0, 3.5, 3.0)
    facts = company(
        EarningsPerShareDiluted=[eps[1]],
        IncomeLossFromContinuingOperationsPerDilutedShare=[eps[0], *eps[2:]],
    )
    assert check.eps_facts(facts, SINCE)["value"] == 4.5


def test_restated_and_amended_eps_uses_the_last_filing() -> None:
    eps = year_and_nine_months(4.0, 3.5, 3.0)
    eps.append(number("2025-12-31", 3.0, "2026-05-01", "2025-01-01", "10-K/A"))
    facts = company(EarningsPerShareDiluted=eps)
    found = check.last_twelve_months(
        check.periods(facts, "EarningsPerShareDiluted", check.EPS_UNIT)
    )
    assert found["value"] == 3.5


def test_no_debt_is_not_the_same_as_zero_debt() -> None:
    end = "2026-09-30"

    def debt(**names: list[check.Json]) -> check.Json:
        return check.debt_facts(company(**names), SINCE)

    assert debt()["path"] == "NOT_FOUND"
    zero = debt(LongTermDebt=[number(end, 0)])
    assert zero["path"] == check.LONG_TERM
    assert zero["value"] == 0
    assert debt(LongTermDebt=[number("2021-12-31", 5)])["path"] == "ONLY_OLD_NUMBERS"
    assert debt(LongTermDebtNoncurrent=[number(end, 5)])["path"] == "NONCURRENT_ONLY"
    both = debt(LongTermDebtNoncurrent=[number(end, 5)], DebtCurrent=[number(end, 1)])
    assert (both["path"], both["value"]) == (check.TWO_PARTS, 6)
    assert debt(SecuredDebt=[number(end, 5)])["path"] == "OTHER_NAMES_ONLY"
    unknown = debt(
        FederalHomeLoanBankBorrowings=[number(end, 5)],
        DebtSecuritiesHeldToMaturity=[number(end, 5)],
        ProceedsFromNotes=[number(end, 5, start="2026-01-01")],
    )
    assert unknown["path"] == "NOT_FOUND"


def xbrl(*facts: tuple[str, str, str, str]) -> bytes:
    """A made-up report: (name, value, "end" or "start end", "class=...")."""
    axes = {
        "class": "us-gaap:StatementClassOfStockAxis",
        "entity": "dei:LegalEntityAxis",
        "owner": "us-gaap:StatementEquityComponentsAxis",
    }
    contexts, values = [], []
    for number, (name, value, when, dimension) in enumerate(facts):
        *start, end = when.split()
        dates = f"<startDate>{start[0]}</startDate><endDate>{end}</endDate>" if start else ""
        axis, _, member = dimension.partition("=")
        segment = (
            f'<segment><d:explicitMember dimension="{axes[axis]}">{member}</d:explicitMember>'
            "</segment>"
            if member
            else ""
        )
        contexts.append(
            f'<context id="c{number}"><entity><identifier>1</identifier>{segment}</entity>'
            f"<period>{dates or f'<instant>{end}</instant>'}</period></context>"
        )
        values.append(f'<g:{name} contextRef="c{number}">{value}</g:{name}>')
    return (
        '<xbrl xmlns="http://www.xbrl.org/2003/instance" xmlns:d="urn:d" xmlns:g="urn:g">'
        f"{''.join(contexts + values)}</xbrl>"
    ).encode()


def test_a_joint_report_never_adds_a_subsidiary() -> None:
    body = xbrl(
        ("EntityCentralIndexKey", "0000000007", "2026-09-30", ""),
        ("EntityCentralIndexKey", "0000000008", "2026-09-30", "entity=x:PartMember"),
        (check.COVER_SHARES, "100", "2026-10-20", ""),
        (check.COVER_SHARES, "900", "2026-10-20", "entity=x:PartMember"),
    )

    def count(cik: int) -> float:
        found = reports.read_report(body, cik, "10-Q", "2026-10-30")["company"]
        return float(check.rows(found, check.COVER_SHARES, "shares")[-1]["val"])

    assert count(7) == 100
    with pytest.raises(reports.OtherCompanyError):
        count(6)


TWO_CLASSES = (
    ("EntityCentralIndexKey", "7", "2026-09-30", ""),
    ("TradingSymbol", "TW.B", "2026-09-30", "class=g:CommonClassBMember"),
    (check.COVER_SHARES, "1", "2026-10-20", "class=g:CommonClassAMember"),
    (check.COVER_SHARES, "300", "2026-10-20", "class=g:CommonClassBMember"),
    (check.COVER_SHARES, "900", "2026-10-20", "class=g:PreferredStockMember"),
    ("EarningsPerShareBasic", "1", "2026-01-01 2026-09-30", "class=x:EquivalentClassAMember"),
    ("EarningsPerShareBasic", "0.02", "2026-01-01 2026-09-30", "class=x:EquivalentClassBMember"),
)


def classes_of(*more: tuple[str, str, str, str]) -> check.Json:
    report = reports.read_report(xbrl(*TWO_CLASSES, *more), 7, "10-Q", "2026-10-30")
    return reports.class_facts([report], SINCE)


class OldAndNew(client.Files):
    """Two CIKs from memory. The old one has the shares."""

    def __init__(self, old: check.Json) -> None:
        self.old = old

    def facts(self, cik: int) -> check.Json:
        return self.old

    def filings(self, cik: int) -> list[check.Json]:
        return []


@pytest.mark.parametrize(("equity", "state"), [([5], "ok"), ([6], "missing"), ([], "missing")])
def test_an_old_cik_needs_a_common_number(equity: list[float], state: str) -> None:
    old = company(
        EntityCommonStockSharesOutstanding=[number("2026-10-20", 10)],
        StockholdersEquity=[number("2026-09-30", 5)],
    )
    new = company(StockholdersEquity=[number("2026-09-30", value) for value in equity])
    found = whole.with_reports(OldAndNew(old), new, 2, 1, SINCE)
    assert found["shares"]["state"] == state


def test_an_old_cik_is_joined_only_when_the_numbers_agree() -> None:
    old = company(NetIncomeLoss=year_and_nine_months(400, 350, 300))
    new = company(NetIncomeLoss=year_and_nine_months(400, 350, 300)[2:])
    assert reports.same_history(old, new) == (2, 2)
    new["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"][1]["val"] = 1
    assert reports.same_history(old, new) == (1, 2)


def test_only_usual_split_ratios() -> None:
    assert check.split_ratio(32755, 819000) == 25
    assert check.split_ratio(419.9, 139.9) == pytest.approx(1 / 3)
    assert check.split_ratio(100, 171) is None


def filing_list(*filings: tuple[str, str, str]) -> check.Json:
    """(form, filed, end of the period), the newest first."""
    forms, filed, ends = zip(*filings, strict=True)
    recent = {
        "form": list(forms),
        "filingDate": list(filed),
        "reportDate": list(ends),
        "accessionNumber": [f"0-26-{number}" for number in range(len(filings), 0, -1)],
        "primaryDocument": ["report.htm" for _ in filings],
    }
    return {"filings": {"recent": recent}}


@pytest.mark.parametrize("filed_again", [False, True])
def test_a_young_number_is_old_when_a_newer_report_is_filed(
    filed_again: bool, tmp_path: Path
) -> None:
    facts = company(
        EntityCommonStockSharesOutstanding=[number("2026-07-20", 10)],
        EarningsPerShareDiluted=[number("2026-06-30", 4.0, "2026-08-10", "2025-07-01", "10-K")],
        StockholdersEquity=[number("2026-06-30", 5)],
        LongTermDebt=[number("2026-06-30", 5)],
    )
    filings = [("10-K", "2026-08-10", "2026-06-30")]
    if filed_again:  # all numbers are younger than 200 days, but one quarter late
        filings.insert(0, ("10-Q", "2026-10-30", "2026-09-30"))
    body = json.dumps(filing_list(("8-K", "2026-11-09", "2026-11-09"), *filings)).encode()
    since = client.since_report(client.Files(lambda _: body, tmp_path).filings(1))
    assert since is not None
    found = check.measure(facts, since)
    fresh = [found[kind]["state"] == "ok" for kind in ("shares", "eps", "equity")]
    assert fresh == [not filed_again] * 3
    assert (found["debt"]["path"] in check.DEBT_WHOLE) is not filed_again


class OneReport(client.Files):
    """One XBRL file from memory."""

    def __init__(self, body: bytes | None) -> None:
        self.body = body

    def report(self, filing: check.Json) -> bytes:
        if self.body is None:
            raise client.NotFoundError
        return self.body


def test_the_owners_of_the_equity_are_read_from_the_report() -> None:
    total, day = check.EQUITY[1], "2026-09-30"
    body = xbrl(
        ("EntityCentralIndexKey", "7", day, ""),
        (total, "1000", day, ""),
        (total, "920", day, "owner=us-gaap:ParentMember"),
        (total, "80", day, "owner=us-gaap:NoncontrollingInterestMember"),
        (total, "70", "2025-12-31", "owner=us-gaap:NoncontrollingInterestMember"),
        (total, "5", day, "owner=us-gaap:RetainedEarningsMember"),
        ("RedeemableNoncontrollingInterestEquityCarryingAmount", "30", day, ""),
    )
    filing = {"cik": 7, "form": "10-Q", "filed": "2026-10-30"}
    api = company(MinorityInterest=[number("2025-12-31", 70), number(day, 80)])
    assert whole.equity_lines(OneReport(body), api, filing, day) == {
        "parent": [920],
        "parts": [80],
        "minority": 80,
        "other_minority": None,
        "redeemable": [30],
    }
    without = whole.equity_lines(OneReport(None), api, filing, day)
    assert (without["parts"], without["minority"]) == ([], 80)  # the API still has it
    other_day = whole.equity_lines(OneReport(None), api, filing, "2026-06-30")
    assert other_day["minority"] is None
