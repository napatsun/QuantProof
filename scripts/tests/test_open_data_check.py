"""All values are made up. Nothing here uses the network."""

import gzip
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import httpx2 as httpx
import pytest
from spikes import open_data_check as check

TODAY = date(2026, 12, 22)
SINCE = date(2026, 6, 5)


EMAIL = "tester@example.invalid"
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
    result = check.eps_facts(facts, SINCE)
    assert (result["state"], result["method"]) == ("ok", "10-K and 10-Q")
    assert "Q4 only as year - nine months" in result["flags"]
    assert "quarter and year to date end on the same day" in result["flags"]


def test_a_year_that_ends_in_september_with_53_weeks() -> None:
    eps = [
        number("2025-12-27", 1.0, "2026-01-30", "2025-09-28"),
        number("2026-10-03", 5.0, "2026-11-20", "2025-09-28", "10-K"),
    ]
    result = check.eps_facts(company(EarningsPerShareDiluted=eps), SINCE)
    assert result["method"] == "10-K"
    assert "fiscal year does not end in December" in result["flags"]
    # A quarter later the first quarters of both years are 7 days further apart than a year.
    eps.append(number("2027-01-02", 2.0, "2027-01-29", "2026-10-04"))
    found = check.last_twelve_months(
        check.periods(company(EarningsPerShareDiluted=eps), "EarningsPerShareDiluted", "USD/shares")
    )
    assert found["value"] == 6.0


def test_a_year_that_ends_in_early_january_counts_as_december() -> None:
    eps = [number("2026-01-03", 5.0, "2026-02-20", "2024-12-29", "10-K")]
    result = check.eps_facts(company(EarningsPerShareDiluted=eps), date(2026, 3, 1))
    assert "fiscal year does not end in December" not in result["flags"]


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
    flags = check.eps_facts(facts, SINCE)["flags"]
    assert ("the year is moved to the basis after a split" in flags) is not year_on_new_basis
    if not year_on_new_basis:
        assert check.eps_facts(facts, SINCE)["value"] == pytest.approx(0.4 + 0.35 - 0.3)
        for row in shares:  # not a usual ratio: no value instead of a wrong one
            row["val"] = 171 if row["val"] == 1000 else row["val"]
        result = check.eps_facts(facts, SINCE)
        assert (result["state"], result["reason"]) == (
            "missing",
            "EPS before and after a split, ratio not clear",
        )
    assert "EPS of a used period was restated" not in flags


def test_the_10_k_and_the_10_q_can_use_different_names() -> None:
    eps = year_and_nine_months(4.0, 3.5, 3.0)
    facts = company(
        EarningsPerShareDiluted=[eps[1]],
        IncomeLossFromContinuingOperationsPerDilutedShare=[eps[0], *eps[2:]],
    )
    result = check.eps_facts(facts, SINCE)
    assert (result["state"], len(result["names"])) == ("ok", 2)
    assert "different names in one sum" in result["flags"]


def test_restated_and_amended_eps_uses_the_last_filing() -> None:
    eps = year_and_nine_months(4.0, 3.5, 3.0)
    eps.append(number("2025-12-31", 3.0, "2026-05-01", "2025-01-01", "10-K/A"))
    facts = company(EarningsPerShareDiluted=eps)
    found = check.last_twelve_months(
        check.periods(facts, "EarningsPerShareDiluted", check.EPS_UNIT)
    )
    assert found["value"] == 3.5
    flags = check.eps_facts(facts, SINCE)["flags"]
    assert {"EPS of a used period was restated", "an amended filing is used"} <= set(flags)


def test_eps_says_why_it_is_not_possible() -> None:
    def reason(eps: list[check.Json]) -> str:
        return str(check.eps_facts(company(EarningsPerShareDiluted=eps), SINCE)["reason"])

    everything = year_and_nine_months(4.0, 3.5, 3.0)
    assert reason(everything[1:]) == "no same months of last year"
    assert reason(everything[:3]) == "no year to date after the last full year"
    assert reason(everything[2:]) == "no full year"
    assert reason([number("2020-12-31", 1.0, "", "2020-01-01", "10-K")]) == "old"
    assert check.eps_facts(company(), SINCE)["reason"] == "no EPS for the company"


def test_eps_is_compared_with_net_income_per_share() -> None:
    def flags(income: float) -> list[str]:
        facts = company(
            EarningsPerShareDiluted=year_and_nine_months(4.0, 3.5, 3.0),
            NetIncomeLoss=year_and_nine_months(income, 350, 300),
            WeightedAverageNumberOfDilutedSharesOutstanding=year_and_nine_months(100, 100, 100),
        )
        facts["facts"]["us-gaap"]["WeightedAverageNumberOfDilutedSharesOutstanding"]["units"][
            "shares"
        ][2]["val"] = 100
        return [flag for flag in check.eps_facts(facts, SINCE)["flags"] if "net income" in flag]

    assert flags(400) == []
    assert flags(440) == ["more than 5% from net income / shares"]
    assert len(flags(900)) == 2


def test_no_debt_is_not_the_same_as_zero_debt() -> None:
    end = "2026-09-30"

    def debt(**names: list[check.Json]) -> check.Json:
        return check.debt_facts(company(**names), end, SINCE)

    assert debt()["path"] == "nothing"
    zero = debt(LongTermDebt=[number(end, 0)])
    assert zero["path"] == "long-term debt with its current part"
    assert zero["flags"] == ["reported as zero"]
    assert debt(LongTermDebt=[number("2021-12-31", 5)])["path"] == "only old numbers"
    assert debt(LongTermDebtNoncurrent=[number(end, 5)])["path"] == "noncurrent part only"
    both = debt(LongTermDebtNoncurrent=[number(end, 5)], DebtCurrent=[number(end, 1)])
    assert both["names"] == ["LongTermDebtNoncurrent", "DebtCurrent"]
    assert debt(SecuredDebt=[number(end, 5)])["path"] == "other names only"
    unknown = debt(
        FederalHomeLoanBankBorrowings=[number(end, 5)],
        DebtSecuritiesHeldToMaturity=[number(end, 5)],
        ProceedsFromNotes=[number(end, 5, start="2026-01-01")],
    )
    assert (unknown["path"], unknown["unknown"]) == ("nothing", ["FederalHomeLoanBankBorrowings"])


def test_two_debt_formulas_that_disagree() -> None:
    end = "2026-09-30"
    facts = company(
        LongTermDebt=[number(end, 100)],
        LongTermDebtNoncurrent=[number(end, 60)],
        LongTermDebtCurrent=[number(end, 10)],
        CommercialPaper=[number("2026-06-30", 10)],
    )
    assert check.debt_facts(facts, "2026-06-30", SINCE)["flags"] == [
        "another date than equity",
        "short-term borrowing is a separate number",
        "short-term borrowing is 10% of long-term debt or more",
        "two formulas differ by 1.1 times or more",
    ]


def test_shares_that_look_wrong() -> None:
    cover = [number("2026-07-20", 10), number("2026-10-20", 1000)]
    average = [number("2026-09-30", 10, start="2026-07-01")]
    facts = company(
        EntityCommonStockSharesOutstanding=cover,
        WeightedAverageNumberOfDilutedSharesOutstanding=average,
    )
    assert len(check.shares_facts(facts, SINCE)["flags"]) == 2
    del facts["facts"]["dei"]
    found = check.shares_facts(facts, SINCE)
    assert found["state"] == "missing"
    assert found["instead"] == ["WeightedAverageNumberOfDilutedSharesOutstanding"]


def xbrl(*facts: tuple[str, str, str, str]) -> bytes:
    """A made-up report: (name, value, "end" or "start end", "class=..." or "entity=...")."""
    axes = {"class": "us-gaap:StatementClassOfStockAxis", "entity": "dei:LegalEntityAxis"}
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
        found = check.read_report(body, cik, "10-Q", "2026-10-30")["company"]
        return float(check.rows(found, check.COVER_SHARES, "shares")[-1]["val"])

    assert count(7) == 100
    with pytest.raises(check.FetchError, match="another company"):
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
    report = check.read_report(xbrl(*TWO_CLASSES, *more), 7, "10-Q", "2026-10-30")
    return check.class_facts([report], SINCE)


def test_the_ratio_of_eps_is_never_used_as_a_rate() -> None:
    result = check.shares_from_classes(classes_of(), "TW.B", 350.0, "other words, read by hand")
    assert (result["how"], result["solved"]) == ("no written rate found", False)
    assert result["by eps"]["A"] == pytest.approx(50)
    assert "total" not in result


def test_a_rate_in_the_report_is_used(monkeypatch: pytest.MonkeyPatch) -> None:
    rate = (check.CLASS_RATE, "50", "2026-09-30", "class=g:CommonClassAMember")
    result = check.shares_from_classes(classes_of(rate), "TW.B", 350.0, "")
    assert (result["how"], result["total"]) == ("rate in the XBRL file", 350)
    old = (check.CLASS_RATE, "50", "2025-09-30", "class=g:CommonClassAMember")
    assert not check.shares_from_classes(classes_of(old), "TW.B", 350.0, "")["solved"]
    monkeypatch.setitem(check.OFFICIAL_RATES, "TW.B", {"A": 50.0, "B": 1.0})
    result = check.shares_from_classes(classes_of(), "TW.B", None, "")
    assert (result["total"], result["solved"]) == (350, True)


@pytest.mark.parametrize(("average", "solved"), [(305.0, True), (150.0, False)])
def test_one_for_one_must_fit_the_average(average: float, solved: bool) -> None:
    result = check.shares_from_classes(classes_of(), "TW.B", average, "one for one")
    assert (result["total"], result["solved"]) == (301, solved)


class OldAndNew(check.Files):
    """Two CIKs from memory. The old one has the shares."""

    def __init__(self, old: check.Json) -> None:
        self.old = old

    def get(self, *_: object) -> bytes:
        return json.dumps(self.old).encode()

    def needed(self, cik: int, with_year: bool) -> list[check.Json]:
        return []


@pytest.mark.parametrize(("equity", "state"), [([5], "ok"), ([6], "missing"), ([], "missing")])
def test_an_old_cik_needs_a_common_number(equity: list[float], state: str) -> None:
    old = company(
        EntityCommonStockSharesOutstanding=[number("2026-10-20", 10)],
        StockholdersEquity=[number("2026-09-30", 5)],
    )
    new = company(StockholdersEquity=[number("2026-09-30", value) for value in equity])
    found = check.with_files(OldAndNew(old), new, 2, 1, True, SINCE)
    assert found["shares"]["state"] == state


def test_an_old_cik_is_joined_only_when_the_numbers_agree() -> None:
    old = company(NetIncomeLoss=year_and_nine_months(400, 350, 300))
    new = company(NetIncomeLoss=year_and_nine_months(400, 350, 300)[2:])
    assert check.same_history(old, new) == (2, 2)
    new["facts"]["us-gaap"]["NetIncomeLoss"]["units"]["USD"][1]["val"] = 1
    assert check.same_history(old, new) == (1, 2)


def test_only_usual_split_ratios() -> None:
    assert check.split_ratio(32755, 819000) == 25
    assert check.split_ratio(419.9, 139.9) == pytest.approx(1 / 3)
    assert check.split_ratio(100, 171) is None


def cover_page(*classes: tuple[str, str]) -> str:
    """Made up, with the structure of R1.htm of a filing."""

    def row(kind: str, name: str, one: str = "", two: str = "") -> str:
        cells = f'<td class="text">{one}<span></span></td><td class="nump">{two}</td>'
        return f'<tr class="{kind}">\n<td class="pl"><a href="x">{name}</a></td>{cells}</tr>'

    rows = [row("re", "Document Type", "10-Q")]
    for symbol, count in classes:
        rows += [row("rh", "A class"), row("ro", "Trading Symbol", symbol)] if symbol else []
        rows += [] if symbol else [row("rh", "Not listed")]
        rows += [row("re", "Entity Common Stock, Shares Outstanding (in shares)", "&#160;", count)]
    after = row("re", "Entity Common Stock, Shares Outstanding", "", "9")
    return f"<table>{''.join(rows)}</table><table>{after}</table>"


@pytest.mark.parametrize(
    "label", ["Entity Common Shares Outstanding", "Common Stock Shares Outstanding"]
)
def test_companies_choose_their_own_labels_on_the_cover_page(label: str) -> None:
    html = cover_page(("TWA", "5")).replace("Entity Common Stock, Shares Outstanding", label)
    html = html.replace("Trading Symbol", "Trading symbol")
    assert check.cover_classes(html) == ([("TWA", 1)], {"TWA"})


def test_the_cover_page_has_the_shares_of_each_class() -> None:
    html = cover_page(("TW-A", "5"), ("TW-B", "6"), ("", "1"), ("TWN", ""))
    assert check.cover_classes(html) == ([("TWA", 1), ("TWB", 1), ("", 1)], {"TWA", "TWB", "TWN"})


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


@pytest.mark.parametrize(("filed_again", "state"), [(False, "ok"), (True, "old")])
def test_a_young_number_is_old_when_a_newer_report_is_filed(filed_again: bool, state: str) -> None:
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
    since = check.since_report(check.report_list(body))
    assert since is not None
    found = check.measure(facts, since)
    assert [found[kind]["state"] for kind in ("shares", "eps", "equity")] == [state] * 3
    assert (found["debt"]["path"] in check.DEBT_WHOLE) is not filed_again
    young = check.measure(facts, TODAY - check.FRESH)
    assert [young[kind]["state"] for kind in ("shares", "eps", "equity")] == ["ok"] * 3


def test_no_report_means_no_date() -> None:
    body = json.dumps(filing_list(("8-K", "2026-11-09", "2026-11-09"))).encode()
    assert check.since_report(check.report_list(body)) is None


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("<p>Class B stock is convertible on a one-for-one basis into Class A.</p>", "one for one"),
        ("Each Class B share converts into one share of Class A stock.", "one for one"),
        ("Class C stock can be converted into Class A at 4.0000.", "other words, read by hand"),
        ("Class B has ten votes. Notes are convertible.", "not in the 10-K"),
    ],
)
def test_the_words_about_conversion(text: str, words: str) -> None:
    assert check.conversion_words(text) == words


REFERENCE = """symbol,name,sector,valid_to
AAA,Aaa Demo,Industrials,
TW.A,Twin Demo,Real Estate,
TW.B,Twin Demo,Real Estate,
BAD,Bad Demo,Financials,
LAG,Lag Demo,Utilities,
CCC,Ccc Demo,Financials,
OLD,Old Demo,Financials,2026-12-20
"""


def answers(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.endswith("company_tickers.json"):
        names = {"AAA": 1, "TW-A": 2, "TW-B": 2, "BAD": 3, "LAG": 4}
        rows = [
            {"ticker": ticker, "cik_str": cik, "title": f"{ticker[:2]} DEMO INC"}
            for ticker, cik in names.items()
        ]
        rows[0]["title"], rows[3]["title"] = "THE AAA DEMO", "SOMEBODY ELSE"
        return httpx.Response(200, json=dict(enumerate(rows)))
    if path.endswith("companyfacts/CIK0000000001.json"):
        facts = company(
            EntityCommonStockSharesOutstanding=[number("2026-10-20", 10)],
            EarningsPerShareDiluted=year_and_nine_months(4.0, 3.5, 3.0),
            StockholdersEquity=[number("2026-09-30", 50)],
            LongTermDebt=[number("2026-09-30", 0)],
        )
        return httpx.Response(200, json=facts)
    if path.endswith("companyfacts/CIK0000000002.json"):
        return httpx.Response(200, json=company(StockholdersEquity=[number("2026-09-30", -5)]))
    if path == "/Archives/edgar/data/2/0261/R1.htm":
        return httpx.Response(200, text=cover_page(("TW.A", "5"), ("TW.B", "6")))
    if path.endswith("companyfacts/CIK0000000004.json"):  # stops in spring
        return httpx.Response(
            200, json=company(StockholdersEquity=[number("2026-06-30", 5, "2026-07-30")])
        )
    if path == "/submissions/CIK0000000001.json":
        return httpx.Response(200, json=filing_list(("10-Q", "2026-10-30", "2026-09-30")))
    if path == "/submissions/CIK0000000004.json":
        recent = {
            "form": ["8-K", "10-Q", "10-Q", "10-Q"],
            "filingDate": ["2026-11-01", "2026-10-30", "2026-07-30", "2026-03-31"],
            "reportDate": ["", "2026-09-30", "2026-06-30", "2026-03-31"],
            "accessionNumber": ["0-26-9", "0-26-8", "0-26-7", "0-26-1"],
            "primaryDocument": ["a.htm", "lag-2026.htm", "b.htm", "c.htm"],
        }
        return httpx.Response(200, json={"filings": {"recent": recent}})
    if path == "/Archives/edgar/data/4/0268/R1.htm":  # the symbol is not in the class
        page = cover_page(("", "5"), ("", "6")).replace("Document Type", "Trading Symbol")
        return httpx.Response(200, text=page.replace("10-Q", "LAG"))
    if path == "/Archives/edgar/data/4/0268/lag-2026_htm.xml":
        shares = check.COVER_SHARES
        report = xbrl(
            ("EntityCentralIndexKey", "0000000004", "2026-09-30", ""),
            ("EntityCentralIndexKey", "0000000009", "2026-09-30", "entity=x:DaughterMember"),
            (shares, "5", "2026-10-20", ""),
            (shares, "700", "2026-10-20", "entity=x:DaughterMember"),
            ("StockholdersEquity", "8", "2026-09-30", ""),
        )
        return httpx.Response(200, content=report)
    return httpx.Response(500)


@pytest.fixture
def reference(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file = tmp_path / "list.csv"
    file.write_text(REFERENCE)
    monkeypatch.setattr(check, "REFERENCE", file)


@pytest.mark.usefixtures("reference")
def test_sec_counts_every_member_and_goes_on_after_a_failure(tmp_path: Path) -> None:
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        assert request.url.host in {"www.sec.gov", "data.sec.gov"}
        return answers(request)

    fetch = check.make_sec_fetch(f"tester {EMAIL}", httpx.MockTransport(handler))
    found = check.sec(fetch, TODAY, tmp_path / "cache")
    assert (found["symbols"], found["companies"], found["facts read"]) == (6, 4, 3)
    assert found["without CIK"] == "1: CCC"
    assert found["SEC name starts differently"] == "4: BAD LAG TW.A TW.B"
    assert found["failed"]["BAD"] == "status 500"
    assert found["shares"]["complete"] == "1/6 (16.7%)"
    assert found["shares"]["empty, limit is 10%"] == "5/6 (83.3%)"
    assert found["shares"]["by sector"]["Financials"] == "0/2 (0.0%)"
    assert found["shares"]["gaps with several classes"] == "1: LAG"
    assert found["shares"]["complete with the cover page, one class"] == "3/6 (50.0%)"
    assert found["shares"]["complete with the cover page, sum of classes too"] == "4/6 (66.7%)"
    assert found["filed 10-K and 10-Q that the API does not have"] == {"LAG": 1}
    assert found["equity"]["warnings"] == {"negative or zero": "1: TW.A"}
    assert found["debt"]["warnings"] == {"reported as zero": "1: AAA"}
    assert found["debt"]["not found, which is not zero"] == "3: LAG TW.A TW.B"
    assert found["companies with several symbols"]["TW.A TW.B"] == {
        "shares in the API": "missing",
        "classes on the cover page": 2,
        "symbols matched on the cover page": 2,
    }
    assert found["symbols counted twice if each gets the company total"] == 1

    # The reports: the number of the parent, not of the daughter. Two classes stay a gap here,
    # because the list of filings of that company could not be read.
    reports = found["with the reports themselves"]["values"]
    assert reports["shares"]["after"] == "2/6 (33.3%)"
    assert reports["shares"]["by cause"]["report is not in the API"] == "1 of 1 solved"
    assert found["failed"]["TW.A (reports)"] == "status 500"
    assert found["young enough, but not of the newest report"]["equity"] == "1: LAG"

    # The second run asks only for what failed, and no file has the email.
    first, asked[:] = len(asked), []
    again = check.sec(fetch, TODAY, tmp_path / "cache")
    for result in (found, again):
        del result["with the reports themselves"]["cost in this run"]
    assert again == found
    failures = ["/api/xbrl/companyfacts/CIK0000000003.json", "/submissions/CIK0000000002.json"]
    assert (first, sorted(asked)) == (11, failures)
    for file in (tmp_path / "cache").iterdir():
        assert EMAIL.encode() not in gzip.decompress(file.read_bytes())


@pytest.mark.usefixtures("reference")
def test_ten_failures_in_a_row_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    members = "".join(f"S{n},S{n} Demo,Energy,\n" for n in range(12))
    check.REFERENCE.write_text(f"symbol,name,sector,valid_to\n{members}")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("tickers.json"):
            rows = {n: {"ticker": f"S{n}", "cik_str": n, "title": f"S{n} Demo"} for n in range(12)}
            return httpx.Response(200, json=rows)
        raise httpx.ConnectTimeout("no answer")

    fetch = check.make_sec_fetch("tester", httpx.MockTransport(handler))
    with pytest.raises(SystemExit, match="10 companies in a row"):
        check.sec(fetch, TODAY, tmp_path / "cache")


@pytest.mark.parametrize("status", [403, 429])
def test_the_sec_refuses(status: int) -> None:
    fetch = check.make_sec_fetch("tester", httpx.MockTransport(lambda _: httpx.Response(status)))
    with pytest.raises(SystemExit, match=rf"status {status} .* [Ww]ait 10 minutes"):
        fetch(check.SEC_TICKERS)


@pytest.mark.usefixtures("reference")
def test_no_thread_asks_again_after_a_refusal(tmp_path: Path) -> None:
    members = "".join(f"S{n},S{n} Demo,Energy,\n" for n in range(40))
    check.REFERENCE.write_text(f"symbol,name,sector,valid_to\n{members}")
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        if request.url.path.endswith("tickers.json"):
            rows = {n: {"ticker": f"S{n}", "cik_str": n, "title": f"S{n} Demo"} for n in range(40)}
            return httpx.Response(200, json=rows)
        return httpx.Response(429)

    fetch = check.make_sec_fetch("tester", httpx.MockTransport(handler))
    with pytest.raises(SystemExit, match="status 429"):
        check.sec(fetch, TODAY, tmp_path / "cache")
    assert len(asked) <= 1 + check.SEC_THREADS  # only those that were on their way


def test_threads_share_one_pace() -> None:
    pace, starts = check.Pace(0.02), []

    def work(_: int) -> None:
        pace.wait()
        starts.append(time.monotonic())

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(work, range(8)))
    assert max(starts) - min(starts) >= 7 * 0.02 * 0.9


def test_the_email_goes_to_the_sec_only() -> None:
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://example.invalid/"})

    fetch = check.make_sec_fetch(f"tester {EMAIL}", httpx.MockTransport(handler))
    with pytest.raises(check.FetchError, match="status 302"):
        fetch(check.SEC_TICKERS)
    for url in ("https://example.invalid/", "https://www.sec.gov.example.invalid/"):
        with pytest.raises(check.FetchError, match=r"not a sec\.gov address"):
            fetch(url)
    assert hosts == ["www.sec.gov"]


@pytest.mark.parametrize("email", [EMAIL, "t\u00e9ster@example.invalid", ""])
def test_the_email_is_never_printed(
    email: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "settings"
    file.write_text(f"SEC_CONTACT_EMAIL={email}\n", encoding="utf-8")

    def broken(fetch: check.Fetch, today: date, cache: Path) -> check.Json:
        raise RuntimeError(f"failed for {email}")

    monkeypatch.setattr(check, "sec", broken)
    monkeypatch.setattr("sys.argv", ["check", "sec", "--env-file", str(file)])
    if email:
        with pytest.raises(SystemExit) as stop:
            check.main()
        assert email not in str(stop.value)
    else:
        assert check.main() == 1
    printed = capsys.readouterr()
    assert printed.out.strip() == f"SEC_CONTACT_EMAIL: {'set' if email else 'empty'}"
    assert "example.invalid" not in printed.err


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
