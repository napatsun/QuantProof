"""The rules of decision 0006. All numbers are made up and no test uses the network."""

import csv
from collections import Counter
from datetime import date
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest

from pipelines.providers.sec_edgar import _facts as sec
from pipelines.providers.sec_edgar import _rules as rules
from pipelines.providers.sec_edgar._rules import Row

REFERENCE = Path(__file__).resolve().parents[2] / "data/reference"


def read_csv(name: str) -> list[Row]:
    with (REFERENCE / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def row(
    key: str, rate: str = "1", listed: str = "", into: str = "A", **more: str
) -> dict[str, str]:
    base = {"class": key, "rate": rate, "listed_as": listed, "counts_in": into}
    return {**base, "rule": "written_rate", "average_covers": "", **more}


def found(
    counts: dict[str, float],
    basic: dict[str, float | None],
    rates: dict[str, float] | None = None,
    one: float | None = None,
    average: float | None = None,
) -> sec.Json:
    return {
        "shares": {
            "state": "ok" if one else "missing",
            "value": one,
            "as_of": "2026-10-20",
            "basic": average,
            "balance": None,
        },
        "classes": {
            "as_of": "2026-10-20",
            "counts": counts,
            "basic": basic,
            "balance": {},
            "rates": rates or {},
            "symbols": {},
        },
    }


TWO = [row("A", listed="TW.A"), row("B", "50"), row("C", listed="TW.C", into="C")]


def test_classes_are_added_with_the_written_rate() -> None:
    data = found({"A": 100, "B": 2, "C": 300}, {"A": 100, "B": 2, "C": 290})
    first = rules.shares(data, "TW.A", TWO)
    other = rules.shares(data, "TW.C", TWO)
    assert (first["company"], first["symbol"], first["compare"]) == (500, 200, 490)
    assert (other["company"], other["symbol"]) == (500, 300)  # the two symbols add up to one total


def test_the_order_of_the_classes_does_not_change_the_sum() -> None:
    rates = {"A": 0.1, "B": 0.2, "C": 0.3}
    assert 0.1 + 0.2 + 0.3 != 0.3 + 0.2 + 0.1  # what a plain sum would do
    sums = {
        rules.weighted(dict.fromkeys(rates, 1.0), {key: rates[key] for key in order})
        for order in permutations(rates)
    }
    assert len(sums) == 1


def test_a_class_without_economic_rights_does_not_count() -> None:
    known = [row("A", listed="TW"), row("B", "0", rule="no_economic_rights")]
    result = rules.shares(found({"A": 100, "B": 900}, {"A": 99}), "TW", known)
    assert (result["company"], result["compare"]) == (100, 99)


@pytest.mark.parametrize("counts", [{"A": 1.0}, {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}])
def test_other_classes_than_checked_are_held(counts: dict[str, float]) -> None:
    assert rules.shares(found(counts, {}), "TW.A", TWO)["reason"] == "CLASSES_CHANGED"


def test_a_rate_that_moves_comes_from_the_report() -> None:
    known = [row("A", listed="TW"), row("B", "", rule="rate_in_xbrl")]
    counts: dict[str, float] = {"A": 100, "B": 10}
    assert rules.shares(found(counts, {}, {"B": 1.5}), "TW", known)["company"] == 115
    assert rules.shares(found(counts, {}), "TW", known)["reason"] == "NO_CONVERSION_RATE"


def test_several_classes_need_a_reference() -> None:
    assert rules.shares(found({"A": 1, "B": 1}, {}), "TW", [])["reason"] == "CLASS_RIGHTS_UNKNOWN"


def test_a_tiny_class_may_have_no_average() -> None:
    known = [row("A", listed="TW"), row("B")]
    assert rules.shares(found({"A": 5000, "B": 1}, {"A": 4990}), "TW", known)["compare"] == 4990
    assert rules.shares(found({"A": 5000, "B": 900}, {"A": 4990}), "TW", known)["compare"] is None


def approval(accession: str, use: str) -> dict[str, str]:
    row = {"symbol": "TW", "accession": accession, "cover_shares": "115", "use_shares": use}
    return {
        **row,
        "ratios": "ok",
        "unvested_shares": "",
        "other_day": "",
        "reason": "written in the report",
        "approved_at": "2026-10-30",
    }


def test_a_count_far_from_the_average_is_held() -> None:
    near = {"company": 109.0, "symbol": 109.0, "compare": 100.0}
    distant = {"company": 115.0, "symbol": 115.0, "compare": 100.0}
    assert "reason" not in rules.hold(near, "TW", "1", [])
    assert rules.hold(distant, "TW", "1", [])["held"]
    assert rules.hold({**near, "compare": None}, "TW", "1", [])["reason"] == "NOTHING_TO_COMPARE"


def test_an_approval_is_only_for_one_report_and_one_number() -> None:
    distant = {"company": 115.0, "symbol": 115.0, "compare": 100.0}
    assert "reason" not in rules.hold(distant, "TW", "1", [approval("1", "115")])
    assert rules.hold(distant, "TW", "1", [approval("1", "103")])["symbol"] == 103
    assert rules.hold(distant, "TW", "2", [approval("1", "115")])["held"]
    other = {**distant, "company": 130.0, "symbol": 130.0}
    assert rules.hold(other, "TW", "1", [approval("1", "115")])["held"]


def test_eps_of_the_listed_class_only() -> None:
    data = {"eps": {"state": "missing"}, "eps_classes": {"B": 2.0}, "classes": {"symbols": {}}}
    assert rules.eps(data, "TW", [row("B", listed="TW")]) == {"value": 2.0}
    assert rules.eps(data, "TW", [row("A", listed="TW")])["reason"] == "NO_EPS_OF_CLASS"
    assert rules.eps(data, "TW", [])["reason"] == "NO_EPS_OF_CLASS"


LTD, LATER, CURRENT, DUE = (
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "LongTermDebtCurrent",
    "DebtCurrent",
)
SHORT, PAPER = "ShortTermBorrowings", "CommercialPaper"


def debt(path: int, value: float, unamortized: float | None = None, **lines: float) -> sec.Json:
    data = {"path": sec.DEBT_WHOLE[path], "value": value, "lines": lines}
    short = lines.get(SHORT)
    result = rules.debt({"debt": {**data, "short": short, "unamortized": unamortized}})
    if result.get("warnings") == []:
        del result["warnings"]
    return result


def test_unknown_short_term_debt_is_a_warning_and_never_zero() -> None:
    warned = {"value": 100, "warnings": [rules.warning("SHORT_TERM_DEBT_UNKNOWN")]}
    assert debt(1, 100, **{LTD: 100}) == warned
    assert debt(1, 100, **{LTD: 100, SHORT: 0}) == {"value": 100}  # reported as zero
    assert debt(1, 100, **{LTD: 100, SHORT: 30}) == {"value": 130}
    assert debt(2, 100, **{LATER: 80, CURRENT: 20, PAPER: 30}) == {"value": 130}
    assert rules.debt({"debt": {"path": "NOT_FOUND"}}) == {"reason": "NOT_FOUND"}


def test_one_line_with_two_names_counts_once() -> None:
    names = {LATER: 80, CURRENT: 20, SHORT: 20}
    assert debt(0, 100, **names)["value"] == 100
    assert debt(1, 100, **{LTD: 100, **names})["value"] == 100
    other = {"ShortTermBankLoansAndNotesPayable": 30, PAPER: 30}
    assert debt(1, 100, **{LTD: 100, **other}) == {"value": 130}


def test_debt_due_in_a_year_has_the_short_term_borrowing() -> None:
    assert debt(1, 100, **{LTD: 100, LATER: 80, CURRENT: 20, DUE: 50, SHORT: 30}) == {"value": 130}
    assert debt(1, 100, **{LTD: 100, CURRENT: 20, DUE: 50}) == {"value": 130}
    # The short-term line is not in it, against the definition.
    assert (
        debt(2, 100, **{LATER: 80, DUE: 20, CURRENT: 20, PAPER: 30})["reason"]
        == "SHORT_TERM_MAY_OVERLAP"
    )


def test_a_name_for_all_debt_may_be_only_the_long_term_debt() -> None:
    whole = "DebtAndCapitalLeaseObligations"
    assert debt(0, 100, **{whole: 100, LATER: 80, CURRENT: 20, SHORT: 30}) == {"value": 130}
    assert debt(0, 130, **{whole: 130, LTD: 100, SHORT: 30}) == {"value": 130}
    assert debt(0, 100, **{whole: 100, SHORT: 30})["reason"] == "SHORT_TERM_MAY_OVERLAP"
    assert debt(0, 2, **{whole: 2, LTD: 100})["reason"] == "FORMULAS_DISAGREE"


def test_long_term_debt_may_be_only_the_part_after_one_year() -> None:
    gross = "DebtInstrumentCarryingAmount"
    assert debt(1, 80, **{LTD: 80, DUE: 20, gross: 100}) == {"value": 100}
    (unknown,) = debt(1, 80, 1.0, **{LTD: 80, DUE: 20, gross: 81})["warnings"]
    assert unknown["code"] == "SHORT_TERM_DEBT_UNKNOWN"
    assert debt(1, 80, **{LTD: 80, DUE: 20})["reason"] == "CURRENT_PART_UNCLEAR"
    assert debt(1, 100, **{LTD: 100, LATER: 100, CURRENT: 30})["reason"] == "FORMULAS_DISAGREE"


def test_a_line_that_may_be_left_out_makes_the_debt_empty() -> None:
    result = debt(1, 100, **{LTD: 100, "SecuredDebt": 140, "UnsecuredDebt": 100})
    assert result["lines"] == {"SecuredDebt": 140}
    parts = {"SecuredDebt": 16, "UnsecuredDebt": 84}
    assert debt(1, 100, **{LTD: 100, **parts})["value"] == 100
    assert debt(1, 100, **{LTD: 100, "NotesPayableCurrent": 5})["reason"] == "LINE_MAY_BE_LEFT_OUT"
    assert debt(1, 1000, **{LTD: 1000, "NotesPayableCurrent": 5})["value"] == 1000  # below 1%
    assert (
        debt(1, 100, **{LTD: 100, "DebtInstrumentCarryingAmount": 120})["reason"]
        == "LINE_MAY_BE_LEFT_OUT"
    )


NAMES = (
    *("preferred", "preferred_shares", "dividends", "common_income", "income", "all_income"),
    *("minority_income", "minority"),
)


def common(**data: float | None) -> sec.Json:
    equity = {"value": 1000, "warnings": []}
    return rules.common({"common": {name: data.get(name) for name in NAMES}}, equity)


def test_preferred_stock_is_not_of_the_common_shareholders() -> None:
    assert common(income=90) == {
        "equity": {"value": 1000, "warnings": []},
        "income": {"value": 90},
    }
    found = common(preferred=200, preferred_shares=2, dividends=10, income=90)
    assert found == {"equity": {"value": 800, "warnings": []}, "income": {"value": 80}}
    assert common(preferred=200, common_income=70, income=90)["income"] == {"value": 70}


@pytest.mark.parametrize("data", [{"preferred_shares": 5}, {"preferred": 1, "preferred_shares": 5}])
def test_preferred_stock_without_its_value_is_a_warning(data: dict[str, float]) -> None:
    found = common(income=90, **data)
    warned = [rules.warning("PREFERRED_MAY_BE_INCLUDED")]
    assert found["equity"] == {"value": 1000, "warnings": warned}
    assert found["income"]["reason"] == "NO_COMMON_INCOME"


@pytest.mark.parametrize(
    ("data", "expected"),
    [
        ({"income": 90, "all_income": 100, "minority_income": 10}, {"value": 90}),
        ({"all_income": 100, "minority_income": 10, "minority": 1}, {"value": 90}),
        ({"all_income": 100}, {"value": 100}),  # no sign of other owners
        ({"all_income": 100, "minority": 1}, {"reason": "INCOME_NOT_OF_PARENT"}),
        (
            {"income": 100, "all_income": 100, "minority_income": 10},
            {"reason": "INCOME_NOT_OF_PARENT"},
        ),
        ({"income": 100, "all_income": 100, "minority_income": 0}, {"value": 100}),
        ({}, {"reason": "NO_INCOME"}),
    ],
)
def test_the_income_is_the_one_of_the_parent(data: dict[str, float], expected: sec.Json) -> None:
    assert common(**data)["income"] == expected


M = 1e6


def equity(total: float, **lines: Any) -> sec.Json:
    """Equity that is only reported with the part of other owners, in millions."""
    none: sec.Json = {
        "parent": [],
        "parts": [],
        "minority": None,
        "other_minority": None,
        "redeemable": [],
    }
    scaled = {
        name: [v * M for v in value] if isinstance(value, list) else value * M
        for name, value in lines.items()
    }
    found = {"state": "ok", "name": sec.EQUITY[1], "value": total * M, "lines": none | scaled}
    return rules.parent_equity({"equity": found})


@pytest.mark.parametrize(
    "lines",
    [
        {"minority": 80},
        {"parts": [80]},
        {"parts": [80], "minority": 80, "parent": [920]},
        {"parts": [80], "minority": 80.4, "parent": [919.6]},  # rounded in the text
        {"other_minority": 80, "parent": [920]},
        {"minority": 80, "redeemable": [30]},  # another part, outside the equity
        {"minority": 30, "parts": [80], "redeemable": [30]},  # its name is used for that part
    ],
)
def test_the_part_of_other_owners_is_taken_off(lines: dict[str, Any]) -> None:
    found = equity(1000, **lines)
    assert (found["value"], found["left_out"], found["warnings"]) == (920 * M, 80 * M, [])


@pytest.mark.parametrize(
    "lines",
    [
        {},
        {"redeemable": [80]},
        {"minority": 80, "redeemable": [80]},  # shown between debt and equity
        {"other_minority": 80},  # the name does not say where, and nothing confirms it
        {"other_minority": 80, "parent": [1000]},
        {"parent": [1000]},
    ],
)
def test_without_a_sure_amount_nothing_is_taken_off_and_it_is_said(lines: dict[str, Any]) -> None:
    found = equity(1000, **lines)
    assert found["value"] == 1000 * M
    assert [w["code"] for w in found["warnings"]] == ["NONCONTROLLING_MAY_BE_INCLUDED"]


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        ({"parts": [80], "minority": 60}, "NONCONTROLLING_UNCLEAR"),
        ({"minority": 80, "parent": [900]}, "PARENT_EQUITY_DISAGREES"),
        ({"parent": [900]}, "PARENT_EQUITY_DISAGREES"),
    ],
)
def test_lines_of_equity_that_disagree_give_no_value(lines: dict[str, Any], reason: str) -> None:
    found = equity(1000, **lines)
    assert found["reason"] == reason
    assert "value" not in found
    assert found["total"] == 1000 * M


def test_the_equity_of_the_parent_is_used_as_it_is() -> None:
    found = {"equity": {"state": "ok", "name": sec.EQUITY[0], "value": 5.0}}
    assert rules.parent_equity(found) == {"value": 5.0, "warnings": []}
    assert rules.parent_equity({"equity": {"state": "old"}}) == {"reason": "NO_EQUITY"}


def eps_company(first: float, last: float, before: float = 100, after: float = 100) -> sec.Json:
    def fact(start: str, end: str, value: float, filed: str) -> sec.Json:
        return {"start": start, "end": end, "val": value, "form": "10-Q", "filed": filed}

    year, now = ("2025-01-01", "2025-12-31"), ("2026-01-01", "2026-09-30")
    prior = ("2025-01-01", "2025-09-30")

    def facts(year_value: float, now_value: float, one: float, two: float) -> list[sec.Json]:
        return [
            fact(*prior, one, "2025-10-30"),
            fact(*year, year_value, "2026-02-20"),
            fact(*now, now_value, "2026-10-30"),
            fact(*prior, two, "2026-10-30"),
        ]

    shares = {"units": {"shares": facts(before, after, before, after)}}
    values = {"units": {"USD/shares": facts(4.0, 3.0, first, last)}}
    names = {
        "EarningsPerShareDiluted": values,
        "WeightedAverageNumberOfDilutedSharesOutstanding": shares,
    }
    return {"eps": sec.eps_facts({"facts": {"us-gaap": names}}, date(2026, 9, 20))}


@pytest.mark.parametrize(
    ("company", "value"),
    [
        (eps_company(2.0, 2.1), 4.9),  # a small correction
        (eps_company(-2000, -2.0), 9.0),  # the first report had the wrong unit
        (eps_company(2.0, 1.0, 100, 200), 4.0),  # a split
    ],
)
def test_eps_of_the_same_company(company: sec.Json, value: float) -> None:
    assert rules.eps(company, "TW", [])["value"] == pytest.approx(value)


def test_eps_with_the_history_of_another_company_is_empty() -> None:
    result = rules.eps(eps_company(1.93, 2.23), "TW", [])
    assert result["reason"] == "EPS_CHANGED"
    assert result["changes"] == {"2025-01-01 2025-09-30": [1.93, 2.23, 1.0]}


def test_an_approval_can_warn_or_keep_the_ratios_empty() -> None:
    distant = {"company": 115.0, "symbol": 115.0, "compare": 100.0}
    unvested = {**approval("1", "115"), "unvested_shares": "23"}
    assert rules.hold(distant, "TW", "1", [unvested])["warnings"] == [
        rules.warning("UNVESTED_SHARES", shares=23.0, share=0.2)
    ]
    earlier = {**approval("1", "103"), "other_day": "2025-12-31"}
    assert rules.hold(distant, "TW", "1", [earlier])["warnings"] == [
        rules.warning("SHARES_LEFT_OUT_OF_OTHER_DAY", shares=12.0, day="2025-12-31")
    ]
    merged = {**approval("1", "115"), "ratios": "after_merger"}
    assert rules.hold(distant, "TW", "1", [merged])["after_merger"]


@pytest.mark.parametrize(
    ("last", "count", "reason"),
    [
        (approval("1", "115"), 105.0, None),  # approved as it was: only the 10% counts
        (approval("1", "115"), 115.0, "APPROVAL_EXPIRED"),
        (approval("1", "103"), 105.0, "APPROVAL_EXPIRED"),  # left shares out
        ({**approval("1", "115"), "unvested_shares": "23"}, 105.0, "APPROVAL_EXPIRED"),
        (None, 115.0, "FAR_FROM_AVERAGE"),
    ],
)
def test_a_new_report_needs_a_new_approval(
    last: Row | None, count: float, reason: str | None
) -> None:
    result = {"company": count, "symbol": count, "compare": 100.0}
    found = rules.hold(result, "TW", "2", [last] if last else [])
    assert found.get("reason") == reason
    if reason:
        assert (found["held"], found["last"], found["symbol"]) == (True, last, count)


def test_the_newest_approval_decides() -> None:
    result = {"company": 105.0, "symbol": 105.0, "compare": 100.0}
    rows = [approval("1", "103"), {**approval("2", "115"), "approved_at": "2027-02-01"}]
    assert "reason" not in rules.hold(result, "TW", "3", rows)
    assert rules.hold(result, "TW", "3", [{**rows[0], "approved_at": "2027-03-01"}, rows[1]])[
        "held"
    ]


def test_the_balance_sheet_number_is_the_one_near_the_average() -> None:
    one = {"balance": 150, "issued": 150, "treasury": 49, "basic": 100}
    assert rules.on_balance(one) == 101  # the name of outstanding shares has the issued ones
    assert rules.on_balance({"issued": 100, "treasury": 49, "basic": 100}) == 100
    assert rules.on_balance({"issued": 150}) is None


def test_the_approvals_have_their_source() -> None:
    for r in read_csv("sec_share_approvals.csv"):
        assert r["source"].startswith("https://www.sec.gov/Archives/edgar/data/")
        assert r["accession"].replace("-", "") in r["source"]
        assert float(r["use_shares"]) <= float(r["cover_shares"])
        assert r["ratios"] in {"ok", "after_merger"}
        assert r["reason"]
        date.fromisoformat(r["approved_at"])
    other_day = [r["symbol"] for r in read_csv("sec_share_approvals.csv") if r["other_day"]]
    assert other_day == ["LLY"]  # the owner approves each exception to the rule of the same day


def test_short_term_debt_must_have_the_same_day() -> None:
    def fact(end: str, value: float) -> sec.Json:
        return {"end": end, "val": value, "form": "10-Q", "filed": "2026-10-30"}

    def company(end: str) -> sec.Json:
        facts = {"LongTermDebt": fact("2026-09-30", 100), "ShortTermBorrowings": fact(end, 30)}
        return {"facts": {"us-gaap": {n: {"units": {"USD": [f]}} for n, f in facts.items()}}}

    since = date(2026, 9, 20)
    assert sec.debt_facts(company("2026-09-30"), since)["short"] == 30
    assert sec.debt_facts(company("2026-09-25"), since)["short"] is None


def test_the_reference_file_is_complete() -> None:
    known = read_csv("sec_share_classes.csv")
    keys = Counter((r["cik"], r["class"]) for r in known)
    assert max(keys.values()) == 1
    members = {r["symbol"] for r in read_csv("sp500.csv") if not r["valid_to"]}
    for r in known:
        assert r["source"].startswith("https://www.sec.gov/Archives/edgar/data/")
        date.fromisoformat(r["period"])
        date.fromisoformat(r["checked_at"])
        assert (r["cik"], r["counts_in"]) in keys
        assert not r["listed_as"] or r["listed_as"] in members
        assert (r["rate"] == "") == (r["rule"] == "rate_in_xbrl")
        assert (r["rate"] == "0") == (r["rule"] == "no_economic_rights")
        if r["rule"] == "equal_rights":  # one side is written, and no side is written as unequal
            sides = {r["dividends"], r["liquidation"]}
            assert "equal" in sides and sides <= {"equal", "not found"}
    assert len({r["cik"] for r in known if r["listed_as"]}) == len({r["cik"] for r in known})
