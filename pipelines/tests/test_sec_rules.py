"""The rules of decision 0006. All numbers are made up and no test uses the network."""

import csv
from collections import Counter
from dataclasses import replace
from datetime import UTC, date, datetime
from itertools import permutations
from pathlib import Path
from typing import Any

import pytest
from app.db.approvals import OWNER, SYSTEM, Approval, Decisions

from pipelines.providers.sec_edgar import ReferenceFileError, read_approvals
from pipelines.providers.sec_edgar import _facts as sec
from pipelines.providers.sec_edgar import _rules as rules
from pipelines.providers.sec_edgar._cover import AMBIGUOUS, FOUND, NOT_READ, NOTHING, Cover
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


NOW = datetime(2026, 11, 2, tzinfo=UTC)


def approval(accession: str, use: float, cover: float = 115, **more: Any) -> Approval:
    one = Approval(
        symbol="TW",
        accession=accession,
        cover_shares=cover,
        cover_as_of=date(2026, 7, 20),
        use_shares=use,
        method="written in the report",
        url="u",
        decided_by=OWNER,
        decided_at=datetime(2026, 10, 30, tzinfo=UTC),
    )
    return replace(one, **more)


def counted(cover: float, average: float | None = 100) -> sec.Json:
    return {
        "company": cover,
        "symbol": cover,
        "as_of": "2026-10-20",
        "average": average,
        "compare": average,
    }


def hold(
    result: sec.Json,
    accession: str,
    *approvals: Approval,
    blocked: bool = False,
    cover: Cover | None = None,
) -> sec.Json:
    def read(count: float, day: date) -> Cover:
        assert cover is not None, "the cover must not be read"
        assert (count, day) == (result["symbol"], date(2026, 10, 20))
        return cover

    decisions = Decisions(list(approvals), frozenset({"TW"} if blocked else ()))
    return rules.hold(result, "TW", rules.Report(accession, "https://x", NOW), decisions, read)


SILENT = Cover(NOTHING)


def codes(result: sec.Json) -> list[str]:
    return [warning["code"] for warning in result.get("warnings", [])]


def test_a_count_far_from_the_average_is_held() -> None:
    assert "reason" not in hold(counted(109), "1")
    found = hold(counted(115), "1", cover=SILENT)
    assert (found["held"], found["reason"]) == (True, "FAR_FROM_AVERAGE")
    assert hold(counted(109, None), "1")["reason"] == "NOTHING_TO_COMPARE"


def test_an_approval_is_only_for_one_report_and_one_number() -> None:
    assert "held" not in hold(counted(115), "1", approval("1", 115))
    assert hold(counted(115), "1", approval("1", 103))["symbol"] == 103
    assert hold(counted(115), "2", approval("1", 115), cover=SILENT)["held"]
    assert hold(counted(130), "1", approval("1", 115), cover=SILENT)["held"]


@pytest.mark.parametrize(
    ("left_out", "automatic"), [(15, True), (14.1, True), (16, True), (13.9, False), (16.1, False)]
)
def test_the_cover_can_approve_only_a_number_near_the_average(
    left_out: float, automatic: bool
) -> None:
    found = hold(counted(115), "2", cover=Cover(FOUND, left_out, "includes"))
    new = found.get("new_approval")
    assert (new is not None) == automatic
    if new:
        assert (new.use_shares, new.decided_by, new.accession) == (115 - left_out, SYSTEM, "2")
        assert (new.cover_as_of, new.url, new.decided_at) == (date(2026, 10, 20), "https://x", NOW)
        assert codes(found) == ["SHARES_AUTO_APPROVED"]
        assert found["warnings"][0]["args"]["url"] == "https://x"
        assert "held" not in found
        # The next run has the stored row, and the same result without the cover.
        again = hold(counted(115), "2", new)
        assert (again["symbol"], again["warnings"]) == (found["symbol"], found["warnings"])
    else:
        assert found["reason"] == "FAR_FROM_AVERAGE"


def test_what_is_never_approved_automatically() -> None:
    good = Cover(FOUND, 15, "includes")
    assert "new_approval" in hold(counted(115), "2", cover=good)
    for unclear in (SILENT, Cover(AMBIGUOUS), Cover(NOT_READ)):
        assert "new_approval" not in hold(counted(115), "2", cover=unclear)
    assert "new_approval" not in hold(counted(115), "2", blocked=True, cover=good)
    # Only the balance sheet to compare with, which is of another day.
    balance = {**counted(115), "average": None}
    assert "new_approval" not in hold(balance, "2", cover=good)
    # The owner said more about the last report than a cover can say.
    for more in (
        {"unvested_shares": 5.0},
        {"other_day": date(2025, 12, 31)},
        {"ratios": "after_merger"},
    ):
        last = approval("1", 100, **more)
        assert "new_approval" not in hold(counted(115), "2", last, cover=good)
    assert "new_approval" in hold(counted(115), "2", approval("1", 100), cover=good)
    # Several classes: the cover has one number for each. It is not read at all.
    classes = {**counted(115), "company": 230}
    assert "new_approval" not in hold(classes, "2")


def test_while_it_waits_the_last_number_is_used() -> None:
    last = approval("1", 98, cover=118)
    found = hold(counted(120), "2", last, cover=SILENT)
    assert (found["company"], found["symbol"], found["cover"]) == (98, 98, 120)
    assert "reason" not in found
    assert found["held"]
    waiting = rules.warning(rules.WAITING, shares=98, as_of="2026-07-20", accession="1")
    assert found["warnings"] == [waiting]
    unvested = replace(last, unvested_shares=9.8)
    assert codes(hold(counted(120), "2", unvested, cover=SILENT)) == [
        "SHARES_WAIT_FOR_APPROVAL",
        "UNVESTED_SHARES",
    ]


@pytest.mark.parametrize(("cover", "empty"), [(105, False), (95, False), (105.1, True), (94, True)])
def test_a_cover_that_moved_more_than_five_percent_is_empty(cover: float, empty: bool) -> None:
    found = hold(counted(cover), "2", approval("1", 90, cover=100), cover=SILENT)
    assert found["held"]
    assert found.get("reason") == ("APPROVAL_EXPIRED" if empty else None)


def test_ratios_of_after_a_merger_stay_empty_while_it_waits() -> None:
    last = approval("1", 115, ratios="after_merger")
    for cover in (116, 150):
        found = hold(counted(cover), "2", last, cover=SILENT)
        assert (found["held"], found["after_merger"]) == (True, True)


def test_an_approval_that_was_taken_back_waits_also_near_the_average() -> None:
    assert hold(counted(105), "2", blocked=True, cover=SILENT)["reason"] == "APPROVAL_REVOKED"
    found = hold(counted(105), "2", approval("1", 98, cover=104), blocked=True, cover=SILENT)
    assert (found["symbol"], codes(found)) == (98, ["SHARES_WAIT_FOR_APPROVAL"])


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
    unvested = approval("1", 115, unvested_shares=23)
    assert hold(counted(115), "1", unvested)["warnings"] == [
        rules.warning("UNVESTED_SHARES", shares=23.0, share=0.2)
    ]
    earlier = approval("1", 103, other_day=date(2025, 12, 31))
    assert hold(counted(115), "1", earlier)["warnings"] == [
        rules.warning("SHARES_LEFT_OUT_OF_OTHER_DAY", shares=12.0, day="2025-12-31")
    ]
    assert hold(counted(115), "1", approval("1", 115, ratios="after_merger"))["after_merger"]


@pytest.mark.parametrize(
    ("last", "count", "held"),
    [
        (approval("1", 115), 105.0, False),  # approved as it was: only the 10% counts
        (approval("1", 115), 115.0, True),
        (approval("1", 103), 105.0, True),  # left shares out
        (approval("1", 115, unvested_shares=23), 105.0, True),
    ],
)
def test_a_new_report_needs_a_new_approval(last: Approval, count: float, held: bool) -> None:
    found = hold(counted(count), "2", last, cover=SILENT)
    assert found.get("held", False) == held


def test_the_newest_approval_decides() -> None:
    first, second = approval("1", 103), approval("2", 115)
    assert "held" not in hold(counted(105), "3", first, second)
    assert hold(counted(105), "3", second, first, cover=SILENT)["held"]


def test_the_balance_sheet_number_is_the_one_near_the_average() -> None:
    one = {"balance": 150, "issued": 150, "treasury": 49, "basic": 100}
    assert rules.on_balance(one) == 101  # the name of outstanding shares has the issued ones
    assert rules.on_balance({"issued": 100, "treasury": 49, "basic": 100}) == 100
    assert rules.on_balance({"issued": 150}) is None


def test_the_approvals_have_their_source() -> None:
    found = read_approvals(REFERENCE)
    assert len(found) == 8
    for one in found:
        assert one.url.startswith("https://www.sec.gov/Archives/edgar/data/")
        assert one.accession.replace("-", "") in one.url
        assert one.decided_by == OWNER
    # The owner approves each exception to the rule of the same day.
    assert [one.symbol for one in found if one.other_day] == ["LLY"]


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("use_shares", "116"),
        ("use_shares", ""),
        ("reason", ""),
        ("approved_at", ""),
        ("cover_as_of", "x"),
        ("ratios", "x"),
    ],
)
def test_an_approval_that_is_not_complete_is_refused(
    tmp_path: Path, column: str, value: str
) -> None:
    row = {
        **{"symbol": "TW", "accession": "1", "cover_shares": "115", "cover_as_of": "2026-10-20"},
        **{"use_shares": "103", "ratios": "ok", "unvested_shares": "", "other_day": ""},
        **{"reason": "r", "source": "u", "approved_at": "2026-10-30", column: value},
    }
    lines = ",".join(row), ",".join(row.values())
    (tmp_path / "sec_share_approvals.csv").write_text("\n".join(lines))
    with pytest.raises(ReferenceFileError, match="the row of TW"):
        read_approvals(tmp_path)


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
