"""The formulas and examples of spec 06, section 3, and the gaps of spec 03, section 3.5."""

import math
from datetime import date, timedelta
from itertools import accumulate, cycle, islice
from typing import Any

import pytest

from pipelines.jobs._dividend_basis import ExDate, find_basis
from pipelines.jobs._dividend_gaps import Gap, find_gaps
from pipelines.jobs._ratios import (
    ADJUSTED,
    AS_PAID,
    Change,
    Listing,
    Payment,
    Price,
    Values,
    beta,
    dividend_yield,
    ratios,
)

M = 1e6
NOV_13, NOV_16 = date(2026, 11, 13), date(2026, 11, 16)
FLAG = {"code": "PRICE_FLAGGED", "args": {}}


def report(**other: Any) -> dict[str, Any]:
    return {
        "as_of": date(2026, 9, 30),
        "shares_as_of": date(2026, 10, 20),
        "filed_at": date(2026, 10, 30),
        "shares_outstanding": 100 * M,
        "class_shares": 100 * M,
        "eps_ttm": 6.0,
        "common_equity": 10_000 * M,
        "notes": {},
        **other,
    }


def one(price: Price | None, *changes: Change, **other: Any) -> Values:
    return ratios([Listing("AA", report(**other), price, changes)])["AA"]


def split(day: date, ratio: float = 4) -> Change:
    return Change("split", day, ratio)


NEW_REPORT = {
    "as_of": date(2026, 12, 31),
    "shares_as_of": date(2027, 2, 1),
    "filed_at": date(2027, 2, 10),
    "shares_outstanding": 402 * M,
    "class_shares": 402 * M,
    "eps_ttm": 1.6,
    "common_equity": 10_720 * M,
}
AFTER = {"shares_outstanding": 400 * M, "class_shares": 400 * M, "eps_ttm": 1.5}


@pytest.mark.parametrize(
    ("price", "changes", "other", "cap", "earnings", "book"),
    [
        pytest.param(Price(NOV_13, 300), [split(NOV_16)], {}, 30_000, 50, 3, id="before"),
        pytest.param(Price(NOV_16, 75), [split(NOV_16)], {}, 30_000, 50, 3, id="after filed_at"),
        pytest.param(
            *(Price(NOV_16, 75), [split(date(2026, 10, 15))], AFTER, 30_000, 50, 3),
            id="before shares_as_of",
        ),
        pytest.param(
            *(Price(NOV_16, 30), [split(NOV_16, 0.1)]),
            *({"eps_ttm": 0.3, "common_equity": 200 * M}, 300, 10, 1.5),
            id="reverse",
        ),
        pytest.param(
            *(Price(date(2027, 2, 11), 80), [split(NOV_16)], NEW_REPORT, 32_160, 50, 3),
            id="a new report",
        ),
        pytest.param(
            *(Price(NOV_16, 37.5), [split(NOV_13), split(NOV_16, 2)], {}, 30_000, 50, 3),
            id="two splits",
        ),
    ],
)
def test_splits_after_the_report(
    price: Price,
    changes: list[Change],
    other: dict[str, Any],
    cap: float,
    earnings: float,
    book: float,
) -> None:
    values = one(price, *changes, **other)
    assert values.columns == {
        "market_cap": pytest.approx(cap * M),
        "class_market_cap": pytest.approx(cap * M),
        "pe_ttm": pytest.approx(earnings),
        "pb": pytest.approx(book),
    }
    assert values.notes == {}


@pytest.mark.parametrize("day", [date(2026, 10, 20), date(2026, 10, 26), date(2026, 10, 30)])
def test_a_split_between_the_two_days_is_not_clear(day: date) -> None:
    values = one(Price(NOV_16, 75), split(day))
    assert set(values.columns.values()) == {None}
    assert {note["empty"] for note in values.notes.values()} == {"SPLIT_UNCLEAR"}
    assert len(values.notes) == 4


def test_a_stock_dividend_is_not_clear() -> None:
    values = one(Price(NOV_16, 75), Change("stock_dividend", NOV_13, 1.05))
    assert {note["empty"] for note in values.notes.values()} == {"STOCK_DIVIDEND_UNCLEAR"}
    assert one(Price(NOV_16, 75), Change("stock_dividend", date(2026, 10, 1), 1.05)).notes == {}


def test_a_spin_off_after_the_period_of_the_report() -> None:
    values = one(Price(NOV_16, 75), Change("spin_off", date(2026, 10, 1), 0.25))
    assert values.columns["market_cap"] == 7_500 * M
    assert values.notes == {name: {"empty": "SPIN_OFF_AFTER_REPORT"} for name in ("pe_ttm", "pb")}
    for day in (date(2026, 9, 30), date(2026, 11, 17)):  # in the report already, or not yet
        assert one(Price(NOV_16, 75), Change("spin_off", day, 0.25)).notes == {}


def test_reasons_and_warnings_of_the_report_follow() -> None:
    unvested = {"code": "UNVESTED_SHARES", "args": {"shares": 5, "share": 0.1}}
    nci = {"code": "EQUITY_MAY_INCLUDE_NCI", "args": {}}
    notes = {
        "shares_outstanding": {"warnings": [unvested]},
        "class_shares": {"warnings": [unvested]},
        "pb": {"warnings": [unvested, nci]},
    }
    values = one(Price(NOV_13, 300, flagged=True), notes=notes)
    assert values.notes == {
        "market_cap": {"warnings": [unvested, FLAG]},
        "class_market_cap": {"warnings": [unvested, FLAG]},
        "pe_ttm": {"warnings": [FLAG]},
        "pb": {"warnings": [unvested, nci, FLAG]},
    }
    held = {name: {"empty": "FAR_FROM_AVERAGE"} for name in ("shares_outstanding", "class_shares")}
    values = one(
        Price(NOV_13, 300),
        shares_outstanding=None,
        class_shares=None,
        notes={**held, "pb": {"empty": "FAR_FROM_AVERAGE"}},
    )
    assert values.columns["pe_ttm"] == 50
    assert {name: note["empty"] for name, note in values.notes.items()} == dict.fromkeys(
        ("market_cap", "class_market_cap", "pb"), "FAR_FROM_AVERAGE"
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (Change("split", date(2026, 7, 19), 4), None),  # the approved cover has it already
        (Change("split", date(2026, 7, 20), 4), "SPLIT_AFTER_APPROVAL"),
        (Change("split", date(2026, 8, 3), 4), "SPLIT_AFTER_APPROVAL"),
        (Change("split", NOV_13, 4), "SPLIT_AFTER_APPROVAL"),  # not multiplied by 4
        (Change("stock_dividend", NOV_13, 1.05), "SPLIT_AFTER_APPROVAL"),
        (Change("split", date(2026, 11, 17), 4), None),  # not yet
        (Change("spin_off", date(2026, 8, 3), 0.25), None),
    ],
)
def test_a_split_while_the_last_approval_is_used(change: Change, reason: str | None) -> None:
    code = "SHARES_WAIT_FOR_APPROVAL"
    waiting = {"code": code, "args": {"shares": 100 * M, "as_of": "2026-07-20", "accession": "1"}}
    names = "shares_outstanding", "class_shares", "pb"
    notes = {name: {"warnings": [waiting]} for name in names}
    values = one(Price(NOV_16, 75), change, notes=notes)
    for name in ("market_cap", "class_market_cap", "pb"):
        if reason:
            assert values.notes[name] == {"empty": reason}
        else:
            assert values.notes[name] == {"warnings": [waiting]}


@pytest.mark.parametrize(
    ("other", "column", "reason"),
    [
        ({"eps_ttm": 0.0}, "pe_ttm", "EPS_NOT_POSITIVE"),
        ({"eps_ttm": -1.0}, "pe_ttm", "EPS_NOT_POSITIVE"),
        ({"eps_ttm": None, "notes": {"eps_ttm": {"empty": "NO_EPS"}}}, "pe_ttm", "NO_EPS"),
        ({"notes": {"pe_ttm": {"empty": "SHARES_AFTER_MERGER"}}}, "pe_ttm", "SHARES_AFTER_MERGER"),
        ({"common_equity": -1.0}, "pb", "EQUITY_NOT_POSITIVE"),
        ({"common_equity": None}, "pb", "NO_VALUE"),
    ],
)
def test_empty_ratios_have_a_reason(other: dict[str, Any], column: str, reason: str) -> None:
    values = one(Price(NOV_13, 300), **other)
    assert values.columns[column] is None
    assert values.notes == {column: {"empty": reason}}


def test_without_a_price_or_a_report() -> None:
    assert {note["empty"] for note in one(None).notes.values()} == {"NO_PRICE"}
    values = ratios([Listing("AA", None, Price(NOV_13, 300))])["AA"]
    assert {note["empty"] for note in values.notes.values()} == {"NO_REPORT"}


def two(second: Price | None, *changes: Change, flagged: bool = False) -> tuple[Values, Values]:
    whole = {"shares_outstanding": 100 * M}
    found = ratios(
        [
            Listing("BB", report(**whole, class_shares=60 * M), second, changes),
            Listing("AA", report(**whole, class_shares=40 * M), Price(NOV_16, 10, flagged)),
        ]
    )
    return found["AA"], found["BB"]


def test_a_company_with_two_symbols() -> None:
    ours, theirs = two(Price(NOV_16, 20), flagged=True)
    assert ours.columns["class_market_cap"] == 400 * M
    assert theirs.columns["class_market_cap"] == 1_200 * M
    assert ours.columns["market_cap"] == theirs.columns["market_cap"] == 1_600 * M
    assert ours.columns["pb"] == theirs.columns["pb"] == pytest.approx(0.16)
    assert theirs.notes == {name: {"warnings": [FLAG]} for name in ("market_cap", "pb")}
    _, theirs = two(Price(NOV_16, 5), split(NOV_16))  # only one class was split
    assert theirs.columns["class_market_cap"] == 1_200 * M


@pytest.mark.parametrize("second", [None, Price(NOV_13, 20)])
def test_the_other_class_has_no_price_of_the_day(second: Price | None) -> None:
    ours, theirs = two(second)
    assert ours.columns["market_cap"] is theirs.columns["market_cap"] is None
    assert ours.columns["pb"] is theirs.columns["pb"] is None
    assert ours.notes["market_cap"] == ours.notes["pb"] == {"empty": "OTHER_CLASS_PRICE_MISSING"}
    assert ours.columns["class_market_cap"] == 400 * M
    assert ours.columns["pe_ttm"] == pytest.approx(10 / 6)


# --- beta


def series(count: int, move: float) -> dict[date, float]:
    first, price, found = date(2025, 1, 1), 100.0, {}
    for number in range(count):
        price *= 1 + move * math.sin(number) / 100
        found[first + timedelta(days=number)] = price
    return found


def test_beta_needs_252_returns_of_common_days() -> None:
    market = series(300, 1)
    assert beta(series(300, 2), market) == pytest.approx(2)
    assert beta(series(253, 2), market) == pytest.approx(2)
    assert beta(series(252, 2), market) is None
    holes = {day: price for day, price in series(300, 2).items() if day.day != 5}
    without = {day: price for day, price in market.items() if day.day != 5}
    assert beta(holes, market) == beta(holes, without)
    assert beta(market, dict.fromkeys(market, 1.0)) is None


# --- yield and the basis of dividends

DAY = date(2026, 12, 16)
PRICE = Price(DAY, 50)


def test_yield() -> None:
    payments = [
        Payment(DAY - timedelta(days=365), 100),  # a day too old
        Payment(DAY - timedelta(days=364), 1),
        Payment(DAY, 0.5),
        Payment(DAY + timedelta(days=1), 100),
    ]
    assert dividend_yield(PRICE, payments, [], None).value == 0.03
    assert dividend_yield(PRICE, [], [], None).value == 0
    foreign = [Payment(DAY, 1, "CAD")]
    assert dividend_yield(PRICE, foreign, [], None).reason == "DIVIDEND_CURRENCY"


def test_yield_with_a_split() -> None:
    payments = [Payment(date(2026, 3, 2), 4), Payment(date(2026, 9, 1), 1)]
    changes = [split(date(2026, 6, 1))]
    assert dividend_yield(PRICE, payments, changes, AS_PAID).value == 0.04
    assert dividend_yield(PRICE, payments, changes, ADJUSTED).value == 0.1
    unclear = "SPLIT_DIVIDEND_UNCLEAR"
    assert dividend_yield(PRICE, payments, changes, None).reason == unclear
    assert dividend_yield(PRICE, payments[1:], changes, None).reason == unclear
    old = [split(date(2025, 6, 1))]
    assert dividend_yield(PRICE, payments, old, None).value == 0.1
    same_day = [split(date(2026, 3, 2))]
    assert dividend_yield(PRICE, payments, same_day, AS_PAID).reason == unclear
    shares = [Change("stock_dividend", date(2026, 6, 1), 1.05)]
    assert dividend_yield(PRICE, payments, shares, AS_PAID).reason == "STOCK_DIVIDEND_UNCLEAR"


def ex_date(seen: float, ratio: float = 4, amount: float = 4, price: float = 100) -> ExDate:
    """`seen` is the dividend that the adjusted prices show."""
    return ExDate(amount, ratio, price, price * (1 - seen / price), price, price)


PAID, WRITTEN_LATER, OTHER = ex_date(1), ex_date(4), ex_date(2)
SMALL = [ex_date(0.001, amount=0.004), ex_date(4 / 1.5, ratio=1.5)]


def test_how_the_source_writes_dividends_before_a_split() -> None:
    assert find_basis([PAID] * 10).answer == AS_PAID
    assert find_basis([WRITTEN_LATER] * 10).answer == ADJUSTED
    found = find_basis([PAID] * 19 + [WRITTEN_LATER] + SMALL)
    assert (found.as_paid, found.adjusted, found.neither, found.too_small) == (19, 1, 0, 2)
    assert found.answer == AS_PAID


@pytest.mark.parametrize(
    "days",
    [
        [],
        [PAID] * 9,
        [PAID] * 10 + [WRITTEN_LATER] * 2,
        [PAID] * 10 + [OTHER] * 10,
        SMALL * 10,
    ],
)
def test_the_basis_is_not_clear(days: list[ExDate]) -> None:
    basis = find_basis(days)
    assert basis.answer is None
    assert "NOT CLEAR" in basis.lines()[-1]


# --- gaps

FIRST = date(2020, 1, 1)


def ex_dates(*lengths: int, start: int = 30) -> list[date]:
    return [FIRST + timedelta(days=n) for n in accumulate((start, *lengths))]


def test_a_dividend_that_is_missing() -> None:
    days = ex_dates(*[91] * 6, 182, 91, 91)
    last = days[-1] + timedelta(days=30)
    assert find_gaps(days, FIRST, last) == [Gap(days[6], days[7], 1)]


@pytest.mark.parametrize(("start", "count"), [(154, 0), (165, 1), (273, 1), (274, 0), (400, 0)])
def test_the_time_before_the_first_and_after_the_last(start: int, count: int) -> None:
    days = ex_dates(*[91] * 5, start=start)
    assert len(find_gaps(days, FIRST, days[-1])) == count
    days = ex_dates(*[91] * 5)
    assert len(find_gaps(days, FIRST, days[-1] + timedelta(days=start))) == count


@pytest.mark.parametrize("pair", [(60, 120), (120, 60)])
@pytest.mark.parametrize("count", [4, 5, 9, 20, 21])
def test_two_lengths_in_turn_are_no_gap(pair: tuple[int, int], count: int) -> None:
    days = ex_dates(*islice(cycle(pair), count))
    assert find_gaps(days, FIRST, days[-1]) == []


def test_too_few_dividends() -> None:
    days = ex_dates(91, 400)
    assert find_gaps(days, FIRST, days[-1]) == []
    assert len(find_gaps(ex_dates(91, 91, 182), FIRST, FIRST + timedelta(days=400))) == 1
